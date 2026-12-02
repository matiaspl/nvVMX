# nvVMX

A CUDA (GPU) implementation of **VMX1**, the compressed video codec that
Open Media Transport (OMT) carries. Include `<nvvmx.h>` and link with
`-lnvvmx` to use the shared library, `libnvvmx`.

It is bitstream compatible with the reference implementation
([libvmx](https://github.com/openmediatransport/libvmx), MIT). Frames encoded
here are decoded by vMix, OBS, `omtplayer` and anything else that speaks OMT,
and frames from those tools decode here. Output is byte-identical on every
backend this library builds, CPU and full CUDA.

```
             packed input                      OMT / VMX1 bytes
                  |                                    ^
   +--------------+--------------+                     |
   |  colour conversion (GPU)    |                     |
   +--------------+--------------+                     |
                  |                                    |
   +--------------+--------------+                     |
   |  DCT + quantise (GPU)       |                     |
   +--------------+--------------+                     |
                  |                                    |
   +--------------+--------------+        +------------+------------+
   |  entropy coding             | -----> | container (header +     |
   |  (GPU)                      |        | per-slice DC/AC)        |
   +-----------------------------+        +-------------------------+
```

## Status

| Item | State |
| --- | --- |
| VMX1 bitstream (encode + decode) | compatible with libvmx, verified per frame |
| 8-bit 4:2:2 (BGRA/BGRX/UYVY/UYVA/YUY2/NV12/YV12) | done |
| 10-bit 4:2:2 (P216, PA16) | done |
| Profiles LQ/SQ/HQ and OMT LQ/SQ/HQ, `dcShift` | done |
| 1/8 preview (DC-only) decode | done |
| Interlaced flag | header compatible, encoding is progressive-only |
| FFmpeg encoder/decoder | done (in-tree wrapper, see `ffmpeg/`) |
| OMT transport (`libomt`) | not included; use the C API or the FFmpeg wrapper |

## Build

### CPU reference only (any platform, including macOS)

```sh
cmake -S . -B build -DVMXCUDA_WITH_CUDA=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### CUDA with nvcc

```sh
cmake -S . -B build -DVMXCUDA_WITH_CUDA=ON -DVMXCUDA_CUDA_ARCH=89
cmake --build build -j
./build/vmx_gpu_tests verify
```

`VMXCUDA_CUDA_ARCH` defaults to `75;86;89`. Add the architecture of your card.

### CUDA with clang (when nvcc cannot use the system gcc)

Some distributions ship a glibc that nvcc's host-compiler emulation cannot
parse (Fedora 44 with gcc 15/16 and glibc 2.42 fails with "exception
specification is incompatible" inside `bits/mathcalls.h`). clang's CUDA front
end compiles the same sources:

```sh
cmake -S . -B build \
  -DVMXCUDA_WITH_CUDA=ON -DVMXCUDA_CUDA_CLANG=ON \
  -DVMXCUDA_CUDA_ARCH=89 -DVMXCUDA_CUDA_PATH=/usr/local/cuda
cmake --build build -j
```

`tools/check_cuda_syntax.sh` type-checks the kernels without a toolkit or GPU
(useful in CI): it runs clang's CUDA front end in host-only mode against
`tests/cuda_stub/cuda_runtime.h`.

## Using it

```c
VMXCUDA* enc = vmx_cuda_create(1920, 1080, VMXCUDA_PROFILE_OMT_HQ,
                               VMXCUDA_COLORSPACE_BT709);
vmx_cuda_set_quality(enc, 80);            // snapped to the preset table
vmx_cuda_set_backend(enc, VMXCUDA_BACKEND_AUTO);   // GPU when present

vmx_cuda_encode_uyvy(enc, src, stride, 0);         // one call per frame
int n = vmx_cuda_save(enc, packet, sizeof packet);

vmx_cuda_load(dec, packet, n);
vmx_cuda_decode_bgra(dec, dst, dstStride);
```

The API mirrors libvmx (`VMX_Create` / `VMX_Encode*` / `VMX_SaveTo` / ...), so
it can replace `libvmx` behind `libomt` with a rename, or be used directly.
`include/nvvmx.h` is the full surface.

### Backends

| Backend | Colour | Transform | Entropy | Use when |
| --- | --- | --- | --- | --- |
| `CPU` | host | host | host threads | no GPU, or reference output |
| `CUDA` | GPU | GPU | GPU | device entropy coding and compact packet readback |

Both produce identical bytes; `vmx_gpu_tests verify` asserts that.

## What VMX1 actually is

VMX1 is intra-only, so every frame is independent. The bitstream
(reverse-engineered from libvmx, which is MIT licensed, and re-implemented
here) is:

```
frame header
  dcShift == 0:   1 byte format (1 progressive, 2 interlaced), 1 byte quality,
                  1 byte slice count
  dcShift  > 0:   1 byte 3 (extended), 1 byte dcShift, then the three above
for each 16-row slice:  u32 length + DC bitstream
for each 16-row slice:  u32 length + AC bitstream
```

* Four planes, Y / U / V / A, 4:2:2. Alpha is present only if the encoder was
  fed an alpha format. Each slice's DC and AC streams hold one byte-aligned
  segment per plane, in plane order.
* Blocks are 8x8, DCT-II, quantised with a fixed matrix scaled by a preset.
  Coefficient 0 (DC) is never scaled by quality, so DC is effectively lossless.
* Bits are packed MSB-first into 64-bit big-endian words.
* DC is DPCM across blocks: delta 0 is the two-bit code `11`, anything else is
  an Exp-Golomb style code over `2|d|` (negative) / `2d+1` (positive).
* AC is run-length coded over *all* 64 zig-zag positions of every block,
  including position 0, which is always treated as zero because the DC lives in
  the other stream. Zero runs therefore merge across block boundaries, and the
  AC stream is one continuous symbol sequence per plane-slice.
  - value `v >= 2`: written in `2*bits(v)-1` bits (leading zeros are the length)
  - zero run `n >= 1`: `1`, then `n` in `2*bits(n)` bits, i.e. `11` is a run of 1
* The coefficient scaling is fixed by the reference: the stored value is
  `round(16 * F / divisor)` where `F` is the orthonormal DCT-II coefficient and
  `divisor` is 16 for DC and `matrix[k] * preset` otherwise. This was measured
  against libvmx, not guessed: a flat luma block of mean `m` stores
  `8 * (m - 128)`, chroma `8 * m`.

### Where the parallelism is

Each transform launches once per plane. A CUDA thread block processes four
8×8 tiles and shares intermediate values between the two transform passes.
Full-GPU encode codes each slice/plane independently, gathers the used DC and
AC bytes on device, and downloads the compact payload and segment lengths.
Full-GPU decode runs independent DC and AC readers per slice and skips zero
runs in pre-cleared coefficient buffers.

## Validation

Three independent checks, all reproducible:

1. **Against libvmx** (`tools/vmx_parity.cpp`, needs a libvmx build). libvmx and
   this library encode the same frame; both decode both streams.
   * `our stream decoded by libvmx` reports the *same PSNR as libvmx decoding
     its own stream*, i.e. our output is not distinguishable in quality terms.
   * On the original parity fixtures, the two decoders measured 62–82 dB PSNR
     with maximum differences of 2–4 levels. The comparison below also measures
     decoder differences on dense noise.
2. **Backend equivalence** (`tests/vmx_gpu_tests.cpp`): CPU and CUDA
   backends must produce byte-identical streams for every format, size,
   profile and quality tested, and identical decoded pixels.
3. **Unit tests** (`tests/vmx_tests.cpp`): bitstream round-trip, sizes from
   16x16 to 8K, alpha preservation, preview decode.

### Full CUDA versus upstream libvmx

The comparison uses upstream libvmx AVX2 at commit `31724bb` and full CUDA
on a shared RTX 4000 Ada with four AMD EPYC 9474F vCPUs. Both codecs encode
the same host UYVY fixture with three planes, BT.709, the default profile,
initial quality 80 and the same rate-control parameters. Inputs start in host
memory, including the common upstream packet used for both decoders. CUDA
encode writes the complete VMX1 packet to caller-owned device memory, and
CUDA decode writes BGRX directly to caller-owned device memory. Both timings
include upload and stream completion. Encode returns a four-byte packet size.
libvmx writes its packet and pixels to host memory. Each run repeats one synthetic frame for three warm-ups and 120
timed frames. Input generation, allocation and the final verification readbacks are outside
the timer.

| UYVY input | libvmx 1 worker (encode / decode fps) | libvmx 4 workers (encode / decode fps) | CUDA (encode / decode fps) |
| --- | ---: | ---: | ---: |
| 1920×1080 wave | 271.6 / 182.9 | 356.6 / 279.0 | 423.7 / 458.3 |
| 3840×2160 wave | 72.3 / 48.4 | 118.1 / 78.5 | 138.6 / 164.1 |
| 3840×2160 noise | 25.5 / 17.8 | 40.7 / 29.4 | 53.2 / 39.2 |

On the final wave packet at both resolutions the maximum decoded RGB channel
difference was 4 levels. On 4K noise it was 21 levels, with 45.42 dB PSNR
between the two decoded images and 0.34% of channel values differing by more
than 8 levels. Average packet sizes differed by less than 1% in all three runs.

The device-output entry points are `vmx_cuda_encode_to_device` and
`vmx_cuda_decode_rgb_to_device`. Allocate both buffers with `cudaMalloc`.
Call `vmx_cuda_load` before decoding. On success the outputs are complete and
ready for a downstream CUDA consumer.

The one-worker run pins the process to one vCPU. The four-worker run allows
the process to use all four vCPUs. The CUDA column comes from the four-vCPU run.

Configure the test executable with the upstream header and shared library:

```sh
cmake -S . -B build \
  -DVMXCUDA_LIBVMX_INCLUDE=/path/to/libvmx/src \
  -DVMXCUDA_LIBVMX_LIBRARY=/path/to/libvmx/build/libvmx.so
cmake --build build --target vmx_gpu_tests
taskset -c 0-3 build/vmx_gpu_tests bench --width 1920 --height 1080 --frames 120 --libvmx-threads 4
taskset -c 0-3 build/vmx_gpu_tests bench --width 3840 --height 2160 --frames 120 --libvmx-threads 4
taskset -c 0-3 build/vmx_gpu_tests bench --width 3840 --height 2160 --frames 120 --libvmx-threads 4 --pattern noise
```

For the single-worker runs, use `taskset -c 2` and `--libvmx-threads 1`.
Omitting the thread option uses libvmx’s own worker count.

Frame sizes match libvmx to within 0.1% on real content, which is expected:
the same quantiser, the same presets, a mathematically equivalent transform.

## FFmpeg

The patch registers a VMX1 encoder, decoder and AVI FourCC in an FFmpeg source
tree. The integration was tested with FFmpeg commit `b8c699b`. Build the library first, then run the following from this repository.
Use the same CUDA release build you intend to load at runtime.

```sh
vmx_dir="$PWD"
ff_src=/path/to/FFmpeg
./ffmpeg/apply.sh "$ff_src"
cd "$ff_src"
./configure --enable-libnvvmx \
  --extra-cflags="-I$vmx_dir/include" \
  --extra-ldflags="-L$vmx_dir/build -Wl,-rpath,$vmx_dir/build"
make -j4 ffmpeg ffprobe
./ffmpeg -hide_banner -h encoder=vmx_cuda
./ffmpeg -hide_banner -h decoder=vmx_cuda
```

Select the CUDA implementation with `-c:v vmx_cuda`. FFprobe reports the stream codec as `vmx1`. AVI preserves frame boundaries, dimensions,
timing and the `VMX1` tag. The encoder also writes stream metadata for the
decoder. For an 8-bit 4:2:2 file round trip:

```sh
./ffmpeg -i input.mov -map 0:v:0 -an -c:v vmx_cuda -quality 80 -pix_fmt yuv422p clip.avi
./ffprobe -v error -select_streams v:0 -show_entries stream=codec_name,codec_tag_string,width,height clip.avi
./ffmpeg -c:v vmx_cuda -i clip.avi -c:v ffv1 decoded.mkv
```

For GPU-to-GPU decode, build FFmpeg with NVIDIA's `nv-codec-headers`
(`ffnvcodec`), CUDA hardware context support and the downstream encoder.
The VMX1 decoder can write 8-bit BGR0 or BGRA directly into an FFmpeg CUDA
hardware frame. For example, pass decoded frames to NVENC:

```sh
./ffmpeg -hwaccel cuda -hwaccel_output_format cuda -c:v vmx_cuda -i clip.avi -an -c:v h264_nvenc encoded.mkv
```

The software-frame decoder also supports 10-bit planar 4:2:2 and 8-bit 4:2:2
with alpha. P216 encoder input uses the upper ten bits of each sample.
VMX1 encoding accepts software frames and produces standard compressed
`AVPacket`s for muxing. Use `-backend cpu` to select the CPU implementation.
The optional `ffmpeg/example_vmx1.c` demonstrates codec selection and
one-frame encoding and decoding through the libavcodec API.

## Limits and next steps

* The GPU encoder assigns one worker per slice/plane stream. Dense content can
  increase the work per stream. The benchmark above uses a synthetic fixture.
* Interlaced encoding is not implemented (the header flag is understood; the
  reference only supports 480/576/1080 interlaced anyway).
* The FFmpeg wrapper needs an in-tree patch: FFmpeg has no runtime codec
  registration, so `apply.sh` edits the source tree.
* Planar frames filled through `vmx_cuda_plane_ptr()` are uploaded to the GPU
  on `vmx_cuda_encode_planar()`, and a GPU decode fills the device planes: call
  `vmx_cuda_download_planes()` before reading them on the host. The packed
  decoders do not need it.
* OMT transport is out of scope: this is the codec, not the network layer.

## Licence

MIT. The bitstream definition, quantiser presets and colour matrices are
derived from libvmx (MIT, Copyright (c) 2025 Open Media Transport
Contributors); see `LICENSE-libvmx.txt`. VMX1 is a codec format, and this
implementation is independent code, not a copy of libvmx's sources.
