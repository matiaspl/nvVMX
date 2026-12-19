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
`tests/cuda_stub/cuda_runtime.h`. `tools/check_device_reader.sh` goes further
on the same stub and actually runs the device bit reader on the host, against
every codeword length and byte alignment the bitstream can present.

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

### Frames in flight

Those calls each run a frame to completion, so the GPU idles while the host
prepares the next one. Set a queue depth and submit instead, and the library
keeps that many frames on their own streams at once:

```c
vmx_cuda_set_queue_depth(enc, 3);
for (;;) {
    while (have_frame() && vmx_cuda_encode_in_flight(enc) < 3)
        vmx_cuda_encode_submit_packed(enc, VMXCUDA_FMT_UYVY, next_frame(), stride, 0);
    if (!vmx_cuda_encode_in_flight(enc)) break;
    int n = 0;
    vmx_cuda_encode_retrieve(enc, packet, sizeof packet, &n);   // oldest first
    write_packet(packet, n);
}
```

The decoder is the same, except that the destination is given at submit, so
`vmx_cuda_decode_retrieve()` only waits:

```c
vmx_cuda_set_queue_depth(dec, 3);
vmx_cuda_decode_submit_packed(dec, packet, n, VMXCUDA_FMT_BGRA, dst, dstStride);
...
vmx_cuda_decode_retrieve(dec);          // dst is filled when this returns
```

Packets and frames come out in submission order. Each extra frame in flight
costs that frame's buffers: tens of MB at 1080p, a few hundred at 2160p. The
default depth is 1, which behaves exactly as the calls above and allocates
nothing extra. On an RTX 4000 Ada three frames in flight is 2.3-3.2x one at a
time for encode and 1.5-2.5x for decode; the encode saturates at depth 3, the
decode keeps gaining to about 5. See
[docs/benchmarks](docs/benchmarks/2026-12-16-rtx4000ada-frames-in-flight.md).
Rate control reacts to a frame's size when its packet is collected, so with a
queue it follows the target bitrate a queue's length later.

### Encoding a frame that is already on the GPU

A caller whose frame is already in CUDA memory -- from its own kernels, a
hardware decoder or a CUDA filter -- can hand it over as it is, and nothing is
uploaded:

```c
const uint8_t* planes[4] = { devY, devU, devV, NULL };
const int stride[4] = { yPitch, uvPitch, uvPitch, 0 };
vmx_cuda_set_queue_depth(enc, 3);
vmx_cuda_encode_submit_device_planes(enc, 1, planes, stride, 0, myStream);
...
vmx_cuda_encode_retrieve(enc, packet, sizeof packet, &n);
```

The decoder does the same in reverse, writing its planes into the caller's CUDA
memory with `vmx_cuda_decode_planes_to_device()` and
`vmx_cuda_decode_submit_planes_to_device()`. Per frame that is worth 36% to
229%, most of which survives with frames in flight; see
[docs/benchmarks](docs/benchmarks/2026-12-17-rtx4000ada-device-planar-decode.md)
for the one combination where it does not (1080p 4:2:2 with alpha, three frames
in flight).

`vmx_cuda_encode_submit_device()` takes the packed formats the same way, plus
NV12 and YV12, with one pointer per plane. Two rules come with reading a frame
in place: pass the stream the frame was produced on, which the codec waits for
before reading it, and keep the frame valid and unwritten until
`vmx_cuda_encode_retrieve()` has returned its packet. There is no synchronous
form -- a queue of depth 1 already waits for each frame in turn. The saving is
10-20% for 8-bit input and 57-73% for ten bits, where the upload was almost the
whole cost of the frame; see
[docs/benchmarks](docs/benchmarks/2026-12-17-rtx4000ada-device-input-encode.md).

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
   profile and quality tested, and identical decoded pixels. Its `pipeline`
   command adds the queue: with 1 to 4 frames in flight, packed and planar
   encode and decode must match what the same frames produce one at a time,
   and the queue must report full and empty where it should. It encodes every
   case twice, from host memory and from CUDA memory, so device input is held
   to the same byte identity. Its `device` command reports what reading the
   frame in place saves.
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

Select the CUDA implementation with `-c:v vmx_cuda`. Both the encoder and the
decoder take `-async_depth`, the number of frames they keep in flight on the
GPU, which delays their output by that many frames. The decoder defaults to 3
and gains 19-56% by it. The encoder defaults to 1, because for a software frame
the FFmpeg encode is host-bound and a queue gains there only at 1080p; a caller
that can feed it faster than the FFmpeg CLI does should raise it. CUDA input
always uses the queue, at depth 1 if that is all that is asked for. FFprobe reports the stream codec as `vmx1`. AVI preserves frame boundaries, dimensions,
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

A CUDA output frame holds 8-bit BGRA or BGR0 by default, which is what FFmpeg's
own CUDA consumers take. `-cuda_format planar` makes it hold the stream's own
`yuv422p`, `yuva422p` or `yuv422p10le` instead, for a consumer that wants YUV;
a ten-bit stream uses planar frames automatically, since packed RGB would throw
the depth away. Both are written straight into the frame, with nothing crossing
to the host.

The encoder reads CUDA frames too, so a frame a hardware decoder or a CUDA
filter produced never makes the round trip:

```sh
./ffmpeg -hwaccel cuda -hwaccel_output_format cuda -i input.mkv -c:v vmx_cuda clip.mov
```

From CUDA memory it takes every format it takes in software except `p216le`
(OMT's P216 is low-aligned and FFmpeg's high-aligned, and the shift that
reconciles them is a host pass), plus `nv12` and `yuv420p`, which it accepts
only from CUDA memory: a software caller should hand over 4:2:2 and keep the
chroma, but a frame NVDEC just produced is already 4:2:0 and reading it in
place beats moving it twice to convert it. Ten-bit 4:2:2 goes through
`yuv422p10le`. The encoder keeps the queue on for CUDA input, since the frame
is read where it lies rather than copied in.

The software-frame decoder also supports 10-bit planar 4:2:2 and 8-bit 4:2:2
with alpha. P216 encoder input uses the upper ten bits of each sample.
VMX1 encoding accepts software frames and produces standard compressed
`AVPacket`s for muxing. Use `-backend cpu` to select the CPU implementation.
The optional `ffmpeg/example_vmx1.c` demonstrates codec selection and
one-frame encoding and decoding through the libavcodec API.

## Limits and next steps

* The GPU encoder assigns one worker per slice/plane stream. Dense content can
  increase the work per stream. The benchmark above uses a synthetic fixture.
  `tools/gpu_bench.sh` measures it. The encoder's entropy stage now runs a warp
  per stream. The decoder's runs one thread per slice, which is all the format
  allows: a slice's planes are concatenated without offsets of their own, so
  there is no more parallelism in the bitstream to find, and with 136 streams at
  1080p against 192 schedulers the kernel's duration is the time one thread
  takes over one AC stream. Two passes have gone into making that thread's
  codeword cheap: the chain from the window to the next codeword's position is
  six instructions where it was ten, and the leading-zero count in it is taken a
  codeword ahead, so the thread is not left standing on it. The second pass is
  worth 1.50-1.68x on the kernel, and the two compose to roughly 2.3-2.6x.
  `docs/optimisation-plan.md` records this and the other known bottlenecks, and
  `docs/benchmarks/` the runs behind them.
* Interlaced encoding is not implemented (the header flag is understood; the
  reference only supports 480/576/1080 interlaced anyway).
* The FFmpeg wrapper needs an in-tree patch: FFmpeg has no runtime codec
  registration, so `apply.sh` edits the source tree.
* Planar frames filled through `vmx_cuda_plane_ptr()` are uploaded to the GPU
  on `vmx_cuda_encode_planar()`, and a GPU decode fills the device planes: call
  `vmx_cuda_download_planes()` before reading them on the host. The packed
  decoders do not need it. For 8-bit or 10-bit planar buffers of your own,
  prefer `vmx_cuda_encode_from_planes()` and `vmx_cuda_decode_to_planes()`:
  they take the planes at their own sample width and widen or narrow the
  samples on the GPU, so no host pass over the image is needed. The FFmpeg
  wrapper uses them for `yuv422p`, `yuva422p` and `yuv422p10`.
* Frames in flight delay the output by the queue depth, so a latency-critical
  caller should use depth 1 (`-async_depth 1` through FFmpeg). Rate control
  also reacts a queue's length later, which changes the quality trajectory of
  the first frames, not the stream's validity.
* A software FFmpeg encode is bounded by moving the frame, not by the codec:
  with frames in flight the wrapper and library together cost 1.93 ms of a
  2160p frame, 1.72 ms of which is the upload itself, running at host memory
  speed. CUDA input removes that, and is worth 10-20% for 8-bit and 57-73% for
  ten bits at the codec -- but behind a slower producer it shows up as nothing
  at all: an NVDEC chain is decode-bound, and FFmpeg overlaps the download it
  replaces with the decode.
* Ten-bit 4:2:0 cannot be handed over in CUDA memory yet (`p010`, `p016`,
  `p216`): see `docs/optimisation-plan.md` item 27.
* For a caller that keeps its frames in host memory, the copies cost about what
  the kernels do -- 3.47 ms against 3.59 ms a 2160p frame -- and 96% of that is
  the frame itself, not the packet: the 33 MB source upload at 1998 µs and the
  33 MB download at 1258, against ~8 µs for a packet section. Handing over CUDA
  memory skips both. A caller that cannot should allocate its frame buffers
  with `vmx_cuda_host_alloc()`: a pageable buffer makes the driver stage every
  transfer through a pinned one of its own, and page-locking the caller's side
  is worth 12-17% on encode and about 7% on decode. The FFmpeg wrapper cannot
  use it -- its buffers come from FFmpeg -- which is what `-hwaccel cuda` is
  for. See `docs/benchmarks/2026-12-19-rtx4000ada-host-copies.md`.
* With both ends of the round trip gone, what is left of a frame is kernels.
  Both transform kernels spent their time addressing a 256-byte table rather
  than transforming: a `__constant__` read with a lane-dependent index is
  replayed once per distinct address, and the basis matrix cost 17 of them a
  warp, which held the address unit at 98-99% of peak while every arithmetic
  pipe sat under 14%. Copying the tables into shared memory, laying each out
  along the axis its pass reads, and dropping a runtime division made
  `k_dequant_idct` 4.8x faster and `k_fdct_quant` 3.2x, bit-for-bit identical;
  FFmpeg decode gains 11-86%, most on content with few coefficients. See
  `docs/benchmarks/2026-12-19-rtx4000ada-transform-tables.md`. Plan items 15,
  16 and 17 were dropped on measurement in the course of it -- none of the three
  was what limited these kernels, and DRAM throughput never rose above 17%.
* That puts the entropy decoder back as the decode path at every size, 51-88%
  of decode kernel time. Its remaining cost is branches, three per codeword, at
  about 30% of its stalls, and it is not memory-bound at any size: at 2160p
  with four planes its L2 hit rate is 76% and DRAM throughput 3.6% of peak,
  which is why plan item 13 was dropped rather than done. What is left is the
  grid rather than the chain -- 270 streams against 192 schedulers -- and
  widening it means either a second pass over the bitstream or per-section
  lengths written at encode time.
* `k_packet_layout` was the second largest kernel in the codec at 2160p -- 26.2%
  of encode kernel time, ahead of the forward transform -- because it ran on one
  thread, stalled 15.3 cycles per issued instruction on dependent global loads
  with DRAM throughput at 0.03%. It is now a block-wide scan, 47x faster and
  0.3% of encode kernel time.

  It is also the project's clearest warning about its own measurements. That
  26.2% bought **no throughput** at the queue depth the library ships with: a
  one-thread kernel occupies one SM and leaves 47 for the other frames in
  flight, and `nsys` sums kernel durations whether or not they overlap. With
  one frame in flight the kernel time saved and the frame time saved agree to
  within 2 µs (305 against 303); with three, the same 791 µs of kernel time
  buys 12 µs of frame. The change is worth a third of the per-frame encode
  *latency* at 2160p, which matters for a live transport, and nothing for
  throughput. A share of summed kernel time says what to profile next, never
  what a change will be worth. See
  `docs/benchmarks/2026-12-19-rtx4000ada-packet-layout.md`.
* OMT transport is out of scope: this is the codec, not the network layer.

## Licence

MIT. The bitstream definition, quantiser presets and colour matrices are
derived from libvmx (MIT, Copyright (c) 2025 Open Media Transport
Contributors); see `LICENSE-libvmx.txt`. VMX1 is a codec format, and this
implementation is independent code, not a copy of libvmx's sources.
