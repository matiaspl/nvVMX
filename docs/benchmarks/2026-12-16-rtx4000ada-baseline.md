# Baseline: where the time goes (items 1 and 2)

2026-12-16, RTX 4000 Ada Generation (driver 615.71.09), Fedora 44, 4 vCPUs,
clang 22.1.8 CUDA path against CUDA 13.1, `sm_89`, Release. FFmpeg `b8c699b`
with the wrapper. Produced by `tools/gpu_bench.sh`, 3 timed runs per
measurement (median, spread in brackets), 300 frames at 1080p and 150 at 2160p.

"steady" is the per-frame wall time with a run's fixed cost removed; "kernels"
and "copies" come from an `nsys` trace of the same command, divided by the
frame count; the share is of the steady time.

## The answer

**Every case is GPU-bound, and one kernel is most of it.** This is the opposite
of nvProRes, whose encoder was host-bound everywhere (kernels 5-65% of wall
time), and it changes what to work on here.

Through FFmpeg, as a share of the steady per-frame wall time:

| case | encode | kernels | `k_entropy_encode` | decode | kernels | `k_entropy_decode` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1080p yuv422p | 3.344 ms | 89% | 2.709 ms, **81%** | 2.676 ms | 82% | 1.858 ms, **69%** |
| 1080p yuva422p | 3.679 ms | 80% | 2.571 ms, **70%** | 3.010 ms | 79% | 1.858 ms, **62%** |
| 1080p yuv422p10 | 4.013 ms | 80% | 2.982 ms, **74%** | 3.344 ms | 78% | 2.272 ms, **68%** |
| 2160p yuv422p | 8.725 ms | 80% | 5.925 ms, **68%** | 6.711 ms | 74% | 3.536 ms, **53%** |
| 2160p yuva422p | 10.067 ms | 73% | 5.756 ms, **57%** | 7.383 ms | 77% | 3.539 ms, **48%** |
| 2160p yuv422p10 | 11.409 ms | 64% | 6.362 ms, **56%** | 8.725 ms | 67% | 4.366 ms, **50%** |

Throughput, for reference: encode 228.0 / 218.0 / 196.0 fps at 1080p and
88.6 / 77.6 / 72.9 at 2160p; decode 272.7 / 246.6 / 231.0 and
109.6 / 97.4 / 89.6. Spread was under 3% everywhere except 2160p 10-bit
encode, at 10.6%.

## Everything else is small

Per frame, from the same traces:

* `k_fdct_quant` 0.23-1.36 ms, `k_dequant_idct` 0.32-1.88 ms -- the transform
  is 5-10% of a frame, so plan items 14-16 are not worth doing on their own.
* The plane kernels added by item 3 (`k_planar_copy_u8`, `k_plane_to_u8`,
  `k_plane_to_u16`) are 0.026-0.274 ms, at most 2% of a frame: that item moved
  the work to where it costs nothing.
* `k_pack_payload` is 0.005-0.015 ms. The serial `k_packet_layout` does not
  even reach the four busiest kernels, so plan item 11 can stay where it is.
* Copies are 0.18-2.3 ms and overlap with kernels. PCIe is not the limit in any
  case here.
* The library rows show larger copies (0.96-6.3 ms) than the FFmpeg rows,
  because the library path stages and downloads whole packed images while the
  FFmpeg path now copies planes at their own width (item 3).

10-bit costs the entropy coder roughly 2.2-2.3x what 8-bit does at the same
resolution, encode and decode alike, which is what more nonzero coefficients
per block would do.

## What this means for the plan

* **Items 8 and 12 move to the front.** The warp-cooperative encoder and the
  decoder's codeword chain are not merely the largest kernels, they are between
  half and four fifths of every frame. Nothing else in the plan can move the
  numbers much until they do.
* **Items 4, 5 and 7 are worth much less than the plan assumed.** Those host
  round-trips sit inside the 11-36% that is not kernel time, and part of that
  is FFmpeg's own work, not ours. The plan's suggested order put them first on
  nvProRes's evidence; this measurement overrules that for nvVMX.
* **Item 18 (frames in flight) cannot be judged from these numbers alone.**
  With one frame at a time, kernel and host time serialise, so a 89% kernel
  share means only 11% is available for overlap at 1080p -- but once items 8
  and 12 cut the kernel time, the host share grows and item 18 becomes the
  next lever. Do it after them, not before.
* **2160p 10-bit encode is close to FFmpeg's source floor** (11.409 ms against
  a floor of 106.4 fps, i.e. 9.4 ms), so judge that case from the library rows.

## Caveats

* `-f null` on both sides: muxing is excluded on encode and the frames are
  discarded on decode.
* The library rows encode and decode every frame in one process, so their GPU
  time covers both stages and cannot be split between them; the share is of
  encode plus decode.
* The 4-plane library rows use BGRA, not UYVA: `encodeOne` in
  `tools/vmxcli.cpp` has no UYVA case, so `vmxcli bench --fmt uyva` fails.
  BGRA adds an RGB to YUV conversion the planar FFmpeg path does not do.
* Synthetic `testsrc2` content throughout. Real material with more detail will
  shift the entropy coder's share up, not down.

## Reproducing

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DVMXCUDA_WITH_CUDA=ON \
  -DVMXCUDA_CUDA_CLANG=ON -DVMXCUDA_CUDA_PATH=/usr/local/cuda-13.1 \
  -DVMXCUDA_CUDA_ARCH=89
cmake --build build -j
GPU_BENCH_FFMPEG=/path/to/patched/ffmpeg tools/gpu_bench.sh
```
