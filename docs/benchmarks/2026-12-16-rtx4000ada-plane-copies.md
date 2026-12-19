# Plane copies instead of host conversion passes (item 3)

2026-12-16, RTX 4000 Ada Generation (20 GB, driver 615.71.09), Fedora 44,
4 vCPUs, clang 22.1.8 CUDA path against CUDA 13.1, `sm_89`, Release.
nvcc 13.1 cannot build here (gcc 16), as nvProRes item 26 records.

Measures [item 3](../optimisation-plan.md) at the library level: the planar
entry points the FFmpeg wrapper used against the ones that replaced them.

* **old** -- fill the library's host planes through `vmx_cuda_plane_ptr()` with
  a scalar widening loop, then `vmx_cuda_encode_planar()`; on decode,
  `vmx_cuda_download_planes()` and a scalar narrowing loop.
* **new** -- `vmx_cuda_encode_from_planes()` and
  `vmx_cuda_decode_to_planes()`, which take the caller's planes at their own
  sample width and widen or narrow on the GPU.

Both paths include `vmx_cuda_save()` on encode and `vmx_cuda_load()` on decode,
which are identical work, so the percentages understate the change to the
conversion itself. Source planes are ordinary pageable memory, as FFmpeg's
frames are. One synthetic frame per case, 3 warm-up frames, 120 timed frames.

| case | encode (old -> new) | | decode (old -> new) | |
| --- | ---: | ---: | ---: | ---: |
| 1920x1080 8-bit, 3 planes | 149.2 -> 184.7 fps | +23.8% | 198.6 -> 328.2 fps | +65.2% |
| 1920x1080 8-bit, 4 planes | 129.2 -> 169.5 fps | +31.2% | 133.3 -> 221.7 fps | +66.4% |
| 1920x1080 10-bit, 3 planes | 178.7 -> 221.5 fps | +24.0% | 229.6 -> 474.5 fps | +106.6% |
| 3840x2160 8-bit, 3 planes | 56.2 -> 78.6 fps | +39.8% | 63.9 -> 126.5 fps | +97.9% |
| 3840x2160 8-bit, 4 planes | 45.1 -> 69.0 fps | +53.0% | 42.5 -> 85.4 fps | +101.1% |
| 3840x2160 10-bit, 3 planes | 64.3 -> 89.3 fps | +38.9% | 65.8 -> 163.0 fps | +147.7% |

Three repeats of the whole set agreed to within about 2% on every figure, so
the ordering is not in doubt.

## What the shape of the result says

* **Decode gains more than encode, and 10-bit most of all.** The old decode
  downloaded the whole 16-bit plane including its padding to `plane_stride *
  aligned_height`, then walked it on the host; 8-bit output moved twice the
  bytes it needed and 10-bit output paid a scalar clamp per sample. The new
  path moves `width * height` samples at the output width and clamps in a
  kernel. 10-bit at 2160p is the extreme case and nearly 2.5x.
* **Alpha costs more in the old path than in the new one.** Going from three
  planes to four, 8-bit 2160p encode fell 20% in the old path (56.2 to 45.1)
  but only 12% in the new one (78.6 to 69.0): a fourth full-size plane is
  another host pass in the old path and another DMA in the new one.
* **Encode gains less than decode**, as expected: 16-bit input needs no kernel
  at all on the new path -- the internal planes are already 16 bit, so it is
  one `cudaMemcpy2DAsync` per plane -- but both paths still run the whole
  transform and entropy stage, which this change does not touch.

## Through FFmpeg

Same GPU, FFmpeg `b8c699b` (the commit the README names), built twice from one
tree against one `libnvvmx`: the two builds differ only in
`libavcodec/vmx1enc.o` and `vmx1dec.o`, the old wrapper against the new one.
Encode reads rawvideo from `/dev/shm` and writes to `-f null`; decode reads the
AVI that encode produced and writes to `-f null`. 300 frames at 1080p, 150 at
2160p, best of two runs, pinned to the 4 vCPUs. "floor" is what FFmpeg needs
just to read and pass those frames (`-c:v wrapped_avframe -f null -`), which
nvProRes item 30 warns about.

| case | encode (old -> new) | | demuxer floor | decode (old -> new) | |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1080p yuv422p | 205.6 -> 227.4 fps | +10.6% | 1838.6 fps | 227.3 -> 275.0 fps | +21.0% |
| 1080p yuva422p | 183.6 -> 218.8 fps | +19.2% | 1041.7 fps | 195.1 -> 247.7 fps | +27.0% |
| 1080p yuv422p10 | 179.7 -> 195.9 fps | +9.0% | 730.3 fps | 199.4 -> 229.7 fps | +15.2% |
| 2160p yuv422p | 69.7 -> 90.5 fps | +29.8% | 307.8 fps | 85.1 -> 112.2 fps | +31.8% |
| 2160p yuva422p | 57.2 -> 80.5 fps | +40.7% | 136.3 fps | 68.4 -> 95.2 fps | +39.2% |
| 2160p yuv422p10 | 60.9 -> 71.4 fps | +17.2% | 89.4 fps | 74.3 -> 90.3 fps | +21.5% |

Every frame's md5 is the same from both builds in all six cases, which is the
end-to-end form of the parity `test_native_planes` checks.

Smaller than the library figures, as expected: FFmpeg's own per-frame work is
on top of ours. Two things the floor column settles:

* **2160p 10-bit is FFmpeg-bound, not ours.** The new encode reaches 71.4 fps
  against a floor of 89.4 -- FFmpeg needs 11 ms a frame just to hand us a
  33 MB frame, so there is only ~25% of headroom in that case and +17% is most
  of what was available. Item 30's advice applies: judge that case from the
  library bench, not from rawvideo.
* **1080p has plenty of headroom** (floor 1839 against 227 fps), so +10.6%
  there is the honest size of the change at that resolution, and the rest of
  the distance to the library's +24% is FFmpeg's.

Alpha gains most in both measurements, for the same reason: a fourth full-size
plane was a fourth host pass.

## Caveats

* GPU time per frame is still not measured anywhere
  ([item 1](../optimisation-plan.md)), so these are wall-clock figures only and
  say nothing about how much of each case is host-bound.
* Correctness is covered by `test_native_planes` in `tests/vmx_tests.cpp`
  (byte-identical packets and samples against the loops being replaced), by
  `vmx_gpu_tests verify` (13 cases, all identical between the CPU and CUDA
  backends), and by the frame md5s above; all pass on this host.
* The FFmpeg figures use `-f null`, so muxing is excluded on encode and the
  output frames are discarded on decode. A real pipeline pays for both.

## Reproducing

Neither harness is in this tree; both are on the GPU host. The library bench is
`/root/plane_bench.cpp`:

```sh
g++ -O2 -std=c++17 -Iinclude plane_bench.cpp -Lbuild -lnvvmx \
    -Wl,-rpath,$PWD/build -o plane_bench
taskset -c 0-3 ./plane_bench 120
```

The FFmpeg bench is `/root/vmx-bench/ffbench.sh`, against the two binaries
`/root/vmx-bench/ffmpeg-old` and `ffmpeg-new` built in `/root/vmx-bench/ffmpeg`
(a copy of the host's FFmpeg tree, configured with the library at
`/root/omt-cuda`). The nvVMX build there used the clang CUDA path:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DVMXCUDA_WITH_CUDA=ON \
  -DVMXCUDA_CUDA_CLANG=ON -DVMXCUDA_CUDA_PATH=/usr/local/cuda-13.1 \
  -DVMXCUDA_CUDA_ARCH=89
```
