# Item 21: decoding into CUDA frames for the planar formats

2026-12-17, same machine as
[the baseline](2026-12-16-rtx4000ada-baseline.md). The other end of the host
round trip from
[item 26](2026-12-17-rtx4000ada-device-input-encode.md): the decoder already
wrote 8-bit BGR0/BGRA into an FFmpeg hardware frame, and the planar YUV outputs
still went through the host.

## What it is

Two library entry points that write the decoded planes into caller-owned CUDA
memory, at the caller's own sample width:

```c
int vmx_cuda_decode_planes_to_device(VMXCUDA*, int bytesPerSample,
                                     uint8_t* const* data, const int* stride, int clampTo);
int vmx_cuda_decode_submit_planes_to_device(VMXCUDA*, const uint8_t* data, int dataLen,
                                            int bytesPerSample, uint8_t* const* planes,
                                            const int* stride, int clampTo);
```

No new kernel: the narrowing kernels already wrote at a destination stride, so
pointing them at the caller's planes instead of the staging area is a parameter
change. Where there is nothing to change per sample -- 16-bit planes with no
clamp -- it is a device-to-device copy and no kernel at all.

In the FFmpeg decoder a CUDA output frame can now hold the stream's own planar
format, chosen with `-cuda_format`:

| `-cuda_format` | sw_format of the CUDA frame |
| --- | --- |
| `auto` (default) | planar YUV for a ten-bit stream, 8-bit BGRA/BGR0 otherwise |
| `rgb` | 8-bit BGRA or BGR0, as before |
| `planar` | yuv422p, yuva422p or yuv422p10le |

`auto` keeps the old behaviour for an 8-bit stream, where packed RGB is what
FFmpeg's own CUDA consumers take (NVENC accepts `bgra`; `scale_cuda` takes
neither 4:2:2 planar format). A **ten-bit** stream had no CUDA path at all
before this -- the decoder refused one, because the only device output was
8-bit RGB and that throws the depth away -- so `auto` gives it planar frames.

## Correctness

Device output must produce exactly the bytes host output produces.
`vmx_gpu_tests pipeline` now decodes every case four ways -- packed and planar,
each to the host and into CUDA memory -- and compares all four against the
synchronous reference at depths 1-4. With a device destination each queued
frame gets its own buffer, so every frame is compared, not just the last one
left in a shared destination:

```
   320x240  bgra : identical (host and device input and output)
  1920x1080 uyvy : identical (host and device input and output)
  1920x1080 bgra : identical (host and device input and output)
  1920x1080 p216 : identical (host and device input and output)
  1920x1080 uyva : identical (host and device input and output)
  3840x2160 uyvy : identical (host and device input and output)
```

`vmx_gpu_tests plane` covers the synchronous entry point at both sample widths:

```
   320x240  planar: bytes identical, decoded planes identical, device output identical
  1920x1080 planar: bytes identical, decoded planes identical, device output identical
  3840x2160 planar: bytes identical, decoded planes identical, device output identical
```

Through FFmpeg, a CUDA planar decode downloaded with `hwdownload` gives frame
hashes identical to the software decode for yuv422p, yuva422p and
yuv422p10le, and identical across `-async_depth` 1 and 4.
`compute-sanitizer --tool memcheck` reports 0 errors on `pipeline` and `plane`.

## What it saves

`vmx_gpu_tests device` decodes the same packet repeatedly into the caller's
planes, once on the host and once in CUDA memory. Per frame -- one frame in
flight, so nothing hides behind anything else -- the saving is large:

| one at a time | host | device | |
| --- | ---: | ---: | ---: |
| 1920x1080 yuv422p | 978.9 fps | 1597.1 fps | +63.2% |
| 1920x1080 yuva422p | 428.0 fps | 582.5 fps | +36.1% |
| 1920x1080 yuv422p10 | 691.2 fps | 1595.9 fps | +130.9% |
| 3840x2160 yuv422p | 240.8 fps | 474.8 fps | +97.2% |
| 3840x2160 yuva422p | 118.4 fps | 208.1 fps | +75.7% |
| 3840x2160 yuv422p10 | 141.7 fps | 465.8 fps | **+228.7%** |

With three frames in flight, where the host path's copies overlap with the next
frame's kernels, most of it survives:

| 3 in flight | host | device | |
| --- | ---: | ---: | ---: |
| 1920x1080 yuv422p | 1865.7 fps | 2184.1 fps | +17.1% |
| 1920x1080 yuva422p | 1107.6 fps | 985.9 fps | **-11.0%** |
| 1920x1080 yuv422p10 | 1415.5 fps | 2133.5 fps | +50.7% |
| 3840x2160 yuv422p | 497.3 fps | 564.8 fps | +13.6% |
| 3840x2160 yuva422p | 274.9 fps | 298.9 fps | +8.7% |
| 3840x2160 yuv422p10 | 262.6 fps | 551.0 fps | **+109.8%** |

Ten bits gains most, as it did on the encode side and for the same reason: a
16-bit plane is the one output that needs no conversion, so with no clamp it is
a device-to-device copy, and the host path's version of it was a 8.3 MB (1080p)
or 33.2 MB (2160p) transfer per frame.

## The one case that loses, and why

1080p 4:2:2 with alpha is 11% *slower* with a device destination at three
frames in flight, reproducibly, while the same code at depth 1 is 36% faster
and at 2160p is faster at every depth. `nsys` on that case alone, host
destination against device:

| | host | device |
| --- | ---: | ---: |
| all kernels | 645.9 ms | 702.8 ms |
| `k_entropy_decode` | 406.1 ms | 450.8 ms |
| device-to-host copies | 79.0 ms | 1.4 ms |

Device output removes 77.6 ms of copies and adds 56.9 ms of **kernel** time,
and the kernel that slowed down is the entropy decoder, which has nothing to do
with the output. The staging area the host path narrows into is the same buffer
the packet was staged into and the entropy decoder reads from, so those writes
and the copy engine's reads of them stay in L2; the caller's own planes are cold
and go to DRAM, taking bandwidth from the other frames in flight. The copies
that were removed ran on the copy engine, in parallel, so removing them does
not shorten the critical path -- while the added kernel time does.

That trade only goes the wrong way where the transfer was small enough not to
matter (6 MB a frame at 1080p) and the concurrent kernels are small enough for
DRAM bandwidth to be the shared resource. At 2160p the transfer is four times
larger and the saving dominates; at depth 1 there is no concurrency to lose.
A caller on that one combination should keep the host destination, or use depth
1 or 2 (+36% and +11%). Nothing here needs a fix in the codec: the cost is the
consumer's buffer being cold, which is the consumer's choice.
