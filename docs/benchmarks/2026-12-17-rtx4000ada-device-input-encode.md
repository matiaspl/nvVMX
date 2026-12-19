# Item 26: encoding from device memory

2026-12-17, same machine as
[the baseline](2026-12-16-rtx4000ada-baseline.md). This is what
[items 24 and 25](2026-12-17-rtx4000ada-ffmpeg-encode-host-cost.md) left as
the only real lever on the encode path: the frame is already moved in one pass
at host memory speed, so the way to spend less is not to move it at all.

## What it is

Two library entry points that read the caller's frame where it already sits in
CUDA memory:

```c
int vmx_cuda_encode_submit_device(VMXCUDA*, int format,
                                  const uint8_t* const* data, const int* stride,
                                  int interlaced, void* stream);
int vmx_cuda_encode_submit_device_planes(VMXCUDA*, int bytesPerSample,
                                         const uint8_t* const* data, const int* stride,
                                         int interlaced, void* stream);
```

and an FFmpeg encoder that accepts `AV_PIX_FMT_CUDA`, so a frame an NVDEC
decoder or a CUDA filter produced is encoded without a round trip:

```
ffmpeg -hwaccel cuda -hwaccel_output_format cuda -i in.mkv -c:v vmx_cuda out.mov
```

There is no synchronous device form. A queue of depth 1 waits for each frame in
turn, exactly as the synchronous path does, and measured slightly faster than
it (724 vs 688 fps at 1080p uyvy), so device input is offered through
submit/retrieve only and the FFmpeg encoder turns the queue on for it.

Two things the host path did not need:

* **Ordering.** The caller produced the frame on their own stream, which a
  slot's non-blocking stream is not ordered against. Each submit records an
  event on the caller's stream and has the slot's stream wait for it.
* **Lifetime.** The host path hands the pixels to the codec and the caller's
  buffer is free when submit returns. A device frame is read in place, so it
  must stay valid until its packet is retrieved. In the FFmpeg encoder that is
  the difference between `av_frame_copy_props` (software: release the buffer at
  once, which is worth 89,000 fewer page faults over 200 frames) and
  `av_frame_move_ref` (CUDA: hold the frame until the packet comes back, or the
  pool could hand the same memory to the next producer mid-encode).

## Correctness

Device input must produce exactly the packet host input produces. `vmx_gpu_tests
pipeline` now encodes every case twice, from the host and from CUDA memory, and
compares both against the synchronous reference at depths 1-4:

```
   320x240  bgra : identical (host and device input)
  1920x1080 uyvy : identical (host and device input)
  1920x1080 bgra : identical (host and device input)
  1920x1080 p216 : identical (host and device input)
  1920x1080 uyva : identical (host and device input)
  3840x2160 uyvy : identical (host and device input)
  1920x1080 nv12 : identical (host and device input)
  1920x1080 yv12 : identical (host and device input)
```

Through FFmpeg, the same source encoded as software and as `hwupload`ed CUDA
frames gives byte-identical files for all seven formats the encoder accepts in
software: yuv422p, yuva422p, yuv422p10le, uyvy422, yuyv422, bgra, bgr0.
Timestamps are identical across `-async_depth` 1 and 3 (25 packets each), and
`compute-sanitizer --tool memcheck` reports 0 errors on `pipeline`, `verify` and
`device`.

## What it saves

`vmx_gpu_tests device` runs the same encode twice over the same bytes at the
same pinned quality, 3 frames in flight, once from host memory and once from
CUDA memory. The only difference is the upload:

| | host | device | |
| --- | ---: | ---: | ---: |
| 1920x1080 uyvy | 1903.1 fps | 2180.5 fps | +14.6% |
| 1920x1080 bgra | 1363.3 fps | 1541.2 fps | +13.1% |
| 1920x1080 yuv422p | 1633.4 fps | 1795.9 fps | +9.9% |
| 1920x1080 yuva422p | 1298.9 fps | 1496.3 fps | +15.2% |
| 1920x1080 yuv422p10 | 972.8 fps | 1525.0 fps | **+56.8%** |
| 3840x2160 uyvy | 632.1 fps | 748.1 fps | +18.3% |
| 3840x2160 bgra | 436.6 fps | 490.3 fps | +12.3% |
| 3840x2160 yuv422p | 558.0 fps | 667.7 fps | +19.7% |
| 3840x2160 yuva422p | 411.6 fps | 490.4 fps | +19.1% |
| 3840x2160 yuv422p10 | 231.3 fps | 400.5 fps | **+73.1%** |

Ten bits gains by far the most, and for a reason worth stating: a 16-bit frame
is the one input the codec does not convert at all. Its planes are already the
codec's own layout, so the host path is a pure strided `cudaMemcpy2DAsync` of
8.3 MB (1080p) or 33.2 MB (2160p) per frame, and removing it removes almost the
whole cost of the frame. The 8-bit formats spend part of their time in a
conversion kernel that device input does not touch, so the share the upload
held is smaller.

This is the saving item 25 predicted: it measured 1.72 ms a frame of
`cudaMemcpy2DAsync` inside a 1.93 ms host budget at 2160p, and that is what
device input gives back.

## What it does not save, and why

End to end through FFmpeg's own NVDEC chain, **nothing changes**:

| | device input | round trip | NVDEC alone |
| --- | ---: | ---: | ---: |
| 1920x1080, 3 in flight | 184.8 fps | 187.2 fps | 258.3 fps |
| 3840x2160, 3 in flight | 72.5 fps | 72.3 fps | 121.9 fps |

CPU time is the same too (2160p: 13.43 s user / 0.72 s sys against 13.35 /
0.79, for 300 frames). The H.264 decode is the larger share of that pipeline,
and FFmpeg runs the download and the `swscale` 4:2:0 to 4:2:2 pass on other
threads, behind it. So the upload the round trip performs is not on the
critical path of *that* chain, and taking it away cannot speed it up.

The feature is worth having anyway, and the two tables together say exactly
why: the saving is real at the codec, 10-20% for 8-bit and 57-73% for 10 bits,
and it shows up for a caller whose producer is not itself the bottleneck -- an
application feeding nvVMX from its own CUDA pipeline, which is the case the
entry points exist for. It does not show up when something slower sits in front
of it.

## Formats

From CUDA memory the FFmpeg encoder takes every format it takes in software
except one, plus two it refuses in software:

| sw_format | from CUDA | note |
| --- | --- | --- |
| yuv422p, yuva422p | yes | planes, read in place |
| yuv422p10le | yes | 16-bit planes, a device-to-device copy |
| uyvy422, yuyv422, bgra, bgr0 | yes | converted on the device |
| nv12, yuv420p | yes | **CUDA only**: chroma upsampled on the device |
| p216le | no | use yuv422p10le |

4:2:0 is accepted from CUDA memory and refused in software on purpose. A
software caller should hand over 4:2:2 and keep the chroma; a frame NVDEC just
produced is already 4:2:0, and reading it in place beats moving it twice to
convert it. The queue now takes nv12 and yv12 from the host as well, which
matches what the synchronous entry points have always accepted.

`p216le` is the exception because the two P216s differ: OMT's carries its ten
bits in the low end of each word, FFmpeg's in the high end, and the wrapper
shifts every sample on the way in. That pass only exists on the host. The same
mismatch is why NVDEC's `p010`/`p016` are not accepted either -- those would
need a shift *and* 16-bit 4:2:0 chroma upsampling, which is a kernel that does
not exist yet. Ten-bit 4:2:2 in CUDA memory goes through yuv422p10le, which
needs neither.

## What this cost to get right

* A `switch` label moved to the wrong side of a `break`, so yuv422p,
  yuv422p10le, uyvy422 and yuyv422 all fell through into the P216 case and were
  refused as "p216 in CUDA memory". Caught by the byte-identity run, which went
  from 5 of 6 to 1 of 6 formats.
* The 4:2:0 test refilled **one** device buffer per submit, which with frames in
  flight is overwritten while the device is still reading it. It passed on its
  own and failed under `compute-sanitizer`, whose timing shift exposed the race.
  One buffer per queued frame fixed it. The 4:2:2 cases already did this.
* `vmx_gpu_tests` had no CUDA header outside the libvmx parity build, so the
  device cases could not allocate their own memory. It now gets the runtime's
  include and link whenever the CUDA backend is built, as any caller of the
  device entry points needs.
