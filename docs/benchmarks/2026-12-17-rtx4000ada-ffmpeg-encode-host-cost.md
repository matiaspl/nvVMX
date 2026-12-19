# Items 24 and 25: where the FFmpeg encode's host time goes

2026-12-17, same machine as
[the baseline](2026-12-16-rtx4000ada-baseline.md). This follows
[frames in flight](2026-12-16-rtx4000ada-frames-in-flight.md), which left the
FFmpeg encode as the one path that gained nothing from the queue while the
library gained 2.3-3.2x. Both items were questions, and the answer to both is
measurement, not code: **neither turned out to be worth implementing, and the
real lever is somewhere else.**

## Item 24: the packet buffer is not a cost

The encoder asks `ff_get_encode_buffer` for `width * height * 4` bytes a frame
-- 8 MB at 1080p, 33 MB at 2160p -- of which a packet uses 3-7%. Timed inside
the callback at 2160p yuva422p, over 60 frames:

| phase | one at a time | 3 in flight |
| --- | ---: | ---: |
| `ff_encode_get_frame` | 0.000 ms | 0.001 ms |
| feed (upload + launch, and the wait when not queued) | 4.973 ms | 1.721 ms |
| `ff_get_encode_buffer` | 0.006 ms | 0.016 ms |
| retrieve (`vmx_cuda_save` / `vmx_cuda_encode_retrieve`) | 0.083 ms | 0.194 ms |

`ff_get_encode_buffer` costs 6 to 16 microseconds a frame, because
libavcodec's default satisfies it from a pool and the block is reused. Asking
for a tighter bound would save nothing measurable. It does hold 33 MB of
pooled memory per 2160p encoder, which is worth knowing but is not what this
item claimed. **Closed, not done.**

## Item 25: the host cost is the upload, and nothing else

The same table answers it. With three frames in flight the codec's whole
host-side cost is 1.93 ms of a frame, and 1.72 of that is `feed`. The CUDA API
trace puts `cudaMemcpy2DAsync` at 97.6 ms over 240 calls for those 60 frames --
1.63 ms a frame -- so **feed is the upload and nothing else**: 24.9 MB of
planes at about 14.5 GB/s, which is host memory speed. There is no overhead
left in the wrapper or the library to remove.

What is left is FFmpeg's own frame handling, and whether queueing helps depends
on how many bytes a frame carries. Interleaved, three runs each, same source:

| case | bytes uploaded | one at a time | 3 in flight | |
| --- | ---: | ---: | ---: | ---: |
| 1080p yuv422p | 4.1 MB | 471-495 fps | 649-664 fps | **+34%** |
| 1080p yuva422p | 6.2 MB | 333-354 fps | 490-517 fps | **+41%** |
| 1080p yuv422p10 | 8.3 MB | 324-396 fps | 380-385 fps | level |
| 2160p yuv422p | 16.6 MB | 104.0-106.2 fps | 116.6-117.9 fps | **+12%** |
| 2160p yuva422p | 24.9 MB | 63.5-66.8 fps | 60.7-62.6 fps | **-7%** |
| 2160p yuv422p10 | 33.2 MB | 60.5-62.0 fps | 53.8-55.0 fps | **-10%** |

The ordering is by bytes a frame, not by plane count -- 10-bit 4:2:2 has three
planes and loses the most, alpha has four and loses less. Past about 25 MB a
frame the upload and FFmpeg's own pass over the same frame stop fitting
alongside each other, and overlapping them costs more than serialising them.
This is why the FFmpeg encoder defaults to `-async_depth 1`: every case is
level or better there, and the four that gain can opt in.

Things ruled out along the way, each by measuring: syscall counts (`mmap`,
`munmap` and the rest are within 2 calls of each other between depths),
OS-runtime time (`ioctl` differs by 0.35 ms a frame), per-frame CUDA
allocations (none -- 54 `cudaMalloc` and 18 `cudaHostAlloc` calls over a run,
all of them a slot's fixed set), and the packet buffer above.

## What would actually move it

Nothing in the encoder. The frame has to reach the device, and it is already
being moved at host memory speed in one pass. The only way to spend less is to
not move it: an encode entry point that takes a frame **already in device
memory**, and an FFmpeg encoder that accepts `AV_PIX_FMT_CUDA` input, so a
frame that a GPU decoder or filter produced never makes the round trip. The
decoder already has this in the other direction (`vmx_cuda_decode_rgb_to_device`
writing into an FFmpeg CUDA frame); `vmx_cuda_encode_to_device` is the mirror
image only on the output side -- it still takes a host frame. Recorded as plan
item 26.
