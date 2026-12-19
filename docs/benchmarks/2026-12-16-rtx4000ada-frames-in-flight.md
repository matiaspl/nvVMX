# Item 18: several frames in flight

2026-12-16, same machine as
[the baseline](2026-12-16-rtx4000ada-baseline.md) (RTX 4000 Ada, four AMD EPYC
9474F vCPUs), measured with `tools/gpu_bench.sh`, which now reports every stage
twice: one frame at a time, then `GPU_BENCH_DEPTH` frames in flight.

The library gained a submit/retrieve surface. `vmx_cuda_set_queue_depth()`
makes one slot per frame in flight -- a stream, an event, the device buffers,
the entropy arena, the pinned staging buffers -- and `*_submit_*` queues a frame
on the next slot without waiting, while `*_retrieve` waits for the oldest and
hands it back. Submission order is retrieval order. Depth 1, the default,
allocates one slot and behaves exactly as the old calls, which are unchanged.

Three things changed along the way, all of which also affect depth 1:

* **The decoder no longer gathers the packet on the host.** `Codec::load()` can
  now record where each slice's two streams sit inside the caller's packet
  instead of copying them out, and the GPU decoder uploads the packet as it
  stands and decodes from those offsets. That removes two full host passes over
  the compressed frame.
* **The encoder assembles the packet on the device** on this path, as the
  device-output encoder already did, so the only host pass is the one copy out
  of pinned memory into the caller's buffer.
* **The entropy arena is sized from the bitstream bound** rather than from the
  plane stride. No VMX1 codeword exceeds 33 bits and an AC stream holds at most
  one codeword per coefficient, so 33 bits per coefficient bounds a stream.
  At 2160p with four planes this is 104 MB a slot instead of 398 MB, which is
  what makes three slots affordable. A bound that was too tight would surface
  as `VMXCUDA_ERR_BUFFER_OVERFLOW`, never as a corrupt packet, because the
  writer bounds-checks every word against the arena.

## Correctness

* `vmx_gpu_tests verify` still reports byte-identical packets and identical
  decoded pixels for all 13 cases, with the same byte counts as before this
  change, so the synchronous path and the tighter arena are both sound.
* A new `vmx_gpu_tests pipeline` covers the queue itself over six cases
  (320x240 bgra, 1080p uyvy/bgra/p216/uyva, 2160p uyvy) at depths 1 to 4:
  packed-input encode, planar-input encode, packed decode output and planar
  decode output must each match what the same frames produce one at a time, and
  the queue must report `QUEUE_EMPTY` when nothing was submitted,
  `QUEUE_FULL` past the depth, and `QUEUE_FULL` for a synchronous call made
  while frames are in flight. Rate control is pinned off for the comparison;
  see "Rate control lags" below.
* 112 further decodes (seven sizes including ragged heights and 4K, four
  qualities, four patterns) still match the CPU decoder.
* `compute-sanitizer --tool memcheck` reports no errors over `verify` or
  `pipeline`.
* Through FFmpeg, a 23-frame clip decoded with `-async_depth 1` and
  `-async_depth 3` gives the same `framemd5` for every frame, for a clip
  encoded either way.

## The library

`vmxcli bench`, which encodes and decodes every frame in one process and times
each stage itself. Three frames in flight against one at a time:

| case | enc 1 | enc 3 | | dec 1 | dec 3 | |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1080p uyvy | 687.6 fps | 1854.8 fps | **2.70x** | 588.4 fps | 1202.0 fps | **2.04x** |
| 1080p bgra | 548.9 fps | 1405.5 fps | **2.56x** | 587.4 fps | 1071.3 fps | **1.82x** |
| 1080p p216 | 351.0 fps | 875.1 fps | **2.49x** | 222.2 fps | 560.4 fps | **2.52x** |
| 2160p uyvy | 199.0 fps | 466.1 fps | **2.34x** | 180.5 fps | 275.9 fps | **1.53x** |
| 2160p bgra | 136.8 fps | 437.3 fps | **3.20x** | 170.9 fps | 254.7 fps | **1.49x** |
| 2160p p216 | 94.2 fps | 212.6 fps | **2.26x** | 84.8 fps | 197.7 fps | **2.33x** |

This is nvProRes's range for the same change (encode 1.9-2.6x, decode to
pageable memory 590 -> 1420-1510 fps at 1080p; this decoder reaches 1202 from
588). The kernels' share of the wall time now reads above 100% in every case,
up to 195%, because frames overlap: at 1080p uyvy the GPU runs 2.213 ms of
kernels and 0.811 ms of copies inside a 1.300 ms frame.

Depth is worth sweeping per case. At 1080p uyvy the encode is saturated by
depth 3 and the decode keeps climbing to about depth 5:

| depth | enc fps | dec fps |
| --- | ---: | ---: |
| one at a time | 688 | 588 |
| 1 | 724 | 507 |
| 2 | 1309 | 881 |
| 3 | 1860 | 1213 |
| 4 | 1875 | 1393 |
| 5 | 1850 | 1407 |
| 6 | 1908 | 1370 |

Depth 1 is the queue with a single slot, so nothing overlaps and it only shows
what the path itself costs: the encode comes out slightly ahead of one at a
time, since assembling the packet on the device replaces a host pass over it,
and the decode comes out behind, since its image now leaves through a pinned
buffer and a host copy that only pays for itself once frames overlap.

## Through FFmpeg

| case | enc 1 | enc 3 | | dec 1 | dec 3 | | source floor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1080p yuv422p | 458.3 | 493.8 | **+7.7%** | 329.3 | 508.4 | **+54%** | 997.0 |
| 1080p yuva422p | 387.4 | 389.4 | +0.5% | 295.1 | 460.0 | **+56%** | 747.4 |
| 1080p yuv422p10 | 338.4 | 339.1 | +0.2% | 281.0 | 427.3 | **+52%** | 598.1 |
| 2160p yuv422p | 146.1 | 146.7 | +0.4% | 126.3 | 157.4 | **+25%** | 248.3 |
| 2160p yuva422p | 92.2 | 77.9 | **-16%** | 106.0 | 126.6 | **+19%** | 114.6 |
| 2160p yuv422p10 | 70.1 | 62.0 | **-12%** | 103.3 | 124.4 | **+20%** | 99.3 |

Decode gains everywhere. Encode does not, and the reason is in the last
column: through the FFmpeg CLI the encode is host-bound, and the two cases that
lose are the two already running at 62-68% of what FFmpeg needs just to read
and pass the frames. The profiler agrees -- with three frames in flight the
encode's kernels are 17% of the wall time at 2160p 10-bit and 31% with alpha,
against 114-195% for every decode row. There is no GPU idle time left to
recover there, and three frames' working sets cost about a thousand extra minor
page faults a frame at 2160p, which is most of the difference.

So **the FFmpeg encoder defaults to `-async_depth 1` and the decoder to 3**.
The library's own numbers above are what an encoder fed faster than the CLI
feeds it will see; raise `-async_depth` for one of those.

## What this cost to get right

Three host-side mistakes each cost more than the overlap gained, and each was
found by measuring rather than by reading the code:

1. **Pinned staging for the input.** Copying the caller's image into a per-slot
   pinned buffer before the upload looked like the textbook move. It is a
   pessimisation: CUDA has already consumed a pageable source when
   `cudaMemcpyAsync` returns, and its own staged copy overlaps its host pass
   with the transfer, while ours does not. Removing it was worth 10% to 66%
   (1080p uyvy encode 1448 -> 1855 fps, 2160p uyvy 294 -> 487, 1080p p216
   587 -> 930).
2. **Reallocating the pinned packet buffer.** Sized to each frame's exact
   packet, it re-page-locked on every new maximum: 77 `cudaHostAlloc` /
   `cudaFreeHost` pairs over 300 frames, 86 ms, each stalling the device.
   Rounding the reservation well up leaves only the fixed set-up allocations.
3. **Holding the input frames.** The wrapper kept each queued frame for its
   timestamps. With three alive at once FFmpeg's allocator stopped reusing its
   buffers and faulted in a fresh one per frame -- 89,000 extra minor faults
   over 200 frames at 1080p 10-bit, and a 34% loss on that case. The pixels
   are on the device when submit returns, so the wrapper now copies the
   frame's properties and gives the buffer straight back. The faults fall to
   the one-at-a-time count exactly, and in an interleaved A/B at 1080p the
   8-bit encode went from level to +34% and the alpha encode to +41%, while
   the 10-bit one came back from -34% to level.

## Rate control lags

The profile's rate control reacts to a frame's size when its packet is
collected, so with a queue it follows the target bitrate a queue's length
later. The bitstream stays valid and the quality trajectory of the first frames
differs; after that it tracks as before. This is why `vmx_gpu_tests pipeline`
pins the quality before comparing, and why the same source encoded at depth 1
and depth 3 gives files of slightly different size (746580 against 702740 bytes
for a 23-frame 640x360 clip) while decoding identically at either depth.

## Item 19, CUDA graphs

Not worth doing on this evidence. The point of graphs is launch overhead, and
the traces put `cudaLaunchKernel` at 6.7 ms over 660 calls for 60 frames at
2160p -- 0.11 ms a frame, against a 12.8 ms frame. At 1080p it is 12-14 ms over
1800 calls for 300 frames, 0.045 ms a frame. Even eliminated entirely it would
not show against the 2-5% run-to-run spread.
