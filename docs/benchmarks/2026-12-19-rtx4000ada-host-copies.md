# The host path again: items 4-7

RTX 4000 Ada Generation, CUDA 13.1. Copy sizes and times from `nsys`, exported
to sqlite and grouped by `copyKind` and `bytes`, so each copy can be named by
its size. Phase times from a harness that calls the synchronous API directly
and times each call, median of 60 frames.

## Where the copies actually are

The section this comes from opens by saying it "was written expecting the host
path to dominate", and item 1 already found it did not. Measuring it again, now
that items 18, 21 and 26 have added the queued and device-memory paths, the
expectation is wrong in a second way: the copies that cost are not the ones
these items name.

Every memcpy in a 2160p frame, by size:

| | bytes | per frame | what it is |
| --- | ---: | ---: | --- |
| H2D | 33,177,600 | **1998 µs** | the source frame |
| D2H | 33,177,600 | **1258 µs** | the decoded frame |
| H2D | 16,588,800 | 15 µs | setup, twice in the whole run |
| D2H | ~1,620,000 | 8 µs each | the packet, DC and AC sections |
| H2D | ~1,620,000 | 8 µs each | the packet, going back in |

The frame is 96% of all copy time. The packet -- the thing items 4, 6 and 7 are
about -- is about 50 µs a frame in each direction, against 3.3 ms for the frame
itself. Copy time in total (2040 H2D + 1325 D2H + 107 memset = 3472 µs) does
rival kernel time (3593 µs), which is what the plan said; it is simply not the
packet that makes it so, and the frame copies are what items 21 and 26 already
removed for callers who can hand over device memory.

Copy time also barely moves with queue depth -- 2040 µs at depth 1 against
2093 at depth 3 -- while kernel time does. The copies are the part of the frame
that frames in flight cannot hide.

## What each item turned out to be

Phase times through the synchronous API, which is the only path these items
touch:

| | 1080p | 2160p |
| --- | ---: | ---: |
| `vmx_cuda_encode_bgra` | 1.756 ms | 5.997 ms |
| `vmx_cuda_save` | 0.152 ms | 0.799 ms |
| `vmx_cuda_load` | 0.393 ms | 2.109 ms |
| `vmx_cuda_decode_bgra` | 4.479 ms | 11.633 ms |

**Item 4, one synchronisation per frame on the host-output encode path.** Only
the synchronous path reaches it: the FFmpeg encoder calls
`vmx_cuda_encode_submit_*` and `vmx_cuda_encode_retrieve` whenever
`async_depth > 1`, and those already go through `encode_packet`, which builds
the finished packet on the device. `vmx_cuda_save`, where the remaining host
passes land, is 0.15 ms and 0.80 ms. At 2160p depth 1 the whole encode frame is
4.08 ms against 2.14 ms of kernels and 2.00 ms of source upload, which leaves
nothing meaningful for the host passes to be hiding in.

**Item 5, `dStaging_` reallocation inside the frame loop. Does not fire in
steady state.** `cudaMalloc` is called 34 times over a 20-frame run and 34
times over an 80-frame run -- identical, so every one of them is startup. The
staging grows to the stream's worst case and stays. It remains a real jitter
hazard, since a sudden jump in packet size calls `cudaFree` mid-stream and that
synchronises the whole device at about 244 µs a call, but it is not a
throughput item and it will not show in any steady benchmark.

**Item 7, decoder input without the host shuffling. Already done, for the path
that matters.** `Codec::load` has taken a `copyPayload` flag since before this
plan, and `submit_decode` -- behind every `vmx_cuda_decode_submit_*` -- passes
`false`, records per-slice spans into the caller's own buffer, and uploads the
packet as it stands to `runEntropyDecodeSpans`. The FFmpeg decoder uses that
whenever `async_depth > 1`. Only `vmx_cuda_load` still passes `true` and then
has `runEntropyDecode` gather the per-slice vectors back into one buffer: two
host copies, on the synchronous path alone.

**Item 6, page-locked allocation.** This is the half with something in it, and
the measurement below is the reason.

## Page-locked caller buffers

A caller's pageable frame buffer forces the driver to stage every transfer
through a pinned buffer of its own, which is what makes the library's
`cudaMemcpyAsync` on it block. Nothing in the library can fix that; only the
caller's allocation can. So the library now offers one:

```c
void* vmx_cuda_host_alloc(size_t bytes);
void  vmx_cuda_host_free(void* buffer);
```

It is `cudaHostAlloc` behind the plain-C++ backend seam the rest of the library
uses, with a stub returning `NULL` in a CPU-only build and on a machine with no
usable device, so a caller falls back to its own allocation rather than
failing. No instance is involved. Measured through the public API, same pixels,
median of 60:

| | | pageable | page-locked | |
| --- | --- | ---: | ---: | ---: |
| 1920x1080 | encode | 522.2 fps | **609.4 fps** | +16.7% |
| | decode | 205.7 fps | **219.5 fps** | +6.7% |
| 3840x2160 | encode | 147.2 fps | **164.4 fps** | +11.7% |
| | decode | 72.6 fps | **77.3 fps** | +6.5% |

Encode gains more than decode because the source frame is the larger copy
(1998 µs against 1258) and, at 16.6 GB/s against the download's 26.4, the
slower one.

**Who it helps, and who it does not.** This is for callers that own their frame
buffers -- the library's own consumers, Open Media Transport among them. The
FFmpeg wrapper cannot use it: its input is `frame->data[0]`, which FFmpeg
allocated, and its output packet comes from `ff_get_encode_buffer`. Copying
into a page-locked buffer first would cost more than it saves. The wrapper's
route to the same win is the one it already has, `-hwaccel cuda` with device
memory on both ends, which skips the copy rather than speeding it up.

## Correctness

A speed-only change, so the test is that nothing moved:

- New in `vmx_gpu_tests verify`, "page-locked host buffers": the same pixels
  encoded from a page-locked buffer and from a pageable one must give the same
  packet byte for byte, at 320x240, 1080p and 2160p. Also that freeing a null
  pointer is a no-op and that a zero-byte request returns null.
- `verify` backend equivalence OK, `pipeline` and `plane` identical,
  `vmx_tests` ALL PASS, `vmxcli roundtrip` psnr 39.1558 unchanged, 18 of 18
  decdiff combinations identical, `compute-sanitizer` memcheck 0 errors.
- The CPU-only build (`-DVMXCUDA_WITH_CUDA=OFF`) compiles and passes, which is
  the stub path.

## What this leaves

Items 4 and 7 are worth doing only if the synchronous API matters to somebody:
both are confined to it, and both are bounded by the figures above -- 0.8 ms of
`vmx_cuda_save` and roughly 1 ms of double-copied packet inside
`vmx_cuda_load`, at 2160p. Neither touches the queued path, which is what the
FFmpeg wrapper and any throughput-minded caller use. Item 5 is a one-line
memset away from closing and should go in whenever something else touches that
allocation. The zero-copy half of item 6 -- handing back the page-locked buffer
the GPU wrote instead of copying out of it -- is untouched, and nvProRes's
caveat about a one-off ~24 ms per slot still applies to it.
