# The packet layout kernel: item 30

RTX 4000 Ada Generation, CUDA 13.1, clang CUDA mode, `-DVMXCUDA_CUDA_ARCH=89`.
Kernel times from `ncu -k k_packet_layout --metrics gpu__time_duration.sum` for
the isolated figures and `nsys` over 120 frames for the in-situ ones.
Throughput from `vmxcli bench`, 200 frames, median of three. The baseline is
this tree at commit `b36efcf` with only `vmx_entropy_kernels.cu` reverted, so
the transform work of item 29 is in both sides and nothing else moved.

## What was wrong

`launch_pack_packet` launched it `<<<1, 1>>>`. One thread, on a GPU with 48 SMs.

The kernel's own comment read "Only the prefix calculation is serial", which is
true of the data and false of the work: a prefix sum is a scan, and a scan
parallelises. The comment justified the launch shape instead of questioning it,
and nothing in the plan had looked at the kernel since.

Its inner loop was two dependent global loads deep -- `EncodeStream::lengths` is
a pointer, so `streams[i].lengths[ac]` loads the pointer from a 56-byte stride
and then the length through it -- run `2 * slices * planes` times, 1080 of them
for a 2160p frame with four planes, strictly one after another. The profile:
`long_scoreboard` 15.3 cycles of stall per issued instruction, `wait` another
2.0, DRAM throughput 0.03%, L1 sector hit rate 78%. Not a miss problem. A
dependent load on a single thread pays its full latency even on a hit, because
there is no second warp to issue in the gap.

## The change

One thread per slice section, 256 threads to a block, one block. Each thread
reads its own section's plane lengths, the block scans the sections with a
warp-shuffle scan and a carry across chunks, and every offset and section
length field is then written in parallel. The terms are summed in the order the
serial version walked them -- for each section its own four-byte length field
and then one term per plane, DC sections before AC -- so the offsets come out
identical by construction rather than by testing.

Three details were worth getting right:

- **The early returns.** The serial version bailed at the first section that
  did not fit; a scan only knows the total at the end. Two of the three checks
  hoist cleanly -- a header that does not fit, and the OR over the per-stream
  overflow flags -- and the third becomes one comparison of the total against
  `capacity`. The observable result is the same: `result[0]` is zero if and
  only if any flag is set, the header does not fit, or the total overruns.
  Writes of the four-byte fields are individually bounded so that an
  overrunning packet still writes nothing past the buffer.
- **`result[1]`, the preview length.** The serial version set it after the DC
  pass, so on a failure in the AC pass it held a real value next to a zeroed
  `result[0]`. Both callers return `ERR_BUFFER_OVERFLOW` on `result[0]` before
  reading `result[1]`, so the parallel version writes both only on success. The
  case of no slices at all needs `result[1]` seeded with the header length,
  since there is then no last DC section to write it.
- **The per-section plane lengths in registers.** Written as
  `for (p = 0; p < planes; ++p)` with `planes` known only at run time, the
  four-element array cannot be indexed by a constant, so it lands on the stack
  -- `cuobjdump -res-usage` showed `STACK:16` and every read of it going to
  local memory. Running the loop to `MAX_PLANES` with a `p < planes` guard
  inside makes the bound a compile-time constant; `STACK:0`, registers 33 to
  40, and about 9% off the 2160p time.

## The kernel

| | 1080p | 2160p |
| --- | ---: | ---: |
| `ncu`, isolated, before | 190 µs | 375 µs |
| `ncu`, isolated, after | **5.63 µs** | **8.03 µs** |
| | **33.7x** | **46.7x** |
| `nsys` depth 1, before -> after | 95.5 -> 3.3 µs | 311.5 -> 6.0 µs |
| `nsys` depth 3, before -> after | 156.1 -> 4.6 µs | 797.5 -> 6.7 µs |
| share of encode kernel time, depth 3 | 15.9% -> **0.6%** | 26.2% -> **0.3%** |
| `long_scoreboard` stall per instruction | 15.3 -> 8.9 | 15.4 -> 11.9 |

The old kernel was 2.6x slower at depth 3 than at depth 1 (312 to 798 µs),
because a latency-bound single thread has nothing to hide contention behind.
The new one is 1.1x (6.0 to 6.7), which is the same observation from the other
side: 256 threads have each other.

Encode kernel time per frame, all kernels:

| | before | after | |
| --- | ---: | ---: | ---: |
| 1080p depth 1 | 787.3 µs | 694.9 µs | -11.7% |
| 1080p depth 3 | 978.6 µs | 814.7 µs | -16.7% |
| 2160p depth 1 | 2444.9 µs | 2135.0 µs | -12.7% |
| 2160p depth 3 | 3043.5 µs | 2197.9 µs | -27.8% |

## Throughput, and why most of that 27.8% is not real

`vmxcli bench`, 200 frames, median of three:

| case | pattern | depth | encode fps | decode fps |
| --- | --- | --- | --- | --- |
| 1920x1080 | 2 | 1 | 799.6 -> 859.2 (+7.5%) | 722.6 -> 706.4 (-2.2%) |
| 1920x1080 | 2 | 3 | 1884.2 -> 1928.9 (+2.4%) | 1436.8 -> 1435.4 (-0.1%) |
| 1920x1080 | 3 | 1 | 750.0 -> 802.6 (+7.0%) | 471.6 -> 465.2 (-1.4%) |
| 1920x1080 | 3 | 3 | 1748.8 -> 1761.4 (+0.7%) | 1111.1 -> 1125.3 (+1.3%) |
| 3840x2160 | 2 | 1 | 228.3 -> 245.3 (+7.4%) | 164.5 -> 162.8 (-1.0%) |
| 3840x2160 | 2 | 3 | 468.3 -> 470.9 (+0.6%) | 268.6 -> 271.5 (+1.1%) |
| 3840x2160 | 3 | 1 | 211.4 -> 224.4 (+6.1%) | 126.4 -> 127.1 (+0.5%) |
| 3840x2160 | 3 | 3 | 428.1 -> 423.9 (-1.0%) | 276.2 -> 262.4 (-5.0%) |

The kernel is not on the decode path at all, so that column is this
measurement's noise floor: **about +-2%, and -5.0% in one case**. Which means
the depth-3 encode column, +0.6% to +2.4% and once -1.0%, is noise too. The
only real gain is at depth 1, +6.1% to +7.5%.

A 46x faster kernel that was 26.2% of encode kernel time bought nothing at
depth 3. The arithmetic says why. At 2160p:

| | kernel time saved | frame time saved |
| --- | ---: | ---: |
| depth 1 | 305 µs | 4380 -> 4077 µs = **303 µs** |
| depth 3 | 791 µs | 2135 -> 2124 µs = **12 µs** |

At depth 1 the two agree to within 2 µs: with one frame in flight the kernel's
whole duration is on the critical path and removing it removes exactly that.
At depth 3, 779 µs of the 791 was *overlapped* -- a one-thread kernel occupies
one SM and leaves 47 for the other frames' work, and `nsys` sums kernel
durations whether or not they overlap. 1080p depth 1 agrees the same way: 92 µs
of kernel against 87 µs of frame.

So "26.2% of encode kernel time" was never 26.2% of anything that mattered once
frames were in flight. The honest summary of this item is: a third to a half of
the per-frame encode **latency** reduction at 2160p (303 µs of 4.38 ms), which
matters for a live transport, and no throughput gain at the queue depth the
library actually ships with.

That also revises item 29's reading of the same table. Shares of summed kernel
time are a guide to what to profile next, not to what a change will be worth;
the only honest test of the latter is wall time at the depth the thing runs at.

## Correctness

- `vmx_gpu_tests verify`: backend equivalence OK, 13 cases, every one "cuda
  identical / decode identical" -- the encoder's bytes match the CPU reference.
- `vmx_gpu_tests pipeline`: 8 cases identical. `plane`: all three sizes
  identical. `vmx_tests`: ALL PASS, which includes loading and decoding a
  preview truncated at `result[1]` -- the field this change had to re-derive.
- `vmxcli roundtrip`: psnr 39.0854 / 39.1558 / 39.1497 at 320x240, 1080p and
  2160p, all unchanged.
- `decdiff` sweep, 5 sizes x 4 qualities x 4 patterns: 80 of 80 identical.
- FFmpeg encode: the elementary stream is byte-identical at both sizes. The
  `.mkv` hashes differ, but so do two muxes from the *same* library -- Matroska
  writes a random segment UID -- which is why the control was run.
- A new check of the failure paths this change restructured, added to
  `vmx_gpu_tests verify` as "packet buffer overflow": capacities of 1, 5, 6,
  half the packet and one byte short all give `ERR_BUFFER_OVERFLOW` with a size
  of zero, and the exact capacity succeeds and produces the same bytes as a
  roomy one, at 320x240, 1080p and 2160p. The serial kernel was built against
  the same test and passes every case with identical packet sizes, so the test
  describes the format's contract rather than this implementation. The path had
  no coverage before: the one existing assertion about it sits in the libvmx
  parity harness, which is not built here.
- `compute-sanitizer`: memcheck 0 errors on `verify`, `pipeline` and `plane`;
  **racecheck 0 hazards** and synccheck 0 errors, which is the check that
  matters for a kernel that is all barriers and shared memory.

## Found while checking it

`compute-sanitizer --tool initcheck` reports 60 uninitialized reads at 320x240,
all of them the device-to-host copy in `runEntropyEncode`. They are
**pre-existing** -- the baseline build reports the same 60 -- and benign:
`lens` holds four words per stream, the encoder writes three of them (DC bytes,
AC bytes, overflow flag), and the host copies the whole array back while
reading only those three. One unwritten word per stream, 15 slices x 4 planes =
60. Worth zeroing at allocation so that these stop masking a real report, but
it is not this change and it is not a bug. Recorded as item 32.
