# The per-codeword cost of the entropy decoder

RTX 4000 Ada Generation (48 SMs, 192 schedulers, 40 MB L2, 20 GB), CUDA 13.1,
clang CUDA mode, `sm_89`. Measured 2026-12-17.

This is the item 12 follow-up its own note named -- *"a wider window ... or two
codewords an iteration, might be worth another 10-20%; that is a new item if
the decoder ever needs it again"* -- and it is also where item 13 was tested and
dropped. `k_entropy_decode` is **1.50 to 1.68x** faster; library decode gains
**0 to +30%** and FFmpeg decode **+2.6 to +12.8%**, by how much of the frame the
kernel was.

## Item 13's premise does not hold

Item 13 ("coefficients in L2-sized chunks", from nvProRes 34) assumed the
decoder's scattered 2-byte stores miss the L2 cache at 2160p, where the
coefficient arrays are about 50 MB against this card's 40 MB. The plan already
flagged it as needing re-measurement. It does not survive one. `ncu` on the
worst case the codec has -- 2160p noise, four planes, the case where the stores
are most scattered and most numerous:

| | before any of this work |
| --- | ---: |
| DRAM throughput | 2.44% of peak |
| memory throughput | 5.00 GB/s |
| L2 hit rate | 75.8% |
| compute (SM) throughput | 16.8% |

and the stall breakdown, as cycles between two issued instructions:

| stall | cycles | share |
| --- | ---: | ---: |
| **wait** (fixed-latency execution dependency) | 3.11 | 58% |
| selected (the issue itself) | 1.00 | 19% |
| long scoreboard (global memory) | 0.45 | 8% |
| short scoreboard | 0.33 | 6% |
| branch resolving | 0.21 | 4% |
| no instruction | 0.15 | 3% |
| not selected | 0.02 | <1% |

Everything memory could possibly account for is the 8%, and three quarters of
the accesses already hit L2. Chunking the coefficients attacks a cost that is
not there. **Item 13 is dropped**, not deferred: the premise is measured false
at the size it was written for.

What the same measurement says instead is that the kernel waits on its own
arithmetic, which is what item 12 found and what this item acts on.

## Why occupancy is not the lever either

The launch is `dim3(slices, 2)` blocks of one thread: 136 streams at 1080p, 270
at 2160p, against 192 schedulers that hold 12 warps each. Achieved occupancy is
6.4%, or 3.05 warps per SM, and it is the grid that limits it, not registers or
shared memory -- there are simply not enough independent streams, and a VMX1
slice's planes are concatenated without offsets of their own, so no more can be
made without changing the bitstream. Packing streams into full warps was
measured and rejected on nvProRes (their item 33) and nothing here changes that.

The DC and AC streams are also not equal: a 1080p luma slice has 480 DC
codewords against 30720 AC coefficient slots, so the DC blocks retire early and
the kernel's duration is the time **one thread** takes to decode **one slice's
AC stream**. With roughly one warp per scheduler there is nothing to hide
latency behind. The whole of the kernel's cost is therefore
instructions x cycles-per-instruction on a single thread, and both factors are
what this item moves.

## What was changed

Five changes, each measured on its own. Per-codeword kernel figures, `ncu`
`gpu__time_duration.sum`, median of adjacent launches:

| | 1080p wave | 1080p noise | 2160p wave | 2160p noise |
| --- | ---: | ---: | ---: | ---: |
| before | 721 us | 2.56 ms | 1.49 ms | 5.41 ms |
| 1. shorter length chain | 649 | 2.30 | 1.35 | 4.90 |
| 2. no per-symbol bounds branch | 589 | 2.09 | 1.24 | 4.48 |
| 3. nested refill, deferred byte swap | 497 | 1.77 | 1.06 | 3.92 |
| 4. two-step sign-magnitude inverse | 485 | 1.72 | 1.03 | 3.81 |
| 5. count taken when the window moves | **433** | **1.52** | **0.99** | **3.61** |
| | **1.66x** | **1.68x** | **1.51x** | **1.50x** |

**1. The length chain, 10 dependent instructions to 6.** The next codeword's
position waits on this one's length and on nothing else, so that path is what
costs. It ran: read the leading bit, shift the window by it, `__clzll` (a
32-bit count on each half and a select), clamp the count, double it, add the
leading bit back, add one, shift. Clearing the leading bit instead of shifting
it away gives a count of *z + run* straight from the window's top word -- a
value leads with 0 and keeps its own zero count, a run leads with 1 and the
cleared bit reads as one zero more -- so one 32-bit `__clz` replaces the 64-bit
one and the count no longer waits on the leading bit being read first. The
length follows in one multiply-add, since `2*(z + run) + 1 - run` is
`2z + 1 + run`. The clamp went with it: the longest prefix the writer emits is
16 zeros, so a bit sixteen places down floors the count inside the mask the
count already needs, and no compare and select sit between the count and the
shift.

**2. The per-symbol bounds check.** `if (step <= 0 || step > count - pos)
return;` compiled to three `ISETP`s and a predicated `EXIT` on every codeword --
11% of all stall samples -- to guard a store whose own position the loop
condition had already put inside the plane. The step only decides the *next*
position, which the loop re-tests, so clamping it to at least one is all the
store needs: a run longer than what is left simply ends the plane, which is what
a stream saying so has done. One `IMNMX` for four instructions and a branch.

**3. Two refills and one byte swap.** `refill()` tested `fill <= 32` twice at
the top level, so both tests ran on every codeword although the second can only
fire if the first did; nesting it makes it a branch in thousands rather than one
in one. Separately, the prefetch was described as never waiting on memory but
`ncu` put 5.8% of stalls on the `PRMT` that byte-swaps the loaded word, because
the swap was issued in the same refill as the load it consumes. The swap now
happens a refill later, where the load has had about 300 cycles to land, and the
word is held raw until then. Together the largest of the five.

**4. `from_sm`.** `t = i + (i & 1); (t >> 1) - (t * (i & 1))` is five dependent
steps. Read as the inverse of what the writer did -- `to_sm1` puts the magnitude
above the sign bit -- it is two: an odd codeword came from a positive value and
an even one from a negative, and either way the magnitude is the codeword
halved. `(v >> 1) * (2 * (v & 1) - 1)`.

**5. Counting ahead.** The leading-zero count is the one step in the loop that
is not plain arithmetic, and `ncu` put 7% of stalls on its first consumer. It is
now taken in `consume()`, the moment the window moves, so its latency is spent
on the symbol just read being turned into a value and stored instead of with the
thread standing on it.

This one needed care and the host-side reader test
(`tools/check_device_reader.sh`) caught the mistake immediately: counting ahead
also counts the zero padding after a stream's last codeword, which reads as an
over-long prefix, so the first version raised `bad` at the end of every plane
and abandoned the planes after it. The finding is now recorded where it is made
and raised by whichever call goes on to *use* the count, so a count nothing
reads is never held against the stream.

## What was tried and put back

Holding the count as the counted bit's place rather than as the number of zeros
above it folds away the `31 - FLO` the count compiles to, and the SASS confirms
the instruction goes. It measured **2% slower** (1080p wave 433 -> 443 us, 2160p
noise 3.61 -> 3.68 ms): the lengths and the value shifts then need a
multiply-add each where they had shared one. Reverted, with the measurement
noted in the code so it is not tried again.

## Where the kernel stands now

Same case, 2160p noise, before and after:

| | before | after |
| --- | ---: | ---: |
| kernel duration | 5.41 ms | 3.61 ms |
| stall samples | 323,914 | 216,931 |
| instructions executed | 211.9 M | 191.2 M |
| warp cycles per issued instruction | 5.33 | 3.55 |
| instructions per codeword | ~50 | ~45 |
| achieved warps per SM | 3.06 | 3.05 |

The instruction count fell by 10% and the time by 33%, so most of what went was
waiting, not work -- which is what a thread with no other warp to hide behind
spends its time on.

Of what is left, **29.6% of stall samples are on branch instructions**: three
survive per codeword -- the loop's own test, the refill test, and the guard that
keeps an AC coefficient from overwriting a block's DC. The third is a one-line
condition protecting a value another block writes, and removing it would need
either a per-stream scratch cell to absorb the unwanted store or the acceptance
that a malformed packet may clobber a DC. Neither is worth 6% of one kernel
today.

## Correctness

Nothing in the bitstream or the decoded output moved.

* `vmx_gpu_tests verify`: all 13 cases "cuda identical / decode identical".
* `vmx_gpu_tests pipeline`: all 8 cases identical, host and device input and
  output, depths 1-4. `plane`: identical at all three sizes.
* `vmx_tests`: ALL PASS. `vmxcli roundtrip 1920x1080`: `psnr 39.1558`,
  unchanged.
* `tools/check_device_reader.sh`: OK -- every codeword length the format can
  produce, both extremes of the DC range, every byte alignment of a stream and
  every plane-boundary phase, run on the host against a reference writer.
* CPU against CUDA decode over **80 combinations** (5 sizes x 4 qualities x 4
  content patterns, `decdiff`): all identical.
* `compute-sanitizer --tool memcheck`: 0 errors on `pipeline`, `plane`,
  `verify`.
* Through FFmpeg, frame hashes before against after for four clips (1080p and
  2160p, smooth and random-byte sources) on all three output paths -- software,
  CUDA RGB and CUDA planar: **identical**, 12 of 12. The CUDA planar hash also
  equals the software hash, as it did before.

A malformed stream may now decode to different garbage than it did: the floored
count and the clamped step both read a broken prefix slightly differently than
the compare-and-select they replaced. Every write stays inside the plane in
either case, which is the property that matters, and `bad` still abandons the
plane. Nothing a valid stream decodes is affected -- that is what the 80
combinations and the exhaustive reader test cover.

## End to end

Library decode, `vmxcli bench`, 200 frames, median of three runs:

| | depth 1 | depth 3 |
| --- | ---: | ---: |
| 1080p wave | 509.9 -> 570.5 fps (+11.9%) | 1060.6 -> 1114.9 (+5.1%) |
| 1080p noise | 308.4 -> 399.4 (+29.5%) | 774.8 -> 1000.9 (+29.2%) |
| 2160p wave | 126.7 -> 131.8 (+4.0%) | 270.0 -> 269.6 (-0.1%) |
| 2160p noise | 95.3 -> 107.4 (+12.7%) | 222.2 -> 240.7 (+8.3%) |

FFmpeg decode, 240 frames, `-async_depth 3`, median of three runs:

| clip | software out | CUDA planar out |
| --- | ---: | ---: |
| 1080p wave | 434.8 -> 481.7 fps (+10.8%) | 372.4 -> 394.8 (+6.0%) |
| 1080p noise | 466.9 -> 518.1 (+11.0%) | 382.7 -> 415.3 (+8.5%) |
| 2160p wave | 202.8 -> 208.1 (+2.6%) | 208.9 -> 221.0 (+5.8%) |
| 2160p noise | 254.2 -> 281.1 (+10.6%) | 240.6 -> 271.5 (+12.8%) |

Encode is untouched and measured level (1080p 1325.7 -> 1409.8 and 1371.8 ->
1376.8 fps, 2160p 445.6 -> 434.8 and 425.5 -> 426.1, all inside the spread).

## What this says about what comes next

The 2160p wave row above gains nothing, and the reason is the useful part of
this measurement. `nsys`, decode kernels only, per frame at depth 3, after the
change:

| | `k_dequant_idct` | `k_entropy_decode` | `k_planar_to_bgra` |
| --- | ---: | ---: | ---: |
| 1080p wave | 519 us (54.4%) | 395 us (41.4%) | 40 us (4.1%) |
| 1080p noise | 503 us (29.1%) | 1198 us (69.2%) | 30 us (1.7%) |
| 2160p wave | 1890 us (65.5%) | 743 us (25.8%) | 251 us (8.7%) |
| 2160p noise | 1901 us (39.3%) | 2649 us (54.8%) | 284 us (5.9%) |

**The inverse transform is now the larger kernel in a decoded frame wherever the
content is not noise**, and it is two thirds of a 2160p one. The figure that
sent this work to the entropy decoder -- 64% of kernel time in a 1080p decode --
came from one case, 4:2:2 with alpha into device memory, and does not hold
across content and size. `k_dequant_idct` has had none of the attention
`k_entropy_decode` has had two passes of, and items 14-17 are all still open
against it: a runtime division by a value the launcher knows, scalar `uint16_t`
loads where strides are already 16-byte aligned, and a float division per
coefficient. That is where the next real decode win is.
