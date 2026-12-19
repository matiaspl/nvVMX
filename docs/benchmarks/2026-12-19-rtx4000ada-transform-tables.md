# The transform kernels: items 14-17

RTX 4000 Ada Generation (48 SMs, 40 MB L2, 20 GB), CUDA 13.1, clang CUDA mode,
`-DVMXCUDA_CUDA_ARCH=89`. Kernel times from
`ncu -k <kernel> -c N --metrics gpu__time_duration.sum`, which reports one
launch at a time; the figures below are the first launch of a frame, the luma
plane, at `--pattern 2 --depth 3`. Throughput from `vmxcli bench`, 200 frames,
median of three runs. All of it against a matched baseline built from the same
tree with only `vmx_kernels.cu` reverted, so nothing else moved between the two.

## What the plan expected, and what was actually wrong

Items 14 to 17 named four things: a runtime integer division, scalar plane
loads, the quantiser's float division, and per-frame table copies. Profiling
`k_dequant_idct` first said none of them was the limit.

The SOL summary claimed the kernel was compute-bound -- Compute (SM) 99.10%,
memory throughput 13.62%, DRAM 3.62% -- while the compute section said the
opposite: issue slots busy 13.91%, executed IPC 0.56, "all compute pipelines
are under-utilized". Occupancy was 97.5%, so it was not a launch-shape problem
either. The per-pipe counters settled it:

| pipe | `k_dequant_idct` | `k_fdct_quant` |
| --- | ---: | ---: |
| adu | **99.24%** | **98.02%** |
| alu | 9.66% | 11.08% |
| lsu | 13.64% | n/a |
| fma | 4.73% | n/a |
| shared wavefronts | 7.30% | 12.22% |

The address unit was at peak and everything that does arithmetic was idle.
Warps were stalled 56.6 cycles per issued instruction on MIO throttle.

The cause is the basis matrix. `smsp__inst_executed_op_ldc.sum` came to 17
constant loads per warp -- one zigzag entry and eight basis values in each of
the two passes. A `__constant__` read whose index differs between lanes is
replayed once per distinct address, so each of those 17 instructions became up
to 32 accesses: roughly 128 replays per warp over a tile. The kernel was
spending its time addressing a 256-byte table.

So the work below is not items 14 to 17 as written. Item 14 is in it, and it
was worth 8%; the rest of the gain is from six changes to how the two kernels
reach their tables and their intermediate.

## The changes

Each was measured on its own, in this order, on top of the one before.

| | inverse 1080p | inverse 2160p | forward 1080p | forward 2160p |
| --- | ---: | ---: | ---: | ---: |
| baseline | 242.0 µs | 952.5 µs | 167.2 µs | 650.3 µs |
| 1. tables copied to shared memory | 80.3 | 301.4 | 83.9 | 317.2 |
| 2. tables sourced from global, not constant | 78.9 | 301.9 | 86.4 | 329.2 |
| 3. intermediate held transposed | 73.9 | 281.4 | 81.4 | 309.6 |
| 4. basis laid out along the read axis | 61.6 | 232.1 | 67.3 | 254.0 |
| 5. intermediate padded; no permute pass | 57.3 | 216.6 | 58.8 | 221.5 |
| 6. two-dimensional grid (item 14) | **53.2** | **199.3** | **54.9** | **205.5** |
| | **4.55x** | **4.78x** | **3.04x** | **3.16x** |

**1. The tables go to shared memory.** 64 threads copy the 64 basis floats and
the 64 zigzag entries once per CUDA block, and the 256 threads read the copy.
This is the whole of the first jump: the address unit drops from 99% to 47% and
both kernels get three times faster at a stroke. The zigzag is widened to `int`
so a lane-indexed read is one word per bank rather than four bytes into one.

**2. The source of the copy moves out of constant memory.** The copy itself
still reads `c_basis[tid]` with a divergent index, which left the address unit
at 47% -- the largest pipe, even though everything had just got three times
faster. Declaring the two tables `__device__` instead of `__constant__` makes
that read a coalesced global load out of L1, which every block after the first
hits, and takes the address unit to 9.6%.

The row for this change shows no gain, and at the time there was none: the
kernel had already become bound by something else. It was kept because it
removes a real serialisation, and by the end of the list it was worth 18.1% on
the inverse transform and 15.1% on the forward one -- rebuilding the finished
kernels with `__constant__` restored gives 235.3 µs and 236.5 µs against 199.3
and 205.5, with the address unit back at 69%. A change that measures as nothing
is not always worth nothing; it can be worth nothing *yet*.

**3, 4, 5. The shared accesses become vector accesses.** With the address unit
out of the way the limit was the LSU pipe at 94%, with shared wavefronts at
47%: not bandwidth or bank conflicts but the sheer count of shared-memory
instructions, about 26 per thread. Three changes cut that roughly in half.

- The intermediate between the two passes was written across and read down.
  A column at a stride of 8 floats is eight separate loads; a row is two vector
  loads. Writing it transposed makes the second pass read a row. The scatter on
  the write costs nothing -- the 32 lanes of a warp still land in 32 distinct
  banks -- and the summation order does not change, so the result is
  bit-identical.
- The same applies to the basis, which each pass reads eight values of at an
  offset its own thread fixes. The forward transform reads across the basis and
  the inverse reads down it, so the shared copy is simply laid out in whichever
  of the two orientations that kernel wants; `load_tables` takes the
  orientation as a template parameter, and after that all four reads in the two
  kernels have the same shape.
- Both of those need a padded stride, and the padding is the fiddly part. The
  run of eight has to stay 16-byte aligned or the compiler will not vectorise
  it, which rules out the 9 floats that would be enough to avoid bank conflicts
  on their own; at 8 the threads four apart share a bank. 12 is the smallest
  multiple of 4 that spreads all eight rows over distinct banks, and it brought
  conflicts down from 2,592,000 to 259,200 per launch.
- The forward kernel had a third shared round trip at the end, to permute its
  results into scan order before writing them. It is not needed: a thread ends
  holding the coefficient at its own raster place, so it can quantise with that
  place's divisor and write where the scan puts it. The scan table read
  backwards -- `scan[zigzag[tid]] = tid`, built in the same copy -- replaces a
  store, a load and a barrier with a permuted global store, which covers the
  same four sectors per tile that the straight one did.

**6. A two-dimensional grid**, which is item 14 as the plan wrote it. `block /
blocksPerRow` and `block % blocksPerRow` are a division by a value known only
at run time, which the compiler expands to about twenty instructions, on every
thread of every tile. With one row of tiles per `blockIdx.y` the row and column
come out of the launch coordinates and the flat index is one multiply. Worth
8.0% on the inverse and 7.3% on the forward.

## Items 15, 16 and 17 were not done

- **15, vectorised plane loads.** DRAM throughput is 16-17% at the end of this
  work and was 3.6% at the start, so these kernels have never been short of
  bandwidth. Vectorising would also not reduce the instruction count that does
  limit them: one thread loads one sample either way.
- **16, the quantiser division.** The XU pipe, where the float divisions go,
  finishes at 7.3% on the inverse and 14.2% on the forward. There is nothing to
  win, and the plan's note that it would cost a further shift against libvmx
  stands.
- **17, per-frame table copies.** Untouched. The quantiser table is still
  copied per frame; it is 128 bytes on a stream that is already moving
  megabytes, and it does not appear in any profile.

## Where the two kernels are now

At 2160p pattern 2, after all six changes:

| | `k_dequant_idct` | `k_fdct_quant` |
| --- | ---: | ---: |
| lsu | 76.78% | 74.55% |
| alu | 41.13% | 30.17% |
| fma | 24.22% | 30.74% |
| adu | 18.28% | 18.09% |
| xu | 7.31% | 14.20% |
| dram | 17.33% | 16.11% |
| instructions | 33.96M | 37.41M |

Still LSU-bound, now at about 14 shared and global accesses per thread, of
which 4 are the basis. That is the floor for one thread per coefficient: the 16
basis floats a thread needs cannot be fetched in fewer than four vector loads.
Going below it means changing the thread-to-tile mapping -- a loop over several
tiles per thread group, so the basis loads and the table copy amortise -- which
is a structural change and was not attempted here.

## Correctness

The transform has to be bit-exact against the CPU reference, so the encoder's
bitstream and the decoder's planes are the check, not a tolerance.

- `vmx_gpu_tests verify`: backend equivalence OK, 13 cases, every one
  "cuda identical / decode identical" -- so the encoder emits the same bytes
  and the decoder the same pixels as the reference.
- `vmx_gpu_tests pipeline`: 8 cases identical, host and device input and
  output.
- `vmx_gpu_tests plane`: all three sizes, bytes identical, decoded planes
  identical, device output identical.
- `vmx_tests`: ALL PASS. `check_device_reader.sh`: reader OK.
- `vmxcli roundtrip --width 1920 --height 1080`: psnr 39.1558, unchanged.
- `decdiff` sweep, 5 sizes x 4 qualities x 4 patterns: 80 of 80 identical.
- `compute-sanitizer --tool memcheck`: 0 errors on `pipeline`, `plane`,
  `verify`.
- FFmpeg frame hashes, 4 clips x 3 paths (software, CUDA `bgr0`, CUDA planar):
  12 of 12 identical before and after, and the CUDA planar hash equals the
  software one.

## End to end

Library, `vmxcli bench`, 200 frames, median of three:

| case | pattern | depth | encode fps | decode fps |
| --- | --- | --- | --- | --- |
| 1920x1080 | 2 | 1 | 688.2 -> 811.7 (+17.9%) | 561.7 -> 736.7 (+31.2%) |
| 1920x1080 | 2 | 3 | 1397.4 -> 1925.5 (+37.8%) | 1132.1 -> 1442.7 (+27.4%) |
| 1920x1080 | 3 | 1 | 649.9 -> 753.9 (+16.0%) | 406.7 -> 471.6 (+16.0%) |
| 1920x1080 | 3 | 3 | 1358.5 -> 1773.4 (+30.5%) | 1010.8 -> 1134.3 (+12.2%) |
| 3840x2160 | 2 | 1 | 194.2 -> 229.7 (+18.3%) | 135.4 -> 163.2 (+20.5%) |
| 3840x2160 | 2 | 3 | 435.2 -> 478.0 (+9.8%) | 273.5 -> 280.8 (+2.7%) |
| 3840x2160 | 3 | 1 | 181.9 -> 213.8 (+17.5%) | 108.6 -> 127.5 (+17.4%) |
| 3840x2160 | 3 | 3 | 428.7 -> 428.6 (-0.0%) | 236.6 -> 274.3 (+15.9%) |

FFmpeg decode, 240 frames, `-async_depth 3`, median of three:

| clip | fps |
| --- | --- |
| 1920x1080 wave | 1756.1 -> 3130.4 (+78.3%) |
| 1920x1080 noise | 590.2 -> 654.5 (+10.9%) |
| 3840x2160 wave | 483.2 -> 900.0 (+86.2%) |
| 3840x2160 noise | 213.0 -> 283.5 (+33.1%) |

The spread is the point: a clip whose frames are mostly zero coefficients spent
most of its decode in the inverse transform and nearly doubles, while a noise
clip spends it in the entropy decoder and gains a tenth. The depth-3 rows at
2160p gain least because at that size three frames in flight already keeps the
GPU busy, so a faster kernel buys queue depth rather than wall time.

## What comes next

Decode kernels per frame, `nsys`, 120 frames at depth 3:

| | `k_entropy_decode` | `k_dequant_idct` | `k_planar_to_bgra` |
| --- | ---: | ---: | ---: |
| 1080p pattern 2 | 336 µs (69.4%) | 119 µs (24.5%) | 30 µs (6.1%) |
| 1080p pattern 3 | 1277 µs (87.6%) | 150 µs (10.3%) | 32 µs (2.2%) |
| 2160p pattern 2 | 743 µs (51.2%) | 458 µs (31.5%) | 251 µs (17.3%) |
| 2160p pattern 3 | 2495 µs (76.9%) | 476 µs (14.7%) | 274 µs (8.4%) |

The inverse transform was 54-65% of decode on the low-entropy patterns before
this work and is 10-32% now. The entropy decoder is the decode path again at
every size, as it was before item 28, and this time there is no table trick
waiting: it is a 45-instruction dependent chain per codeword on a grid too
small to fill the machine, and the way forward is more streams, not fewer
instructions per stream.

On the whole-frame picture, with both sides counted:

| kernel | 1080p pattern 2 | 2160p pattern 2 |
| --- | ---: | ---: |
| `k_entropy_encode` | 633 µs | 1540 µs |
| `k_packet_layout` | 153 µs | 762 µs |
| `k_entropy_decode` | 344 µs | 740 µs |
| `k_fdct_quant` | 142 µs | 542 µs |
| `k_dequant_idct` | 121 µs | 457 µs |
| `k_planar_to_bgra` | 30 µs | 251 µs |
| `k_bgra_to_planar` | 45 µs | 203 µs |
| `k_pack_payload` | 7 µs | 25 µs |

`k_packet_layout` is the surprise: at 2160p it is now the second largest kernel
in the whole codec, ahead of both entropy decode and either transform, and no
item in the plan covers it. The colour conversions are next after that, at
17.3% of decode at 2160p.
