# Optimisation plan

Written 2026-12-16 from a read of the code in this repository against the
optimisation work done on [nvProRes](../../nvProRes), a CUDA ProRes codec of
the same shape: `nvProRes/docs/optimisation-plan.md` and the benchmark notes
in `nvProRes/docs/benchmarks/`, measured on an RTX 4000 Ada. Items below cite
the corresponding nvProRes item as **nvProRes N** so the lineage and the
measured numbers can be looked up.

Nothing here has been measured on a GPU yet. The numbers quoted for nvProRes
are theirs, on their hardware and their codec; they say where to look, not
what to expect.

## Ground rules

* The VMX1 bitstream stays compatible with libvmx, and the CPU and CUDA
  backends stay byte-identical to each other. Any change that alters
  coefficients has to change both backends together and keep
  `vmx_gpu_tests verify` and `tools/vmx_parity` passing.
* Unlike nvProRes, this library is **not** byte-identical to the reference
  encoder: the README's benchmark reports up to 4 levels of difference against
  libvmx on wave content and 21 on 4K noise. nvProRes's ground rule, which
  ruled out floating-point and tensor-core transforms, therefore does not bind
  us the same way. That freedom is real but narrow, and the profile is likely
  to say the transform is not where the time goes; spend it last, if at all.
* The CPU backend is a go/no-go reference for the CUDA path, not a product.
  Shared-code changes only need to keep it correct.

## Baseline

From the README, `vmx_gpu_tests bench`, 120 timed frames of one synthetic
frame, four vCPUs:

| UYVY input | libvmx 4 workers (enc / dec fps) | CUDA (enc / dec fps) |
| --- | ---: | ---: |
| 1920x1080 wave | 356.6 / 279.0 | 423.7 / 458.3 |
| 3840x2160 wave | 118.1 / 78.5 | 138.6 / 164.1 |
| 3840x2160 noise | 40.7 / 29.4 | 53.2 / 39.2 |

For scale, nvProRes after its optimisation work reached 704-723 fps library
encode and 1420-1510 fps library decode at 1080p, from a starting point of the
same kind as this one. The 4K noise row here, where decode (39.2) is slower
than encode (53.2), points at the entropy decoder (item 12).

Those are wall-clock figures from a synthetic fixture, with no idea of how much
of each case is the GPU's. `tools/gpu_bench.sh` (item 1) answers that, on an
RTX 4000 Ada -- the same GPU class nvProRes was tuned on, which makes their
figures roughly comparable. Its
[baseline](benchmarks/2026-12-16-rtx4000ada-baseline.md) is the measurement
this plan is now ordered by: nvVMX is GPU-bound in every case, and the two
entropy kernels are between half and four fifths of every frame. Item 3's
change is measured [here](benchmarks/2026-12-16-rtx4000ada-plane-copies.md).

Legend: **[x]** done, **[~]** partly done or done differently, **[-]** dropped
or not applicable, **[ ]** open.

## What does not carry over from nvProRes

Listed so the effort is not spent twice.

* **[-] Quantiser search.** `k_overquant` was 95-98% of nvProRes's GPU encode
  time, and their items 9, 10 and the 4K items 8-9 all attack it. VMX1 rate
  control is feed-forward: `Codec::adjust_bitrate`
  ([src/vmx_codec.cpp:123](../src/vmx_codec.cpp)) nudges quality after each
  frame from the previous frame's size. There is no estimation pass, no
  trellis and no re-encode to parallelise. The largest part of their plan has
  no counterpart here.
* **[-] Hand-rolled staging of pageable host images** (nvProRes 20, 32). They
  built a staging thread pool, measured it, and deleted it: the CUDA driver's
  own staging of pageable memory was faster. `uploadAndConvert` already passes
  the caller's pointer to `cudaMemcpyAsync` as it is, so this library is
  accidentally in the right place. Do not add a staging pool.
* **[-] Packing slices into full warps, or decoding slices longest first**
  (nvProRes 33, review experiment 4). Measured and rejected: with every warp
  resident the longest slice sets the time wherever it sits, and packing long
  slices into full warps made clean 1080p 51% slower. The one-thread launch of
  item 12 is not to be "fixed" this way.
* **[-] Fused decoder stages** (nvProRes 11): entropy decode into shared memory
  with the IDCT across the block. Dropped there from the profile, and the
  shape here is the same -- the IDCT is a small fraction of the entropy
  decoder.
* **[-] `cudaHostRegister` on FFmpeg's frame buffers** (nvProRes 19, 32).
  Upstream pools own those buffers and free them without telling the codec, so
  they cannot be unregistered in time and CUDA copies stale pages from a reused
  address. Unsafe, and it costs more per frame than the copy it saves.
* **[-] Linux huge pages.** `GLIBC_TUNABLES=glibc.malloc.hugetlb=1` lifted
  their 2160p rawvideo floor but cut 1080p hwupload from ~660 to ~245 fps; no
  glibc setting suited both sizes. At most an opt-in environment variable in
  the bench script, never a default.

## Step 0: measure

1. [x] **GPU time per frame next to wall fps** (nvProRes 24).
   `tools/gpu_bench.sh`: for each case, encode and decode separately, the
   throughput, the per-frame wall time with a run's fixed cost removed, the
   kernel and copy time per frame from an `nsys` trace, the kernels' share of
   that time, the busiest kernels of the trace, and what FFmpeg needs just to
   read and pass the source frames. It measures an existing build and needs a
   patched FFmpeg only for the FFmpeg cases; the library cases run through
   `vmxcli bench`.
   [Baseline](benchmarks/2026-12-16-rtx4000ada-baseline.md): **every case is
   GPU-bound** (kernels 64-89% of the frame) and `k_entropy_encode` alone is
   56-81% of an encoded frame, `k_entropy_decode` 48-69% of a decoded one. The
   opposite of nvProRes, whose encoder was host-bound everywhere, and it
   reorders what is worth doing here -- see the suggested order below.
2. [~] **Report the spread** across repeated runs, and separate startup from
   steady state (nvProRes 25). Done in `tools/gpu_bench.sh`: every measurement
   is the median of `GPU_BENCH_REPS` runs with the range printed, and the
   FFmpeg rows subtract a one-frame run so a case's fixed cost (about 0.3-0.4 s
   of CUDA context creation) is reported separately instead of being charged to
   the codec. Spread on the baseline was under 3% except 2160p 10-bit encode at
   10.6%. Still open: the same treatment for the library rows, which take their
   figures from `vmxcli bench`'s own per-stage timing.

## Host side and the FFmpeg wrapper

This section was written expecting the host path to dominate, as it did for
nvProRes. Item 1 found it did not: after item 3 the host was only 11-36% of a
frame, FFmpeg's own share included. Items 8 and 12 have since changed that back
on both sides -- encode kernels are now 21-63% of the frame and decode kernels
66-77% -- so these items matter again, and FFmpeg's own source floor already
caps three of the six encode cases.

3. [x] **Drop the CPU plane conversion in the FFmpeg wrapper**
   (nvProRes 4K item 5, which gained 286-317 -> 324-343 fps at 2160p).
   `vmx1_fill_planar` and `vmx1_copy_planar` did a scalar per-pixel
   8 <-> 16-bit conversion on FFmpeg's codec thread for `yuv422p`, `yuva422p`
   and `yuv422p10` -- the default path in both directions. That was roughly 4M
   scalar stores per 1080p frame each way, into unpinned memory, and on decode
   the 16-bit planes were pulled back from the device in full before being
   narrowed to 8 bits.

   Done with two entry points that take the caller's planes at their own
   sample width, `vmx_cuda_encode_from_planes` and `vmx_cuda_decode_to_planes`
   (strides in bytes, alpha optional, `clampTo` for the 10-bit output range).
   16-bit input needs no kernel at all -- the internal planes are already
   16 bit, so it is one `cudaMemcpy2DAsync` per plane straight into them -- and
   8-bit input is staged as bytes and widened by `k_planar_copy_u8`. Output
   narrows through `k_plane_to_u8` / `k_plane_to_u16`, and 16-bit output with
   nothing to clamp is copied straight out of the padded plane. The CPU backend
   keeps the host loops, which is where they belong.
   [`vmx1_encode`](../ffmpeg/vmx1enc.c) and
   [`vmx1_store_planar`](../ffmpeg/vmx1dec.c) now call them. P216 input is the
   exception: its chroma arrives interleaved, so it keeps a host pass
   (`vmx1_fill_p216`); `convert_p216_to_planar` could take it on the GPU, but
   it does not apply the `>> 6` the wrapper does, and changing that would
   change output rather than speed.

   Checked against the loops it replaces, byte for byte on the packet and on
   the decoded samples, for 8-bit with three and four planes and for 10-bit
   (`test_native_planes` in `tests/vmx_tests.cpp`), on the CPU backend and on
   an RTX 4000 Ada; `vmx_gpu_tests verify` passes there too.
   [Measured](benchmarks/2026-12-16-rtx4000ada-plane-copies.md) on that GPU.
   At the library level: encode +24 to +31% at 1080p and +39 to +53% at 2160p,
   decode +65 to +107% at 1080p and +98 to +148% at 2160p. Through FFmpeg,
   two builds of one tree differing only in the wrapper objects: encode +9 to
   +19% at 1080p and +17 to +41% at 2160p, decode +15 to +27% and +21 to +39%,
   with every frame's md5 identical between them. Alpha gains most in both,
   since a fourth full-size plane was a fourth host pass. 2160p 10-bit is the
   case with least to gain: FFmpeg's own rawvideo floor is 89.4 fps against the
   new encode's 71.4, so item 30 applies there. Item 1 has since measured the
   kernels it added: 0.026-0.274 ms a frame, at most 2% of one.
4. [~] **One synchronisation per frame on the host-output encode path**
   (nvProRes 16). `vmx_cuda_encode_*` followed by `vmx_cuda_save` -- the path
   the FFmpeg encoder uses -- goes through
   [`runEntropyEncode`](../src/cuda/vmx_backend_cuda.cpp): lengths to the host,
   synchronise, prefix sum on the host, offsets back to the device, pack, the
   whole payload to the host, synchronise, then `slice.dc.assign()` and
   `slice.ac.assign()` per slice (136 heap allocations and copies at 1080p),
   and finally `Codec::save` ([src/vmx_codec.cpp:409](../src/vmx_codec.cpp))
   copies them once more into the packet. Three host passes over the payload
   and three synchronisations per frame. The fast path already exists:
   `encode_packet`, at line 253 of
   [the same file](../src/cuda/vmx_backend_cuda.cpp),
   builds the finished packet on the device with `k_packet_layout` and
   `k_pack_payload`. It needs a page-locked host destination and one
   device-to-host copy.

   Measured 2026-12-19 ([host copies](benchmarks/2026-12-19-rtx4000ada-host-copies.md)) and **bounded, not done**. Only the synchronous API
   reaches this path: the FFmpeg encoder calls `vmx_cuda_encode_submit_*` and
   `vmx_cuda_encode_retrieve` whenever `async_depth > 1`, and those already go
   through `encode_packet`. `vmx_cuda_save`, where the remaining host passes
   land, is 0.15 ms at 1080p and 0.80 ms at 2160p; a 2160p depth-1 encode frame
   is 4.08 ms against 2.14 ms of kernels and 2.00 ms of source upload, so there
   is little left for them to be hiding in. Worth doing only if the synchronous
   API matters to a caller.
5. [~] **Stop reallocating `dStaging_` inside the frame loop.** When a frame's
   payload exceeds the staging capacity, `runEntropyEncode` calls `cudaFree`
   and `cudaMalloc` mid-stream, which synchronises the whole device. Size it
   from the worst case, or grow it out of band.

   Measured 2026-12-19 ([host copies](benchmarks/2026-12-19-rtx4000ada-host-copies.md)): **it does not fire in steady state.** `cudaMalloc`
   is called 34 times over a 20-frame run and 34 times over an 80-frame run --
   identical, so all of them are startup; the staging grows to the stream's
   worst case and stays. Still a real jitter hazard, since a sudden jump in
   packet size calls `cudaFree` mid-stream at about 244 µs a call and that
   synchronises the whole device, but not a throughput item and invisible to
   any steady benchmark. A one-line fix whenever something else touches that
   allocation.
6. [~] **Page-locked allocation and zero-copy packets** (nvProRes 15, 31).
   A `vmx_cuda_host_alloc` for callers, and an entry point that hands back the
   page-locked buffer the GPU wrote (with padding and a pool, released from any
   thread) instead of copying. The FFmpeg encoder currently calls
   `ff_get_encode_buffer` with `width * height * 4` -- 8 MB per 1080p frame --
   then `av_shrink_packet`s it, and `vmx_cuda_save` memcpys into it. nvProRes
   measured 50-53 -> 65-68 fps on noisy 2160p 4444 from this. Note their
   caveat: a large-packet stream pays a one-off ~24 ms per slot for its
   page-locked buffer, which short runs will show.

   **The allocator half is done** ([host copies](benchmarks/2026-12-19-rtx4000ada-host-copies.md)). `vmx_cuda_host_alloc` and
   `vmx_cuda_host_free` give a caller page-locked frame memory without it
   linking the CUDA runtime, behind the same backend seam as
   `vmx_cuda_device_count`, with a stub returning `NULL` in a CPU-only build so
   a caller falls back to its own allocation. A pageable caller buffer is what
   forces the driver to stage every transfer and makes the library's
   `cudaMemcpyAsync` block, and nothing inside the library can fix it. Worth
   **+16.7% encode and +6.7% decode at 1080p, +11.7% and +6.5% at 2160p**,
   with the packet and the decoded pixels identical either way. Encode gains
   more because the source frame is both the larger copy and the slower one
   (16.6 GB/s up against 26.4 down).

   It helps callers that own their frame buffers, which is the library's own
   consumers. It does not help the FFmpeg wrapper, whose input is FFmpeg's
   frame and whose packet comes from `ff_get_encode_buffer`; the wrapper's
   route to the same win is the device-memory path it already has. The
   zero-copy half -- handing back the buffer the GPU wrote instead of copying
   out of it -- is untouched.
7. [~] **Decoder input without the host shuffling** (nvProRes 20).
   `Codec::load` ([src/vmx_codec.cpp:433](../src/vmx_codec.cpp)) copies each
   slice's DC and AC into per-slice `std::vector`s, and then
   [`runEntropyDecode`](../src/cuda/vmx_backend_cuda.cpp) copies those into
   fresh `dcBuf` and `acBuf` vectors and uploads them: two full host copies of
   the packet and about 140 allocations before any GPU work, every frame.
   Upload the packet once and pass per-slice offsets.

   **Already done for the path that matters** ([host copies](benchmarks/2026-12-19-rtx4000ada-host-copies.md)). `Codec::load` takes a
   `copyPayload` flag, and `submit_decode` -- behind every
   `vmx_cuda_decode_submit_*` -- passes `false`, records per-slice spans into
   the caller's own buffer and hands the packet to `runEntropyDecodeSpans` as
   it stands. The FFmpeg decoder uses that whenever `async_depth > 1`. What is
   left is `vmx_cuda_load`, which still passes `true` and then has
   `runEntropyDecode` gather the per-slice vectors back into one buffer: two
   host copies, on the synchronous path only, bounded by that call's 0.39 ms at
   1080p and 2.11 ms at 2160p.

## Entropy coding

8. [x] **Warp-cooperative entropy encode** (nvProRes 8, their largest kernel
   win: `k_encode` 1.37-1.80 ms -> 0.08-0.47 ms per frame).
   [`k_entropy_encode`](../src/cuda/vmx_entropy_kernels.cu) ran one thread per
   slice/plane stream: 68 slices x 4 planes = 272 threads at 1080p and 540 at
   2160p. It now runs one warp per stream.

   VMX1 was a friendlier target than ProRes. Their coder had to carry codebook
   context through the warp with a ballot and two shuffles per step; VMX1 has
   no context at all, so a lane's codeword lengths follow from its own value.
   32 lanes take 32 consecutive coefficients, `__ballot_sync` the nonzeros, get
   each run from a `__clz` of the lanes below, and concatenate with a warp
   prefix sum into a shared staging buffer of 32-bit words. No new coefficient
   layout was needed: `k_fdct_quant` already writes `out[block * 64 + i]` in
   scan order, which is coding order, so a step's lanes read 32 contiguous
   `int16`. nvProRes needed a `ScanMajor` transpose (their item 7) for the
   same thing.

   [Measured](benchmarks/2026-12-16-rtx4000ada-warp-entropy-encode.md): the
   kernel is **5.0 to 8.0x** faster, 2.6-6.4 ms -> 0.37-1.15 ms per frame.
   Library encode +50 to +198%; through FFmpeg +66 to +105% at 1080p, and +8
   to +66% at 2160p where the wrapper's source floor now binds. Bitstream
   identical to the CPU coder in all 13 `verify` cases and in 168 further
   encodes across four content patterns, six qualities and seven sizes.
9. [x] **Parallel DC stream.** Done with item 8 and necessary to it: leaving
   one thread to walk all 480 blocks of a 1080p luma slice would have made the
   DC stream the new bottleneck. A VMX1 DC delta is `dc[b] - dc[b-1]` with no
   feedback, so lane *b* needs its own DC and one `__shfl_up_sync`.
10. [x] **Redundant DC load.** Gone with item 8. The AC pass no longer reads
    the DC at all: it masks coefficient 0, which the reference coder counts as
    a zero, so the ninth 16-byte load per block went with the old loop.
11. [~] **Parallel packet layout** (nvProRes 3).
    [`k_packet_layout`](../src/cuda/vmx_entropy_kernels.cu) runs `<<<1, 1>>>`
    and walks 1080 iterations single-threaded at 2160p, writing header bytes
    one at a time. A block-wide scan would fix it. nvProRes left their
    equivalent partly done as "small next to items 8 and 18", and the same
    verdict applies: do it only if item 1 shows it on the critical path.

## Decoder

12. [x] **Shorten the per-codeword chain and fix the bit reader**
    (nvProRes 12 and 33: entropy decode of a clean 1080p frame 0.98 -> 0.62 ms
    from the reader, then 714 -> 410 us on noisy 1080p from the chain).
    [`launch_entropy_decode`](../src/cuda/vmx_entropy_kernels.cu) still
    launches `dim3(slices, 2)` blocks of **one thread**, because VLC decoding
    cannot be split across lanes and a slice's planes carry no offsets of their
    own; the lever was latency per codeword, not occupancy. All three parts
    are done: [`BitReader`](../src/cuda/vmx_device.cuh) now reads aligned
    32-bit `__ldg` words, byte-swapped with `__byte_perm` and stitched across
    the stream's own alignment with `__funnelshift_l`, each loaded one refill
    before it is wanted; it keeps at least 33 bits resident (no codeword is
    longer) instead of refilling when dry; and every codeword now decodes
    through one branch-free form -- a shift, a `__clzll`, a shift and an add --
    since a run and a value differ only in a leading bit, and a DC delta of 0
    falls out of the same arithmetic.
    [Measured](benchmarks/2026-12-16-rtx4000ada-decode-reader.md): the kernel
    is **1.53 to 1.56x** faster, 1.86-4.37 ms -> 1.19-2.85 ms per frame.
    Library decode +16 to +37%; through FFmpeg +13 to +23%. Identical to the
    CPU decoder in all 13 `verify` cases and in 168 further decodes, image and
    1/8 preview alike, with `memcheck` clean.

    What `ncu` says is left: the kernel is now dependent-ALU latency and
    nothing else -- 100% branch efficiency, no divergence, no spilling, memory
    1.2% busy, 1.61 achieved warps per SM, about 71 cycles a codeword. There is
    no occupancy to add, since 136 streams (270 at 2160p) already have nearly
    one scheduler each out of 192. A wider window so the refill is not touched
    every codeword, or two codewords an iteration, might be worth another
    10-20%; that is a new item if the decoder ever needs it again, not a
    continuation of this one.

    It did: **item 28**. The guess above was half right. The refill was not
    touched every codeword -- it fires about once in seven -- but its *test*
    ran twice on every one, and a second codeword an iteration was not needed to
    find latency to hide, since there was a codeword's worth of value and store
    work already sitting in the wrong place. Item 28 is worth another
    1.50-1.68x, not 10-20%.
13. [-] **Coefficients in L2-sized chunks** (nvProRes 34: FFmpeg decode of
    noisy 2160p HQ 165 -> 248 fps; their 0.83 ms entropy kernel had become
    6.4 ms). Dropped 2026-12-17 on the re-measurement this plan already called
    for, written up with item 28
    ([note](benchmarks/2026-12-17-rtx4000ada-codeword-cost.md)). The premise was
    that at 2160p, where the coefficient arrays are about 50 MB with alpha
    against this card's 40 MB of L2, the entropy decoder's scattered 2-byte
    stores miss the cache. `ncu` on the worst case the codec has -- 2160p noise,
    four planes -- says otherwise: DRAM throughput 2.4% of peak, memory
    throughput 5.00 GB/s, **L2 hit rate 75.8%**, and of the 5.33 cycles between
    two issued instructions only 0.45 is global memory against 3.11 waiting on
    a fixed-latency execution dependency. There is no cache problem to fix at
    the size the item was written for. Their codec's layout and quantiser work
    are not this one's; the lineage was worth checking and the check is what
    retires it.

## Transform and small items

14. [x] **Index arithmetic in the transform kernels** (nvProRes 1).
    [`k_fdct_quant`](../src/cuda/vmx_kernels.cu) and `k_dequant_idct` compute
    `block / blocksPerRow` and `block % blocksPerRow` per thread, a runtime
    division by a value the launcher knows. A 2-D grid removes it.

    Done, and worth 8.0% on the inverse transform and 7.3% on the forward one,
    measured last of the six changes in
    [transform tables](benchmarks/2026-12-19-rtx4000ada-transform-tables.md).
    One row of tiles per `blockIdx.y`; the flat index the coefficient array
    wants is then one multiply, and the guard on a partial last column of tiles
    replaces the old one against the total.
15. [-] **Vectorised plane loads** (nvProRes 5). The transform kernels read and
    write `plane[pixel]` one `uint16_t` at a time; a warp of 32 lanes touches
    four rows of four separate sectors. Plane strides are aligned to 8 samples
    (16 bytes), which is enough for `int4` but unused. nvProRes padded rows to
    128 bytes and loaded vectors.

    **Dropped on measurement.** These kernels have never been short of
    bandwidth: DRAM throughput was 3.6% when item 14's work started and is
    16-17% now that they are four times faster. Vectorising would also not
    touch the instruction count that does limit them, since one thread loads
    one sample either way.
16. [-] **The quantiser division** (nvProRes 2, where an exact 32-bit
    reciprocal replaced it). Both backends compute
    `round(16.0f * F[k] / (float)dq[k])` -- one float division per coefficient,
    8.3M per 2160p luma frame. It cannot be turned into a reciprocal multiply
    bit-exactly in float, but both backends are this library's own code, so
    both could change together to multiply by a precomputed `16.0f / dq[k]`,
    at the cost of a small shift against libvmx on top of the existing one.
    This is the one place the looser ground rule buys something. Measure before
    touching it: the transform is probably not the bottleneck.

    **Dropped on measurement**, as the item's own last line said to. The XU
    pipe the divisions issue on sits at 7.3% in the inverse transform and 14.2%
    in the forward one; neither kernel is anywhere near limited by it, so the
    shift against libvmx would buy nothing.
17. [-] **Tables that do not change per frame.** `dQuant_`, `dColor_` and
    `dTable_` are copied to the device on every encode and every decode; they
    change only with quality and colour space. nvProRes moved its codebook
    lookups into packed constants after finding a `switch` had compiled to a
    table in global memory (nvProRes 6).

    **Dropped**, at least for the quantiser table: 128 bytes on a stream
    already moving megabytes a frame, and it appears in no profile. The
    separate question of where the transform kernels *read* their tables from
    turned out to matter a great deal, but in the other direction -- see item 29.

## Pipeline

18. [x] **Several frames in flight** (nvProRes 18: library encode with three
    frames in flight was 1.9-2.6x one at a time, and library decode to pageable
    memory went from ~590 to ~1420-1510 fps at 1080p). Done 2026-12-16
    ([measured](benchmarks/2026-12-16-rtx4000ada-frames-in-flight.md)):
    `vmx_cuda_set_queue_depth()` plus `*_submit_*` / `*_retrieve` /
    `*_in_flight` on both sides, one slot per frame in flight, and the FFmpeg
    wrapper on `receive_packet` / `receive_frame` with `-async_depth`. The
    library gained 2.3-3.2x on encode and 1.5-2.5x on decode; through FFmpeg
    decode gained 19-56%, while encode is host-bound there and gained only at
    1080p 8-bit, so the FFmpeg encoder defaults to one frame at a time and the
    decoder to three. Three host-side assumptions had to be undone to get
    there, all of them measured, not reasoned: pinned staging for the input
    (10-66% slower than handing the driver the pageable pointer), a pinned
    packet buffer sized per frame (77 re-page-locks over 300 frames), and
    holding the queued input frames (89,000 extra minor page faults over 200
    frames, because FFmpeg's allocator stopped reusing its buffers).
19. [ ] **CUDA graphs** for the fixed part of each frame (nvProRes 17), which
    only pays off together with item 18. **Not worth doing on item 18's
    evidence**: with three frames in flight `cudaLaunchKernel` accounts for
    0.11 ms of a 12.8 ms frame at 2160p and 0.045 ms at 1080p, under the
    run-to-run spread. Revisit only if the launch count grows.
20. [x] **Two cautions from their experience with items 18 and 19.** Both
    observed in item 18: slot streams are created with `cudaStreamNonBlocking`,
    and `alloc_slot` drains its prefill on the slot's own stream so a slot made
    later cannot race running ones. `CudaBackendImpl::init`'s `cudaMemset` on
    the legacy stream still runs before any work is queued.
21. [x] **Decode into FFmpeg CUDA frames for planar formats** (nvProRes 19, 4K
    step 2, which gave 1.9-2.2x over host frames at 2160p). The decoder already
    writes 8-bit BGR0/BGRA into an FFmpeg hardware frame; the planar YUV
    outputs still go through the host.

    Done:
    [planar device decode](benchmarks/2026-12-17-rtx4000ada-device-planar-decode.md).
    `vmx_cuda_decode_planes_to_device()` and
    `vmx_cuda_decode_submit_planes_to_device()` point the narrowing kernels at
    the caller's own planes -- no new kernel, and a device-to-device copy where
    16-bit planes need no clamp -- and the FFmpeg decoder takes `-cuda_format
    auto|rgb|planar`, which also gives a **ten-bit stream its first CUDA path**
    (there was none: the only device output was 8-bit RGB). Byte identical to
    the host output in all six `pipeline` cases, at both sample widths in
    `plane`, and through FFmpeg for all three planar formats. Per frame it is
    worth **+36% to +229%** (2160p yuv422p10: 142 -> 466 fps); with three
    frames in flight, +9% to +110%, except 1080p 4:2:2 with alpha, which loses
    11% because the copies it removes ran on the copy engine while the cold
    destination it writes costs the entropy decoder DRAM bandwidth (`nsys`:
    -77.6 ms of copies, +56.9 ms of kernels).

## Correctness found while benchmarking

Not performance, but found here and worth recording.

22. [ ] **`vmx_cuda_decode_uyva` drops the alpha plane on the CUDA backend.**
    `finish_decode` sets `outBytes = stride * height` for UYVA, the UYVY image
    alone, so the alpha plane `k_planar_to_uyvy` writes after it never reaches
    the caller; the CPU backend returns it. Checked with a sentinel-filled
    output buffer: on CUDA nothing is written past the image, on the CPU the
    alpha appears at rows [height, 2*height). `vmx_gpu_tests verify` does not
    catch it, which suggests it compares only the image bytes. Separately, the
    encoder reads the UYVA alpha plane at **half** stride
    (`convert_uyvy_to_planar`) while both decoders write it at **full** stride,
    so the packed UYVA path does not round-trip its alpha on either backend.
    Decide the intended layout first, then fix both ends and widen the
    verification.
23. [ ] **`vmxcli bench --fmt uyva` fails**: `encodeOne` in `tools/vmxcli.cpp`
    has no UYVA case and returns `ERR_NOT_IMPLEMENTED`. Minor, but it is why
    `tools/gpu_bench.sh`'s 4-plane library rows use BGRA instead.

## Found while measuring items 18, 24 and 25

24. [x] **The FFmpeg encoder's packet buffer is the whole frame.** Measured
    2026-12-17 and
    [closed without doing it](benchmarks/2026-12-17-rtx4000ada-ffmpeg-encode-host-cost.md):
    `ff_get_encode_buffer` costs 6-16 microseconds a frame, because
    libavcodec's default serves it from a pool and reuses the block. A tighter
    bound would save nothing measurable. It does hold 33 MB of pooled memory
    per 2160p encoder, which is a footprint question, not a speed one.
25. [x] **The FFmpeg encode path is host-bound.** Answered 2026-12-17, same
    measurement. With three frames in flight the codec's entire host cost is
    1.93 ms a frame at 2160p yuva422p, of which 1.72 ms is the upload itself
    (`cudaMemcpy2DAsync`, 1.63 ms a frame in the API trace): 24.9 MB of planes
    at about 14.5 GB/s, which is host memory speed. There is no wrapper or
    library overhead left to remove. Whether queueing helps the encode depends
    on bytes a frame -- +34 to +41% at 1080p, +12% at 2160p 8-bit, -7% with
    alpha and -10% at 10 bits, in that order of bytes -- which is why the
    FFmpeg encoder defaults to one frame at a time. Syscall counts, OS-runtime
    time and per-frame CUDA allocations were each ruled out by measurement.
26. [x] **Encode from device memory** -- the mirror of item 21, and what items
    24 and 25 leave as the only real lever on the encode path. The frame is
    already moved in a single pass at host memory speed, so the only way to
    spend less is not to move it: an entry point taking planes or a packed
    image **already in CUDA memory**, and an FFmpeg encoder that accepts
    `AV_PIX_FMT_CUDA` input, so a frame a GPU decoder or filter produced never
    makes the round trip. `vmx_cuda_encode_to_device()` is only half of this
    today: it takes a host frame and returns a device packet. Worth most where
    the queue currently loses, 2160p with alpha or 10 bits, since those are
    exactly the frames most expensive to move.

    Done:
    [device input](benchmarks/2026-12-17-rtx4000ada-device-input-encode.md).
    `vmx_cuda_encode_submit_device()` and `_device_planes()` read the caller's
    frame where it lies, waiting on an event recorded on the caller's own
    stream; the FFmpeg encoder advertises `AV_PIX_FMT_CUDA` and keeps each
    queued frame referenced until its packet is out, since the device reads it
    in place. Byte identical to the host path in all eight `pipeline` cases and
    in all seven formats through FFmpeg. At the codec it is worth **+10-20% for
    8-bit and +57-73% for 10 bits** (2160p yuv422p10: 231 -> 401 fps), because
    a 16-bit frame is the one input that is not converted at all, so the upload
    was almost its whole cost. Through FFmpeg's NVDEC chain it changes nothing
    (2160p 72.3 -> 72.5 fps, CPU time level): the H.264 decode is the larger
    share and FFmpeg overlaps the download and `swscale` pass with it, so the
    round trip was never on that chain's critical path. The saving is for a
    caller whose producer is not itself the bottleneck.

27. [ ] **Ten-bit 4:2:0 from CUDA memory** -- found while doing item 26, which
    accepts nv12 and yuv420p from the device but refuses `p010`, `p016` and
    `p216`. Two separate reasons, both real: OMT's P216 carries its ten bits in
    the low end of each word and FFmpeg's in the high end, so the host path
    shifts every sample on the way in and the device has no such pass; and
    `p010`/`p016` would additionally need 16-bit 4:2:0 chroma upsampling, a
    kernel that does not exist. Ten-bit 4:2:2 already goes through
    yuv422p10le, which needs neither, so this is only for a ten-bit NVDEC or
    CUDA-filter source handed over directly. Cheap half first: a shift
    parameter on `k_p216_to_planar` buys `p216` on the device.

## Found while re-measuring item 13

28. [x] **The per-codeword cost, again** -- the follow-up item 12's own note
    named, taken up because item 13 turned out to have nothing in it and the
    measurement that retired item 13 said where the time does go. The launch
    cannot be made wider (136 streams at 1080p, 270 at 2160p, against 192
    schedulers, and a slice's planes carry no offsets of their own), the DC
    blocks retire early, so the kernel's duration is the time one thread takes
    over one slice's AC stream and the only levers are its instruction count
    and how much of each instruction is spent waiting.

    [Measured](benchmarks/2026-12-17-rtx4000ada-codeword-cost.md): the kernel is
    **1.50 to 1.68x** faster, 0.72-5.41 ms -> 0.43-3.61 ms per frame. Five
    changes, each measured on its own: the chain from the window to the next
    codeword's position cut from 10 dependent instructions to 6, by clearing
    the leading bit rather than shifting it away so one 32-bit `__clz` serves
    both symbol forms and the floor replaces a compare and a select; the
    per-symbol bounds check replaced by a clamp on the step, since the loop
    condition already places every store inside the plane; the second refill
    test nested inside the first and the loaded word's byte swap deferred a
    refill, off the load it was standing on; the sign-magnitude inverse read as
    the inverse of what the writer did, five dependent steps to two; and the
    leading-zero count taken the moment the window moves, so its latency is
    spent on the symbol just read being stored. Instructions per codeword fell
    about 10% and warp cycles per issued instruction from 5.33 to 3.55, so most
    of what went was waiting. Library decode +0 to +30% and FFmpeg decode +2.6
    to +12.8%, by how much of the frame the kernel was. Identical in all 13
    `verify` cases, all 8 `pipeline` cases, 80 CPU-against-CUDA decode
    combinations and 12 of 12 FFmpeg frame hashes across three output paths,
    with `memcheck` clean.

    A sixth change was measured and put back: holding the count as the counted
    bit's place folds away the `31 - FLO`, and is 2% slower because the lengths
    and value shifts then need a multiply-add each where they shared one.

    What `ncu` says is left: 29.6% of stall samples are on the three branches a
    codeword still has -- the loop's test, the refill test, and the guard
    keeping an AC coefficient off a block's DC. Removing the third needs a
    per-stream scratch cell or the acceptance that a malformed packet may
    clobber a DC, for about 6% of one kernel. Not worth it next to the
    transform.

## Found while doing items 14-17

29. [x] **The transform kernels were addressing their tables, not
    transforming.** Items 14 to 17 each named a plausible cost in
    `k_fdct_quant` and `k_dequant_idct`, and none of them was the limit. Both
    kernels ran with the address unit at 98-99% of peak and every arithmetic
    pipe under 14%, warps stalled 56.6 cycles per issued instruction on MIO
    throttle: a `__constant__` read with a lane-dependent index is replayed
    once per distinct address, and the basis matrix cost 17 such reads a warp,
    about 128 replays over a tile. The SOL summary called this "compute bound"
    while the compute section called the same kernel under-utilised, which is
    what a saturated address unit looks like from either end.

    Six changes, each measured on its own
    ([transform tables](benchmarks/2026-12-19-rtx4000ada-transform-tables.md)):
    the two tables copied to shared memory once per CUDA block; the copy
    sourced from a `__device__` array rather than a `__constant__` one, so the
    one remaining divergent read coalesces; the intermediate between the passes
    held transposed and the basis laid out along whichever axis that kernel
    reads it, so eight scalar shared loads become two vector ones; both padded
    to a stride of 12, the smallest that is 16-byte aligned *and* conflict
    free; the forward kernel's closing permute pass replaced by the scan table
    read backwards; and item 14's two-dimensional grid.

    `k_dequant_idct` **4.78x** at 2160p and 4.55x at 1080p, `k_fdct_quant`
    **3.16x** and 3.04x. End to end, library decode +2.7% to +31.2% and encode
    -0.0% to +37.8%; FFmpeg decode +10.9% to +86.2%, the spread tracking how
    much of a clip's decode was transform rather than entropy. Bit-exact
    throughout: 13 verify cases, 80 decdiff combinations and 12 FFmpeg frame
    hashes all identical, psnr unchanged at 39.1558.

    The one methodological point worth keeping: the second change measured as
    nothing when it was made, because the kernel had just become bound by
    something else, and was worth 15-18% by the end of the list. Rebuilding the
    finished kernels with `__constant__` restored gives 235.3 µs and 236.5 µs
    against 199.3 and 205.5. A change that measures as nothing is not always
    worth nothing; it can be worth nothing yet.

30. [x] **`k_packet_layout` ran on one thread.** Found while measuring item
    29 and covered by no item in this plan. Profiled and fixed 2026-12-19
    ([packet layout](benchmarks/2026-12-19-rtx4000ada-packet-layout.md),
[host copies](benchmarks/2026-12-19-rtx4000ada-host-copies.md)).

    `launch_pack_packet` launches it `<<<1, 1>>>`: one thread, on a GPU with 48
    SMs and 192 schedulers. Its comment says "only the prefix calculation is
    serial", which is true of the *data* but not of the work -- a prefix sum is
    a scan, and a scan parallelises.

    | | 1080p | 2160p |
    | --- | ---: | ---: |
    | `ncu`, isolated | 190 µs | 375 µs |
    | `nsys`, depth 1 | 96 µs | 312 µs |
    | `nsys`, depth 3 | **156 µs** | **798 µs** |
    | share of encode kernel time, depth 3 | 15.9% | **26.2%** |
    | instructions | 15,185 | 30,059 |

    At 2160p depth 3 it is the second largest kernel in the codec, behind
    `k_entropy_encode` (1466 µs) and ahead of `k_fdct_quant` (536).

    What it is doing is waiting. `long_scoreboard` is **15.3 cycles of stall per
    issued instruction** at both sizes, `wait` another 2.0; at 18.7 cycles an
    instruction over 30,059 instructions that is the whole 375 µs. DRAM
    throughput is 0.03%. The L1 sector hit rate is 78%, so this is not a miss
    problem -- a dependent load on a single thread costs its full latency even
    out of cache, because there is no second warp to issue in the gap.

    The depth-1 and depth-3 rows are the other half of it: 312 µs becomes 798
    µs, 2.6x worse, purely from sharing the machine with the other frames'
    kernels. A latency-bound single thread has nothing to hide contention
    behind, so this kernel got *relatively* worse as a share of the frame
    (12.7% to 26.2%) precisely because item 18 made everything around it
    busier.

    The inner loop is two dependent global loads deep: `EncodeStream::lengths`
    is a pointer, so `streams[i].lengths[ac]` loads the pointer from a 56-byte
    stride and then the length through it. That happens `2 * slices * planes`
    times -- 1080 times for a 2160p frame with four planes -- strictly one
    after another.

    Replaced by one block of 256 threads and a block-wide exclusive scan over
    the `2 * slices * (planes + 1)` terms (the `+ 1` is each slice's own
    four-byte section length), with the two early returns becoming an OR
    reduction over the overflow flags and one comparison of the total against
    `capacity`. The kernel is **33.7x** faster at 1080p and **46.7x** at 2160p
    (375 to 8.03 µs isolated), and its share of encode kernel time falls from
    26.2% to 0.3% at 2160p depth 3.

    **And it bought no throughput at depth 3.** The decode column of the same
    measurement, which this kernel does not touch, moves -5.0% to +1.3%, so the
    depth-3 encode column's +0.6% to +2.4% is inside the noise. The gain is
    +6.1% to +7.5% at depth 1 and nothing at depth 3, because a one-thread
    kernel occupies one SM and leaves 47 for the other frames in flight, and
    `nsys` sums kernel durations whether or not they overlap. At 2160p depth 1
    the kernel time saved (305 µs) and the frame time saved (303 µs) agree to
    within 2 µs; at depth 3 the same 791 µs of kernel time buys 12 µs of frame.

    So the item is worth a third of the per-frame encode **latency** at 2160p,
    which a live transport cares about, and no throughput at the queue depth
    the library ships with. The lesson generalises and revises how the table in
    item 29 should be read: a share of summed kernel time says what to profile
    next, never what a change will be worth. Only wall time at the depth the
    thing runs at says that.

31. [ ] **The colour conversions.** `k_planar_to_bgra` is 17.3% of decode
    kernel time at 2160p pattern 2 (251 µs) and `k_bgra_to_planar` 203 µs on
    the encode side, both now larger relative shares than before the transform
    work. Items 4-7 touch the copies around them but not the kernels.

32. [ ] **`lens` has a word per stream that nothing writes.** Found with
    `compute-sanitizer --tool initcheck` while checking item 30, and
    pre-existing -- the baseline build reports the same 60 at 320x240.
    `Slot::lens` holds four words per stream; the entropy encoder writes three
    (DC bytes, AC bytes, overflow flag) and `runEntropyEncode` copies the whole
    array back to the host, which reads only those three. Harmless, but 60
    reports at the smallest test size will mask a real one. A `cudaMemsetAsync`
    at allocation, or a narrower copy, closes it.

33. [x] **The copies that cost are the frame, not the packet.** Found while
    measuring items 4-7 and the reason three of them turned out bounded. Every
    memcpy in a 2160p frame, grouped by size: the 33.18 MB source frame at
    1998 µs, the 33.18 MB decoded frame at 1258 µs, and the ~1.6 MB packet
    sections at 8 µs each. The frame is **96% of all copy time**; the packet,
    which is what items 4, 6 and 7 are about, is about 50 µs a frame each way.

    Copy time in total (3472 µs) does rival kernel time (3593 µs) at 2160p,
    which is what this section claimed, and it barely moves with queue depth --
    2040 µs of upload at depth 1 against 2093 at depth 3 -- so it is the part
    of the frame that frames in flight cannot hide. But the fix for it is items
    21 and 26, already done: a caller that hands over device memory skips both
    big copies. For a caller that cannot, item 6's allocator is the rest of the
    answer.

## Suggested order

Revised 2026-12-19, after items 1, 3, 8-10, 12, 14, 18, 20, 21, 26, 28-30, 33
and the measurement of 4-7
([baseline](benchmarks/2026-12-16-rtx4000ada-baseline.md),
[encode](benchmarks/2026-12-16-rtx4000ada-warp-entropy-encode.md),
[decode](benchmarks/2026-12-16-rtx4000ada-decode-reader.md),
[frames in flight](benchmarks/2026-12-16-rtx4000ada-frames-in-flight.md),
[device input](benchmarks/2026-12-17-rtx4000ada-device-input-encode.md),
[planar device decode](benchmarks/2026-12-17-rtx4000ada-device-planar-decode.md),
[per-codeword cost](benchmarks/2026-12-17-rtx4000ada-codeword-cost.md),
[transform tables](benchmarks/2026-12-19-rtx4000ada-transform-tables.md),
[packet layout](benchmarks/2026-12-19-rtx4000ada-packet-layout.md),
[host copies](benchmarks/2026-12-19-rtx4000ada-host-copies.md)).

1. Done: items 1, 3, 8, 9, 10, 12, 14, 18, 20, 21, 24, 25, 26, 28, 29, 30 and
   33; item 2 in part, and items 4-7 measured and partly done -- item 6's
   allocator is in, item 7 was already in for the queued path, and items 4 and
   5 are bounded and confined to the synchronous API. Items 19 and 24 were
   assessed and dropped without implementing: both would cost less than the
   run-to-run spread. **Items 13, 15, 16 and 17 are dropped on measurement**,
   not deferred -- each has its figures under its own entry.
2. **Item 31, the colour conversions.** `k_planar_to_bgra` is 17.3% of decode
   kernel time at 2160p and `k_bgra_to_planar` 203 µs on the encode side, and
   unlike the host items these are on every path at every queue depth. The
   largest unexamined kernels now that item 30 is done.
3. The rest of items 4-7, but only if the synchronous API matters to a caller:
   each is now bounded by a measurement rather than a guess, and none of them
   touches the queued path. Item 5 is a one-line memset and should ride along
   with whatever next touches that allocation.
4. The entropy decoder, for a third time, only with a different lever. It is
   51-88% of decode kernel time now that the transform has moved out of the
   way, though item 30 is a warning about reading that figure as headroom --
   check it against decode wall time at depth 3 before committing to the work.
   Item 28 left it a 45-instruction dependent chain a codeword on a grid of 270
   streams against 192 schedulers. The remaining factor is in the grid, not the
   chain: splitting a slice's AC section across threads needs either a second
   pass over the bitstream or lengths written at encode time, and both change
   the format or add a kernel. Worth designing properly rather than squeezing
   further. Unlike `k_packet_layout` this kernel does fill the machine, so its
   time is unlikely to be hiding behind anything.
5. Item 27, if a ten-bit device-memory source turns up; its cheap half is a
   shift parameter on one kernel.
6. Item 32 whenever something else touches that allocation; it is a one-line
   memset and only costs a misleading sanitizer report until then.
7. Item 11 last.
8. Items 22 and 23 are correctness, not speed; schedule them on their own
   merits.
