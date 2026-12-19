# Items 8, 9 and 10: warp-cooperative entropy encode

2026-12-16, same machine and method as
[the baseline](2026-12-16-rtx4000ada-baseline.md), measured with
`tools/gpu_bench.sh`. One warp per slice/plane stream instead of one thread,
for both the AC and the DC stream.

Every one of the 13 `vmx_gpu_tests verify` cases is still bitstream-identical
to the CPU coder, as are 168 further encodes covering four patterns (smooth,
noise, flat, flat with one spike), six qualities from 1 to 100, and seven
sizes including ragged heights and 4K.

## The kernel

`k_entropy_encode`, per frame, from the FFmpeg encode traces:

| case | before | after | |
| --- | ---: | ---: | ---: |
| 1080p yuv422p | 2.709 ms | 0.376 ms | **7.2x** |
| 1080p yuva422p | 2.571 ms | 0.377 ms | **6.8x** |
| 1080p yuv422p10 | 2.982 ms | 0.374 ms | **8.0x** |
| 2160p yuv422p | 5.925 ms | 1.041 ms | **5.7x** |
| 2160p yuva422p | 5.756 ms | 1.153 ms | **5.0x** |
| 2160p yuv422p10 | 6.362 ms | 1.094 ms | **5.8x** |

## End to end

Library encode, which does not wait on FFmpeg:

| case | before | after | |
| --- | ---: | ---: | ---: |
| 1080p uyvy | 251.9 fps | 592.5 fps | **+135%** |
| 1080p bgra | 231.6 fps | 471.3 fps | **+104%** |
| 1080p p216 | 110.8 fps | 330.2 fps | **+198%** |
| 2160p uyvy | 105.9 fps | 192.3 fps | **+82%** |
| 2160p bgra | 89.5 fps | 134.5 fps | **+50%** |
| 2160p p216 | 42.9 fps | 92.2 fps | **+115%** |

Through FFmpeg, where the wrapper's source floor starts to bite:

| case | before | after | | floor |
| --- | ---: | ---: | ---: | ---: |
| 1080p yuv422p | 228.0 fps | 467.4 fps | **+105%** | 997.0 |
| 1080p yuva422p | 218.0 fps | 387.1 fps | **+78%** | 747.4 |
| 1080p yuv422p10 | 196.0 fps | 359.8 fps | **+84%** | 598.1 |
| 2160p yuv422p | 88.6 fps | 146.9 fps | **+66%** | 298.0 |
| 2160p yuva422p | 77.6 fps | 93.2 fps | **+20%** | 124.2 |
| 2160p yuv422p10 | 72.9 fps | 79.1 fps | **+8.5%** | 93.1 |

The last two rows are the same kernel win as the others; they are small because
those cases now sit against FFmpeg's own demux and convert cost (93.2 against a
124.2 fps floor, 79.1 against 93.1). Judge them from the library rows.

Decode is untouched and unchanged, within noise: 271.8 against 272.7 fps at
1080p, 111.7 against 109.6 at 2160p.

## What this moves next

* **`k_entropy_decode` is now the largest kernel in the codec by a wide
  margin** -- 1.858 ms of a 2.676 ms decoded frame at 1080p, 4.367 ms of 8.725
  at 2160p 10-bit, against an encoder that no longer has a kernel over 1.2 ms.
  Plan item 12 is now the whole story on the decode side.
* **`k_fdct_quant` has become the largest encode kernel in one case** (2160p
  yuva422p: 1.406 ms against the entropy coder's 1.153 ms) and is second in
  every other. The baseline note called items 14-16 not worth doing on their
  own; at 0.23-1.41 ms against an encoder frame of 1.0-10.1 ms that is no
  longer obviously true for encode, though it is still well behind item 12.
* **Encode is no longer kernel-dominated.** Kernels are 63%, 46%, 37%, 53%,
  35% and 21% of the steady wall time across the six cases, against 64-89%
  before. The host items (4, 5, 7) and item 18 are worth more than they were.
* Encode copies now rival the kernels at 2160p (2.100 ms against 2.077 ms of
  kernels for 10-bit), which points at items 6 and 21.

## How it works

VMX1 carries no coding context: `put_zero_run(n)` is `2 * bits(n)` bits and
`put_value(v)` is `2 * bits(v) - 1`, each a function of its own value alone.
So 32 lanes take 32 consecutive coefficients, decide their codewords with one
`__ballot_sync` and a `__clz` for the zero run, and concatenate them with a
warp prefix sum. `k_fdct_quant` already writes `out[block * 64 + i]` in scan
order, which is coding order, so a step's lanes read 32 contiguous `int16`
with no transpose -- nvProRes needed one (their item 7) because their coding
order runs across blocks.

DC went parallel in the same kernel (item 9): a delta is `dc[b] - dc[b-1]`
with no feedback, so lane *b* needs only its own DC and one `__shfl_up_sync`.
Leaving it serial would have made it the new bottleneck. The AC pass no longer
loads the DC at all -- it masks coefficient 0, which the reference coder counts
as a zero -- so item 10's ninth 16-byte load per block is gone with it.

Bits land MSB first in a 72-word staging buffer per warp in shared memory,
`atomicOr` at the lane's bit offset; complete 32-bit words are flushed
big-endian, the byte order `BitWriter` produces. Between steps the buffer
holds the partial word in `sh[0]` and zeros everywhere else, so no step has to
clear it -- but `reset` must clear all of it, which is the one bug this took:
zeroing only `sh[0]` left `append` ORing into uninitialised shared memory, and
`sh[0] = sh[k]` then carried the garbage down. Byte *lengths* were right in
every case, so the symptom was a packet of the correct size with wrong bytes.
