# Item 12: the decoder's bit reader and codeword chain

2026-12-16, same machine and method as
[the baseline](2026-12-16-rtx4000ada-baseline.md), measured with
`tools/gpu_bench.sh`. `k_entropy_decode` keeps one thread per slice stream --
nothing else is possible, see "Why one thread stays" below -- but each codeword
now costs a short, branch-free chain over a window fed by aligned 32-bit loads.

Every one of the 13 `vmx_gpu_tests verify` cases still decodes identically to
the CPU decoder, as do 168 further decodes covering four patterns (smooth,
noise, flat, flat with one spike), six qualities from 1 to 100, and seven sizes
including ragged heights and 4K, each compared both as a full image and as a
1/8 preview, which is the DC-only path. `compute-sanitizer --tool memcheck`
reports no errors over all 13 cases, which matters here because the reader now
loads whole words from a stream whose own start is not word-aligned. The new
reader is also checked directly against a reference writer at every byte
alignment, over every codeword length the format can produce, by
`tools/check_device_reader.sh`, which needs neither a toolkit nor a GPU.

## The kernel

`k_entropy_decode`, per frame, from the FFmpeg decode traces:

| case | before | after | |
| --- | ---: | ---: | ---: |
| 1080p yuv422p | 1.858 ms | 1.194 ms | **1.56x** |
| 1080p yuva422p | 1.857 ms | 1.195 ms | **1.55x** |
| 1080p yuv422p10 | 2.273 ms | 1.459 ms | **1.56x** |
| 2160p yuv422p | 3.534 ms | 2.293 ms | **1.54x** |
| 2160p yuva422p | 3.535 ms | 2.300 ms | **1.54x** |
| 2160p yuv422p10 | 4.367 ms | 2.849 ms | **1.53x** |

The library traces, where the same kernel decodes frames the same process just
encoded, agree and run a little further ahead: 1.744 -> 1.025 ms (1.70x) at
1080p uyvy, 2.896 -> 1.619 (1.79x) at 2160p uyvy, 11.585 -> 7.283 (1.59x) at
2160p p216.

## End to end

Library decode:

| case | before | after | |
| --- | ---: | ---: | ---: |
| 1080p uyvy | 352.2 fps | 475.4 fps | **+35%** |
| 1080p bgra | 371.4 fps | 466.6 fps | **+26%** |
| 1080p p216 | 152.8 fps | 209.2 fps | **+37%** |
| 2160p uyvy | 144.6 fps | 177.4 fps | **+23%** |
| 2160p bgra | 140.6 fps | 163.0 fps | **+16%** |
| 2160p p216 | 58.9 fps | 78.8 fps | **+34%** |

Through FFmpeg, which carries its own per-frame cost:

| case | before | after | |
| --- | ---: | ---: | ---: |
| 1080p yuv422p | 271.8 fps | 333.1 fps | **+23%** |
| 1080p yuva422p | 249.2 fps | 295.9 fps | **+19%** |
| 1080p yuv422p10 | 231.7 fps | 281.0 fps | **+21%** |
| 2160p yuv422p | 111.7 fps | 126.6 fps | **+13%** |
| 2160p yuva422p | 94.5 fps | 107.0 fps | **+13%** |
| 2160p yuv422p10 | 90.5 fps | 103.0 fps | **+14%** |

Encode is untouched by this change and measures as such: the encode kernels
come out within 0.01 ms of the item 8 run in every case. The encode fps in this
run wander either way by up to 7% against that run, with per-measurement
spreads as wide as 11%, which is host-side noise in the FFmpeg source path and
not a signal.

In the two 4-plane cases the library now decodes faster than it encodes (1080p
bgra 466.6 against 459.7, 2160p bgra 163.0 against 134.4). That is a first.

## What this moves next

`k_entropy_decode` is still the largest kernel in a decoded frame everywhere,
but no longer by the margin it was: 1.194 ms of a 2.007 ms frame at 1080p
yuv422p (59%, was 69%) and 2.300 of 6.711 at 2160p yuva422p (34%, was 44%).
`k_dequant_idct` is now within striking distance of it there (1.881 ms against
2.300), so items 14-17 reach the decoder as well as the encoder.

## How it works

The old reader held a 64-bit word assembled one byte at a time with a
byte-swap, refilled only once it was completely spent, and walked each codeword
through `get_bit`, `get_zeros` and a `while` loop in `get_bits`. The new one:

* **Aligned loads, one word ahead.** The stream's first byte is rounded down to
  a word; aligned words come in through `__ldg`, are byte-swapped with
  `__byte_perm`, and are stitched back across the stream's own alignment with
  `__funnelshift_l`. Each word is loaded one refill before it is wanted, so the
  load latency sits off the critical path. The stream's last word, and the
  prefetch past it, are assembled from bytes instead, so nothing is ever read
  outside the stream -- which is what `memcheck` confirms.
* **A window that is always deep enough.** No VMX1 codeword exceeds 33 bits (a
  DC delta of +-65535), so the window is topped back up to at least 33 bits
  after every codeword rather than when it runs dry.
* **One shape for every codeword.** A zero run leads with 1 and a value with 0,
  and what follows is the same code either way: `bc-1` zeros, then the number in
  `bc` bits. Shifting a run's leading 1 away leaves exactly one form, whose
  length is twice its leading-zero count plus one and whose value is the whole
  codeword read as an integer -- the leading zeros contribute nothing. So a
  symbol is a shift, a `__clzll`, a shift and an add, with no branch at all. A
  DC delta of 0 ("11") falls out of the same arithmetic, since it reads as the
  value 1 and `from_sm` already turns that into 0; only its length differs.

## Why one thread stays

A warp per stream would be the obvious next move after item 8, and it is not
available. A codeword's length is only known once it is decoded, so the next
one's position is too; and a slice's planes are concatenated with no offsets of
their own, so they cannot be split either. Packing several streams into the
lanes of one warp serializes them instead of overlapping them, which is the
dead end nvProRes measured at 51% slower.

`ncu` on the new kernel says the cost is now where the format leaves it. At
1080p: 136 threads, 40 registers each, no spilling, branch efficiency 100% with
zero divergent branches, memory 1.2% busy at 2% of peak bandwidth, and 1.61
achieved warps per SM. 1.80M SM-active cycles over roughly 25k codewords per
stream is about 71 cycles a codeword, which is dependent-ALU latency and
little else.

More warps would hide that latency, and there are none to be had: a frame holds
136 streams (270 at 2160p) and the GPU has 192 schedulers, so nearly every
scheduler already has a stream to itself and interleaving two on one would only
make each take twice as long. What is left is the chain itself -- a wider
window so the refill is not touched every codeword, or two codewords an
iteration to spread the loop's own work -- for perhaps another 10-20%. That is
a separate item, not this one.

## Reproduction

```
GPU_BENCH_FFMPEG=/path/to/ffmpeg tools/gpu_bench.sh out
```
