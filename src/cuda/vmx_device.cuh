/*
 * Device-side VMX1 entropy coder.
 *
 * This mirrors src/vmx_internal.h's BitWriter/BitReader exactly: MSB-first bit
 * packing into 64-bit big-endian words, the same Exp-Golomb run/value codes and
 * the same DC delta coding. tests/vmx_gpu_tests.cpp ("verify") checks the
 * device output against the host coder byte for byte.
 */
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace vmx {
namespace cuda {

__device__ __forceinline__ int bits_for(int32_t v)
{
    if (v <= 0) return 1;
    return 32 - __clz((uint32_t)v);
}

// positive i -> 2i+1, negative i -> 2|i|
__device__ __forceinline__ int32_t to_sm1(int32_t i)
{
    return (i < 0) ? ((-i) << 1) : ((i << 1) + 1);
}

// The inverse of to_sm1 applied to a decoded codeword, matching libvmx
// GetIntFrom2MagSign(v - 1). Written out it is five dependent steps; read as
// the inverse of to_sm1 it is two, since to_sm1 put the magnitude above the
// sign bit: an odd codeword came from a positive value and an even one from a
// negative, and either way the magnitude is the codeword halved.
__device__ __forceinline__ int32_t from_sm1(uint32_t v)
{
    const int32_t mag = (int32_t)(v >> 1);
    return mag * (2 * (int32_t)(v & 1) - 1);
}

struct BitWriter {
    uint8_t* buf;
    uint8_t* pos;
    size_t   cap;
    uint64_t temp;
    int      bits;
    bool     over;

    __device__ __forceinline__ void reset(uint8_t* b, size_t c)
    {
        buf = b; pos = b; cap = c; temp = 0; bits = 64; over = false;
    }

    __device__ __forceinline__ void put(uint64_t code, int len)
    {
        if (len <= 0) return;
        if (len > bits) { temp |= code >> (len - bits); bits = 0; }
        else { bits -= len; temp |= code << bits; }
        if (bits < 33) flush32();
    }

    // '1' then (bc-1) zeros then n in bc bits, bc = bits(n); 2*bc bits total
    __device__ __forceinline__ void put_zero_run(uint32_t n)
    {
        int bc = bits_for((int32_t)n);
        put(((uint64_t)1 << (2 * bc - 1)) | (uint64_t)n, bc * 2);
    }

    __device__ __forceinline__ void put_value(int32_t v)
    {
        put((uint64_t)v, 2 * bits_for(v) - 1);
    }

    __device__ __forceinline__ void put_dc_delta(int32_t delta)
    {
        if (delta == 0) { put(3, 2); return; }
        int32_t code = to_sm1(delta);
        put((uint64_t)code, 2 * bits_for(code) - 1);
    }

    __device__ __forceinline__ void finish()
    {
        if (bits < 64) {
            int toWrite = 64 - bits;
            while (toWrite > 0) {
                if (pos < buf + cap) *pos = (uint8_t)(temp >> 56);
                else over = true;
                pos++;
                temp <<= 8;
                toWrite -= 8;
            }
            bits = 64;
            temp = 0;
        }
    }

    __device__ __forceinline__ size_t bytes() const { return (size_t)(pos - buf); }

private:
    __device__ __forceinline__ void flush32()
    {
        uint64_t v = __builtin_bswap64(temp);
        if (pos + 8 <= buf + cap) {
            for (int i = 0; i < 8; i++) pos[i] = (uint8_t)(v >> (i * 8));
        } else {
            over = true;
            for (int i = 0; i < 8; i++) if (pos + i < buf + cap) pos[i] = 0;
        }
        temp <<= 32;
        pos += 4;
        bits += 32;
    }
};

// The decoder's window on one byte stream. The next bit to decode is bit 63 of
// `cur` and `fill` counts the bits below it that have been supplied. Words
// arrive 32 bits at a time from word-aligned __ldg loads, byte-swapped with
// __byte_perm and stitched across the stream's own alignment with
// __funnelshift_l. Each is loaded one refill before it is wanted, and swapped
// at that later refill rather than at the load, so that neither the load nor
// the instruction reading it is what the thread stands on. No VMX1 codeword
// runs past 33 bits (a DC delta of +-65535 is the longest), so a window of 33
// resident bits can always yield a whole one.
//
// What a codeword costs here is latency, not work: one thread has a slice's
// stream to itself and there is no second warp on its scheduler to hide behind
// (docs/benchmarks/2026-12-17-rtx4000ada-codeword-cost.md), so the shape of the
// chain from the window to the next codeword's position is the whole of it.
struct BitReader {
    const uint32_t* w;      // the stream's first byte, rounded down to a word
    const uint8_t*  raw;    // the stream itself, for its last word and beyond
    int      len;           // its length in bytes
    int      wfull;         // aligned words lying wholly inside it
    int      widx;          // next word to fetch
    int      shift;         // bits of the first word that precede the stream
    uint32_t ra, rb;        // the word feeding the window, and the next, in flight
    uint64_t cur;
    int      fill;
    int      count;         // z plus the leading bit, for the window as it is
    bool     floored;       // that count is the floor, not a prefix that ended
    bool     bad;           // a prefix longer than any VMX1 codeword carries

    __device__ __forceinline__ void reset(const uint8_t* b, size_t n)
    {
        raw   = b;
        len   = (int)n;
        shift = (int)((uintptr_t)b & 3) * 8;
        w     = (const uint32_t*)((uintptr_t)b & ~(uintptr_t)3);
        wfull = ((shift >> 3) + len) >> 2;
        ra    = __byte_perm(fetch(0), 0, 0x0123);
        rb    = fetch(1);
        widx  = 2;
        cur = 0; fill = 0; bad = false;
        refill();                       // two words, so fill lands on 64
        recount();
    }

    // Returns 1 and sets coef for a coefficient, 0 and sets zeros for a run.
    __device__ __forceinline__ int get_ac_symbol(int* zeros, int32_t* coef)
    {
        // A run leads with 1 and a value with 0. What follows is the same code
        // either way: bc-1 zeros, then the number itself in bc bits, its top
        // bit set. Taking the leading 1 of a run out of the way leaves one
        // form, whose length is twice its zero count plus one and whose value
        // is the whole of it, the zeros contributing nothing. The value shifts
        // that bit away; the length has it cleared instead, which is what lets
        // the count be taken before the bit is read (see recount).
        //
        // `count` already holds z + run for the window as it stands (see
        // recount), so the length is one multiply-add away and the window can
        // move before this symbol's own value is worked out.
        bad |= floored;
        const int run = (int)(cur >> 63);
        const int z = count - run;
        const int sh = 63 - 2 * z;
        const uint64_t c = cur << run;
        consume(2 * count + 1 - run);
        const uint32_t v = (uint32_t)(c >> sh);
        *zeros = (int)v;
        *coef  = from_sm1(v);
        return 1 - run;
    }

    __device__ __forceinline__ int32_t get_dc_delta()
    {
        // Delta 0 is "11" and every other delta leads with 0. "11" decodes as
        // the value 1, which from_sm1 already turns back into 0, so the two
        // cases differ only in length. The leading bit is part of the value
        // here rather than a marker to shift away, which is the one difference
        // from an AC symbol; the count and the length are the same arithmetic.
        bad |= floored;
        const int zero = (int)(cur >> 63);
        const int z = count - zero;
        const int sh = 63 - 2 * z;
        const uint64_t c = cur;
        consume(2 * count + 1 - zero);
        return from_sm1((uint32_t)(c >> sh));
    }

    // Every bit the window holds came from the stream in whole 32-bit words, so
    // the stream is byte aligned exactly when the window is.
    __device__ __forceinline__ void align_plane() { consume(fill & 7); }

private:
    // 16 zeros is the longest prefix the writer emits, so a bit sixteen places
    // down floors the count at 16 for free, inside the mask the count already
    // needs. Without it a malformed stream could name a length past the
    // window's width; with it the length stays inside it and no compare and
    // select sit between the count and the shift.
    static constexpr uint32_t kPrefixFloor = 0x8000u;

    // The count both symbol forms read: the window's leading zeros with its
    // leading bit cleared first, which is z for a value (it leads with 0
    // anyway) and z + 1 for a run or a zero DC delta (the cleared bit reads as
    // one zero more). Each form takes its own leading bit back off in the
    // multiply-add that follows.
    //
    // It is taken here, the moment the window moves, and not where it is used:
    // counting leading zeros is the one step here that is not plain arithmetic
    // and the thread would otherwise stand on it. From here its latency is
    // spent on the symbol just read being turned into a value and stored.
    // (Holding it as the counted bit's place instead, which would fold the
    // subtraction from 31 away, was measured 2% slower: the lengths and value
    // shifts then need a multiply-add each where they shared one.)
    //
    // Nothing at or above the floor bit means the prefix ran longer than any
    // codeword carries, which is the floor having been reached rather than a
    // length read: the symbols have stopped meaning anything, and the caller
    // abandons the plane once the loop it is in has ended. From that point the
    // lengths a malformed stream yields are this reader's own, not the host
    // coder's -- nothing it decodes is meant to agree past here. The finding is
    // only recorded here and not acted on, because counting ahead also counts
    // the padding after the last codeword of a stream, which is all zeros and
    // would read as a bad prefix: `bad` is raised by whichever call goes on to
    // use the count, and a count nothing reads is never held against it.
    __device__ __forceinline__ void recount()
    {
        const uint32_t top = (uint32_t)(cur >> 32) & 0x7fffffffu;
        floored = (top & ~(kPrefixFloor - 1)) == 0;
        count = __clz(top | kPrefixFloor);
    }

    __device__ __forceinline__ void consume(int n)
    {
        cur <<= n;
        fill -= n;
        refill();
        recount();
    }

    // Back to at least 33 bits. The second word is wanted only when a 33-bit
    // codeword emptied the window exactly, which cannot be so unless the first
    // was wanted too, so it is tested inside it: at the top level its test
    // would be a second branch on every codeword to catch one in thousands.
    __device__ __forceinline__ void refill()
    {
        if (fill <= 32) {
            cur |= (uint64_t)next_word() << (32 - fill);
            fill += 32;
            if (fill <= 32) { cur |= (uint64_t)next_word() << (32 - fill); fill += 32; }
        }
    }

    // `ra` is the word feeding the window, in stream order. `rb` is the one
    // behind it, still as it was loaded: the byte swap waits until here, a
    // refill later, so that it is not the instruction standing on the load.
    __device__ __forceinline__ uint32_t next_word()
    {
        const uint32_t next = __byte_perm(rb, 0, 0x0123);
        const uint32_t s = __funnelshift_l(next, ra, shift);
        ra = next;
        rb = fetch(widx++);             // wanted only at the refill after this
        return s;
    }

    // Returns the word as it lies in memory, for next_word() to swap.
    __device__ __forceinline__ uint32_t fetch(int i) const
    {
        if (i < wfull) return __ldg(w + i);
        // The stream's last word runs past its end, and the prefetch past that.
        // The writer pads its final byte with zeros, so zeros read alike here.
        uint32_t v = 0;
        const int base = i * 4 - (shift >> 3);
        for (int k = 0; k < 4; ++k) {
            const int o = base + k;
            if (o >= 0 && o < len) v |= (uint32_t)raw[o] << (8 * k);
        }
        return v;
    }
};

} // namespace cuda
} // namespace vmx
