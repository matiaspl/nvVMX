/*
 * Device-side VMX1 entropy coder.
 *
 * This mirrors src/vmx_internal.h's BitWriter/BitReader exactly: MSB-first bit
 * packing into 64-bit big-endian words, the same Exp-Golomb run/value codes and
 * the same DC delta coding. src/cuda/vmx_kernel_tests.cpp checks device output
 * against the host coder symbol for symbol.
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

// inverse, matching libvmx GetIntFrom2MagSign(i)
__device__ __forceinline__ int32_t from_sm(int32_t i)
{
    int32_t t = i + (i & 1);
    return (t >> 1) - (t * (i & 1));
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

struct BitReader {
    const uint8_t* pos;
    const uint8_t* end;
    uint64_t temp;
    int      bits;

    __device__ __forceinline__ void reset(const uint8_t* b, size_t len)
    {
        pos = b; end = b + len; bits = 64; temp = load();
    }

    __device__ __forceinline__ int get_bit()
    {
        bits--;
        int v = (int)((temp >> bits) & 1);
        if (bits == 0) reload();
        return v;
    }

    __device__ __forceinline__ int peek_bit() const
    {
        return (int)((temp >> (bits - 1)) & 1);
    }

    __device__ __forceinline__ int get_zeros()
    {
        uint64_t shifted = (bits >= 64) ? temp : (temp << (64 - bits));
        int nz = (shifted == 0) ? 64 : __clzll(shifted);
        if (nz >= bits) {
            nz = bits;
            bits = 0;
            reload();
            int nz2 = (temp == 0) ? 64 : __clzll(temp);
            bits -= nz2;
            nz += nz2;
            return nz;
        }
        bits -= nz;
        return nz;
    }

    __device__ __forceinline__ uint64_t get_bits(int n)
    {
        uint64_t v = 0;
        while (n > 0) {
            int b = (n > bits) ? bits : n;
            if (v) v <<= b;
            bits -= b;
            v |= (temp >> bits) & ((b >= 64) ? ~0ULL : ((1ULL << b) - 1));
            n -= b;
            if (bits == 0) reload();
        }
        return v;
    }

    // returns 1 and sets coef for a coefficient, 0 and sets zeros for a run
    __device__ __forceinline__ int get_ac_symbol(int* zeros, int32_t* coef)
    {
        if (get_bit()) {
            if (peek_bit()) { get_bit(); *zeros = 1; return 0; }
            get_bit();
            int nz = get_zeros();
            *zeros = (int)get_bits(nz + 2);
            return 0;
        }
        int nz = get_zeros();
        uint64_t v = get_bits(nz + 2);
        *coef = from_sm((int32_t)(v - 1));
        return 1;
    }

    __device__ __forceinline__ int32_t get_dc_delta()
    {
        if (get_bit()) { get_bit(); return 0; }
        int nz = get_zeros();
        uint64_t v = get_bits(nz + 2);
        return from_sm((int32_t)(v - 1));
    }

    __device__ __forceinline__ void align_plane()
    {
        int r = bits & 7;
        if (r) get_bits(r);
    }

private:
    __device__ __forceinline__ void reload() { bits = 64; temp = load(); }

    __device__ __forceinline__ uint64_t load()
    {
        uint64_t v = 0;
        size_t avail = (size_t)(end - pos);
        size_t n = avail < 8 ? avail : 8;
        for (size_t i = 0; i < n; i++) v |= (uint64_t)pos[i] << (i * 8);
        pos += n;
        return __builtin_bswap64(v);
    }
};

} // namespace cuda
} // namespace vmx
