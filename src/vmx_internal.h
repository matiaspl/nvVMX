/*
 * nvVMX: GPU (CUDA) implementation of the VMX1 codec used by
 * Open Media Transport (OMT).
 *
 * VMX1 is the intra-only codec carried by OMT when a stream is compressed.
 * This project implements the same bitstream so that frames produced here are
 * decodable by libvmx/vMix/OBS receivers, and frames produced by them can be
 * decoded here.
 *
 * Bitstream layout (reverse-engineered from libvmx, MIT, Open Media Transport
 * Contributors -- see LICENSE-libvmx.txt):
 *
 *   frame header
 *     1 byte  format  (1 = progressive, 2 = interlaced)
 *     1 byte  quality (0..100, indexes the quantisation preset table)
 *     1 byte  slice count
 *   or, when dcShift != 0:
 *     1 byte  3 (extended)
 *     1 byte  dcShift
 *     1 byte  format
 *     1 byte  quality
 *     1 byte  slice count
 *
 *   for each slice:  u32 little-endian length, then DC bitstream bytes
 *   for each slice:  u32 little-endian length, then AC bitstream bytes
 *   (preview-only frames stop after the DC section)
 *
 * A slice is 16 rows tall. Each slice's DC and AC streams each hold one
 * byte-aligned segment per plane, in plane order Y, U, V, A. Alpha is only
 * present when the encoder was fed an alpha-capable format.
 *
 * MSB-first bit packing, 64-bit words, big-endian byte order inside the word.
 */
#pragma once

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <vector>

namespace vmx {

// ---------------------------------------------------------------------------
// Format constants (identical to libvmx)
// ---------------------------------------------------------------------------

enum {
    SLICE_HEIGHT = 16,
    QUALITY_COUNT = 25,
    MAX_PLANES = 4,
    DECODE_MATRIX_COUNT = 64,
};

enum Profile {
    PROFILE_DEFAULT = 0,
    PROFILE_LQ = 33,
    PROFILE_SQ = 66,
    PROFILE_HQ = 99,
    PROFILE_OMT_LQ = 133,
    PROFILE_OMT_SQ = 166,
    PROFILE_OMT_HQ = 199,
};

enum ColorSpace {
    COLORSPACE_UNDEFINED = 0,
    COLORSPACE_BT601 = 601,
    COLORSPACE_BT709 = 709,
};

enum CodecFormat {
    CODEC_FORMAT_NONE = 0,
    CODEC_FORMAT_PROGRESSIVE = 1,
    CODEC_FORMAT_INTERLACED = 2,
    CODEC_FORMAT_EXTENDED = 3,
};

enum ImageFormat {
    IMAGE_UYVY,
    IMAGE_YUY2,
    IMAGE_NV12,
    IMAGE_YV12,
    IMAGE_YUVPLANAR422,
    IMAGE_BGRA,
    IMAGE_BGRX,
    IMAGE_UYVA,
    IMAGE_P216,
    IMAGE_PA16,
};

enum Err {
    ERR_OK = 0,
    ERR_UNKNOWN,
    ERR_INVALID_CODEC_FORMAT,
    ERR_INVALID_SLICE_COUNT,
    ERR_BUFFER_OVERFLOW,
    ERR_INVALID_INSTANCE,
    ERR_INVALID_PARAMETERS,
    ERR_NOT_IMPLEMENTED,
    ERR_CUDA,
    ERR_QUEUE_FULL,     // submit: as many frames are in flight as the depth allows
    ERR_QUEUE_EMPTY,    // retrieve: nothing has been submitted
};

enum Backend {
    BACKEND_AUTO = 0,   // CUDA when available, else CPU
    BACKEND_CPU = 1,    // host reference implementation
    BACKEND_CUDA = 2,   // all stages on the GPU
};

const int MIN_WIDTH = 16;
const int MIN_HEIGHT = 16;
const int MAX_WIDTH = 7680;
const int MAX_HEIGHT = 4320;
const int OMT_MINQ = 52;
const int MAXQ = 98;

// Profile, resolution, target Mbps, dcShift, minQuality, threads
struct BitrateRow { int profile, resolution, target, dcShift, minQuality, threads; };
extern const BitrateRow BITRATE_TABLE[36];

// Quantisation preset scalars: divisor = base[y] * QUALITY[i]
extern const int QUALITY[QUALITY_COUNT];

// 8x8 base quantisation matrix (zlib-ish, as used by VMX)
extern const uint16_t DEFAULT_QUANT_MATRIX[64];

// Zig-zag scan order: ZIGZAG[k] = raster index of the k-th coefficient
extern const uint8_t ZIGZAG[64];

// Colour matrices (BT.709 / BT.601), fixed point scaled as in libvmx
struct ShortRGB { short R, G, B; };
extern const ShortRGB RGB_YUV_709[3];
extern const ShortRGB RGB_YUV_601[3];
extern const short YUV_RGB_709[5];
extern const short YUV_RGB_601[5];

// ---------------------------------------------------------------------------
// Bit writer -- byte-for-byte identical behaviour to libvmx's encoder macros
// ---------------------------------------------------------------------------
class BitWriter {
public:
    BitWriter() { reset(nullptr, 0); }

    void reset(uint8_t* buf, size_t cap) {
        buf_   = buf;
        cap_   = cap;
        pos_   = buf;
        temp_  = 0;
        bits_  = 64;
        over_  = false;
    }

    // Append the low `len` bits of `code`, MSB first.
    inline void put(uint64_t code, int len) {
        if (len <= 0) return;
        if (len > bits_) { temp_ |= code >> (len - bits_); bits_ = 0; }
        else { bits_ -= len; temp_ |= code << bits_; }
        if (bits_ < 33) flush32();
    }

    // Emit a zero run `n >= 1` using VMX's run code:
    //   '1' then (bc-1) zeros then n in bc bits, bc = bits(n); total 2*bc bits.
    inline void put_zero_run(uint32_t n) {
        int bc = bits_for(n);
        put(((uint64_t)1 << (2 * bc - 1)) | n, bc * 2);
    }

    // Emit a coded value `v >= 2` (sign/magnitude form, see encode_value()):
    //   v in (2*bits(v) - 1) bits.
    inline void put_value(int32_t v) {
        put((uint64_t)v, 2 * bits_for(v) - 1);
    }

    // Emit a DC delta: 0 -> '11', else the value code above.
    inline void put_dc_delta(int32_t delta) {
        if (delta == 0) { put(3, 2); return; }
        int32_t code = to_sign_magnitude_plus_one(delta);
        put((uint64_t)code, 2 * bits_for(code) - 1);
    }

    inline void finish() {
        if (bits_ < 64) {
            int bitsToWrite = 64 - bits_;
            while (bitsToWrite > 0) {
                if (pos_ < buf_ + cap_) *pos_ = (uint8_t)(temp_ >> 56);
                else over_ = true;
                pos_++;
                temp_ <<= 8;
                bitsToWrite -= 8;
            }
            bits_ = 64;
            temp_ = 0;
        }
    }

    size_t bytes() const { return (size_t)(pos_ - buf_); }
    bool   overflowed() const { return over_; }
    void   reserve(size_t n) { cap_ = n; }

    static inline int bits_for(int32_t v) {
        // number of significant bits of v (v >= 1). v <= 0 -> 1.
        if (v <= 0) return 1;
        return 32 - __builtin_clz((uint32_t)v);
    }

    // VMX's signed mapping: positive i -> 2i+1, negative i -> 2|i|.
    // The decoder's inverse subtracts one first, so the parity selects the sign.
    static inline int32_t to_sign_magnitude_plus_one(int32_t i) {
        return (i < 0) ? ((-i) << 1) : ((i << 1) + 1);
    }

private:
    inline void flush32() {
        uint64_t v = swap64(temp_);
        size_t n = 8;
        if (pos_ + n <= buf_ + cap_) memcpy(pos_, &v, 8);
        else { over_ = true; if (pos_ < buf_ + cap_) memset(pos_, 0, (size_t)(buf_ + cap_ - pos_)); }
        temp_ <<= 32;
        pos_ += 4;
        bits_ += 32;
    }

    static inline uint64_t swap64(uint64_t v) { return __builtin_bswap64(v); }

    uint8_t* buf_;
    uint8_t* pos_;
    size_t   cap_;
    uint64_t temp_;
    int      bits_;
    bool     over_;
};

// ---------------------------------------------------------------------------
// Bit reader -- mirror of the writer, tolerant of truncated input
// ---------------------------------------------------------------------------
class BitReader {
public:
    BitReader() { reset(nullptr, 0); }

    void reset(const uint8_t* buf, size_t len) {
        buf_  = buf;
        end_  = buf + len;
        pos_  = buf;
        bits_ = 64;
        temp_ = load();
        zero_ = false;
    }

    // Returns false when the stream is exhausted (zero padded from then on).
    inline int get_bit() {
        bits_--;
        int v = (int)((temp_ >> bits_) & 1);
        if (bits_ == 0) reload();
        return v;
    }

    inline int peek_bit() const { return (int)((temp_ >> (bits_ - 1)) & 1); }

    // Count leading zeros among the remaining bits. Mirrors libvmx GETZEROS:
    // if every remaining bit of the current word is zero, refill and continue.
    inline int get_zeros() {
        uint64_t shifted = (bits_ >= 64) ? temp_ : (temp_ << (64 - bits_));
        int nz = (shifted == 0) ? 64 : __builtin_clzll(shifted);
        if (nz >= bits_) {
            nz = bits_;
            bits_ = 0;
            reload();
            int nz2 = (temp_ == 0) ? 64 : __builtin_clzll(temp_);
            bits_ -= nz2;
            nz += nz2;
            return nz;
        }
        bits_ -= nz;
        return nz;
    }

    inline uint64_t get_bits(int n) {
        uint64_t v = 0;
        while (n > 0) {
            int b = n > bits_ ? bits_ : n;
            if (v) v <<= b;
            bits_ -= b;
            v |= (temp_ >> bits_) & ((b == 64) ? ~0ULL : ((1ULL << b) - 1));
            n -= b;
            if (bits_ == 0) reload();
        }
        return v;
    }

    // Decode one AC symbol. `coef` receives the dequantised-later coefficient,
    // `zeros` the number of coefficients skipped. Exactly one of the two is
    // meaningful: value==1 means a coefficient, value==0 a zero run.
    struct AcSym { int is_value; int zeros; int32_t coef; };

    inline AcSym get_ac_symbol() {
        AcSym s{0, 0, 0};
        if (get_bit()) {
            // zero run: '11' is a run of one, '10' then a coded run length
            if (peek_bit()) { get_bit(); s.zeros = 1; }
            else {
                get_bit();                  // consume the '0' of '10'
                int nz = get_zeros();
                int bc = nz + 2;
                uint64_t v = get_bits(bc);
                s.zeros = (int)v;
            }
        } else {
            int nz = get_zeros();
            int bc = nz + 2;
            uint64_t v = get_bits(bc);
            s.is_value = 1;
            s.coef = from_sign_magnitude_plus_one((int32_t)(v - 1));
        }
        return s;
    }

    // Decode a DC delta. libvmx consumes exactly two bits for a zero delta and
    // ignores the second bit's value, so mirror that to stay in sync.
    inline int32_t get_dc_delta() {
        if (get_bit()) { get_bit(); return 0; }
        int nz = get_zeros();
        int bc = nz + 2;
        uint64_t v = get_bits(bc);
        return from_sign_magnitude_plus_one((int32_t)(v - 1));
    }

    // Finish a plane: skip to the next byte boundary.
    inline void align_plane() {
        int r = bits_ & 7;
        if (r) get_bits(r);
    }

    static inline int32_t from_sign_magnitude_plus_one(int32_t v) {
        return ((v + (v & 1)) >> 1) - ((v + (v & 1)) * (v & 1));
    }

    bool exhausted() const { return zero_ && bits_ >= 64; }

private:
    inline void reload() {
        bits_ = 64;
        temp_ = load();
    }

    inline uint64_t load() {
        uint64_t v = 0;
        if (pos_ + 8 <= end_) memcpy(&v, pos_, 8);
        else {
            size_t avail = (size_t)(end_ - pos_);
            if (avail) memcpy(&v, pos_, avail);
            v = __builtin_bswap64(v);            // big-endian in stream
            if (avail < 8) {
                zero_ = true;
                pos_ = end_;
                return v;
            }
            pos_ += 8;
            return v;
        }
        pos_ += 8;
        return __builtin_bswap64(v);
    }

    const uint8_t* buf_;
    const uint8_t* pos_;
    const uint8_t* end_;
    uint64_t temp_;
    int      bits_;
    bool     zero_;
};

} // namespace vmx
