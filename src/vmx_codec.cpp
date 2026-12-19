/*
 * VMX1 frame codec: geometry, block transform, entropy coding, container.
 *
 * The pipeline is staged (transform -> entropy -> container) so the CUDA
 * backend can replace individual stages while producing identical bytes.
 */
#include "vmx_codec.h"
#include "vmx_transform.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace vmx {

namespace {

inline void align_up(int& v, int a) { while (v % a) v++; }

} // namespace

Codec::Codec(int width, int height, int profile, int colorSpace, int planes)
{
    configure(width, height, profile, colorSpace, planes);
}

Codec::~Codec() { free_buffers(); }

void Codec::free_buffers()
{
    for (int p = 0; p < 4; p++) {
        planeMem_[p].clear(); planeMem_[p].shrink_to_fit();
        coeffMeta_[p].data.clear(); coeffMeta_[p].data.shrink_to_fit();
    }
    slices_.clear();
}

Err Codec::configure(int width, int height, int profile, int colorSpace, int planes)
{
    if (width < MIN_WIDTH || width > MAX_WIDTH || (width & 1)) return ERR_INVALID_PARAMETERS;
    if (height < MIN_HEIGHT || height > MAX_HEIGHT) return ERR_INVALID_PARAMETERS;
    if (planes < 3) planes = 3;
    if (planes > 4) planes = 4;

    free_buffers();
    transform_init();

    if (profile == PROFILE_DEFAULT) profile = PROFILE_HQ;

    width_ = width;
    height_ = height;
    planes_ = planes;
    profile_ = profile;

    if (colorSpace == COLORSPACE_UNDEFINED)
        colorSpace = (height >= 720) ? COLORSPACE_BT709 : COLORSPACE_BT601;
    colorSpace_ = colorSpace;

    alignedHeight_ = height;
    align_up(alignedHeight_, SLICE_HEIGHT);
    sliceCount_ = alignedHeight_ / SLICE_HEIGHT;

    minQuality_ = 80;
    dcShift_ = 0;
    targetMin_ = targetMax_ = 0;
    for (int i = 0; i < 36; i++) {
        if (BITRATE_TABLE[i].profile != profile) continue;
        if (height < BITRATE_TABLE[i].resolution) continue;
        minQuality_ = BITRATE_TABLE[i].minQuality;
        dcShift_ = BITRATE_TABLE[i].dcShift;
        double t = (double)BITRATE_TABLE[i].target / (60.0 * 8.0) * 1048576.0;
        targetMin_ = (int)(t * 0.9);
        targetMax_ = (int)(t * 0.995);
        break;
    }

    planeW_[0] = width; planeH_[0] = height;
    planeW_[1] = width / 2; planeH_[1] = height;
    planeW_[2] = width / 2; planeH_[2] = height;
    planeW_[3] = width; planeH_[3] = height;

    for (int p = 0; p < 4; p++) {
        int s = planeW_[p];
        align_up(s, 8);
        planeStride_[p] = s;
        size_t n = (size_t)s * alignedHeight_;
        planeMem_[p].assign(n, 0);
        if (p == 1 || p == 2) std::fill(planeMem_[p].begin(), planeMem_[p].end(), 128);
        if (p == 3) std::fill(planeMem_[p].begin(), planeMem_[p].end(), 255);
        coeffMeta_[p].data.assign(n / 64 * 64, 0); // one int16 block per 8x8
    }

    slices_.resize((size_t)sliceCount_);
    reset_streams();
    set_quality(80);
    return ERR_OK;
}

void Codec::reset_streams()
{
    for (auto& s : slices_) { s.dc.clear(); s.ac.clear(); }
    spans_.clear();
    payloadCopied_ = true;
    previewLen_ = 0;
}

void Codec::compute_tables()
{
    qualityIndex_ = quality_index_for(quality_);
    quality_ = quality_value_for_index(qualityIndex_);
    int scalar = QUALITY[qualityIndex_];
    for (int k = 0; k < 64; k++)
        qualityScalar_[k] = (k == 0) ? 16 : (int)DEFAULT_QUANT_MATRIX[k] * scalar;
    compute_dequant_table(qualityScalar_, dq_);
}

void Codec::set_quality(int q)
{
    if (q > MAXQ) q = MAXQ;
    if (q < minQuality_) q = minQuality_;
    if (q < 0) q = 0;
    quality_ = q;
    compute_tables();
}

void Codec::adjust_bitrate(int frameBytes)
{
    if (!frameBytes || !targetMin_ || !targetMax_) return;
    int q = quality_;
    if (frameBytes < targetMin_) {
        if (q < minQuality_) set_quality(minQuality_);
        else if (q < 76) set_quality(q + 4);
        else if (q < 92) set_quality(q + 2);
        else if (q < 99) set_quality(q + 1);
    } else if (frameBytes > targetMax_) {
        if (q > 92) set_quality(q - 1);
        else if (q > minQuality_) set_quality(q - 2);
        else set_quality(minQuality_);
    }
}

void Codec::set_encoding_parameters(int frameMin, int frameMax, int minQuality, int dcShift)
{
    targetMin_ = frameMin;
    targetMax_ = frameMax;
    minQuality_ = minQuality;
    dcShift_ = dcShift;
}

// ---------------------------------------------------------------------------
// Stage 2: block transform
// ---------------------------------------------------------------------------

Err Codec::transform_encode_slice(int sliceIndex, int planeIndex)
{
    const int stride = planeStride_[planeIndex];
    const int blocksPerRow = blocks_x(planeIndex);
    const uint16_t* base = planeMem_[planeIndex].data() + (size_t)sliceIndex * SLICE_HEIGHT * stride;
    int16_t* out = coeffMeta_[planeIndex].data.data() + coeff_slice_offset(sliceIndex, planeIndex);
    const int addVal = (planeIndex == 0 || planeIndex == 3) ? -128 : 0;

    float block[64], freq[64];
    for (int by = 0; by < SLICE_HEIGHT; by += 8) {
        for (int bx = 0; bx < blocksPerRow; bx++) {
            const uint16_t* src = base + (size_t)by * stride + bx * 8;
            for (int y = 0; y < 8; y++)
                for (int x = 0; x < 8; x++)
                    block[y * 8 + x] = (float)((int)src[(size_t)y * stride + x] + addVal);
            fdct8x8(block, 8, freq);
            quantize_block(freq, dq_, dcShift_, out);
            out += 64;
        }
    }
    return ERR_OK;
}

Err Codec::transform_encode()
{
    for (int s = 0; s < sliceCount_; s++)
        for (int p = 0; p < planes_; p++)
            transform_encode_slice(s, p);
    return ERR_OK;
}

Err Codec::transform_decode_slice(int sliceIndex, int planeIndex)
{
    const int stride = planeStride_[planeIndex];
    const int blocksPerRow = blocks_x(planeIndex);
    uint16_t* base = planeMem_[planeIndex].data() + (size_t)sliceIndex * SLICE_HEIGHT * stride;
    const int16_t* in = coeffMeta_[planeIndex].data.data() + coeff_slice_offset(sliceIndex, planeIndex);
    const int addVal = (planeIndex == 0 || planeIndex == 3) ? 128 : 0;
    const int nBlocks = blocksPerRow * (SLICE_HEIGHT / 8);

    float freq[64], pixels[64];
    for (int b = 0; b < nBlocks; b++) {
        const int by = (b / blocksPerRow) * 8;
        const int bx = (b % blocksPerRow) * 8;
        dequantize_block(in, dq_, dcShift_, freq);
        idct8x8(freq, 8, pixels);
        uint16_t* dst = base + (size_t)by * stride + bx;
        for (int y = 0; y < 8; y++) {
            for (int x = 0; x < 8; x++) {
                int v = (int)round_away_f(pixels[y * 8 + x] + (float)addVal);
                if (v < 0) v = 0;
                if (tenBit_) { if (v > 65535) v = 65535; }
                else { if (v > 255) v = 255; }
                dst[(size_t)y * stride + x] = (uint16_t)v;
            }
        }
        in += 64;
    }
    return ERR_OK;
}

Err Codec::transform_decode()
{
    for (int s = 0; s < sliceCount_; s++)
        for (int p = 0; p < planes_; p++)
            transform_decode_slice(s, p);
    return ERR_OK;
}

// ---------------------------------------------------------------------------
// Stage 3: entropy coding
// ---------------------------------------------------------------------------

Err Codec::entropy_encode_plane(int sliceIndex, int planeIndex)
{
    SliceStreams& s = slices_[sliceIndex];
    const size_t dcStart = s.dc.size();
    const size_t acStart = s.ac.size();
    const size_t dcSlack = (size_t)planeStride_[planeIndex] * SLICE_HEIGHT * 4 + 64;
    const size_t acSlack = (size_t)planeStride_[planeIndex] * SLICE_HEIGHT * 8 + 64;
    s.dc.resize(dcStart + dcSlack);
    s.ac.resize(acStart + acSlack);

    BitWriter dcw, acw;
    dcw.reset(s.dc.data() + dcStart, dcSlack);
    acw.reset(s.ac.data() + acStart, acSlack);

    const int16_t* in = coeffMeta_[planeIndex].data.data() +
                        coeff_slice_offset(sliceIndex, planeIndex);
    const int nBlocks = blocks_per_slice(planeIndex);

    int32_t dcPred = 0;
    uint32_t numZeros = 0;
    for (int b = 0; b < nBlocks; b++) {
        const int16_t* c = in + (size_t)b * 64;
        dcw.put_dc_delta((int32_t)c[0] - dcPred);
        dcPred = c[0];
        // Coefficient 0 travels in the DC stream; AC counts it as a zero.
        for (int k = 0; k < 64; k++) {
            int16_t v = (k == 0) ? 0 : c[k];
            if (v == 0) { numZeros++; continue; }
            if (numZeros) { acw.put_zero_run(numZeros); numZeros = 0; }
            acw.put_value(BitWriter::to_sign_magnitude_plus_one(v));
        }
    }
    if (numZeros) acw.put_zero_run(numZeros);

    acw.finish();
    dcw.finish();

    bool over = dcw.overflowed() || acw.overflowed();
    s.dc.resize(dcStart + dcw.bytes());
    s.ac.resize(acStart + acw.bytes());
    return over ? ERR_BUFFER_OVERFLOW : ERR_OK;
}

Err Codec::entropy_encode()
{
    reset_streams();
    for (int s = 0; s < sliceCount_; s++)
        for (int p = 0; p < planes_; p++) {
            Err e = entropy_encode_plane(s, p);
            if (e) return e;
        }
    return ERR_OK;
}

Err Codec::entropy_decode_plane(int sliceIndex, int planeIndex, BitReader& dcr, BitReader& acr)
{
    int16_t* out = coeffMeta_[planeIndex].data.data() +
                   coeff_slice_offset(sliceIndex, planeIndex);
    const int nBlocks = blocks_per_slice(planeIndex);

    int termsToDecode = 0;
    int32_t dcPred = 0;
    for (int b = 0; b < nBlocks; b++) {
        int16_t* c = out + (size_t)b * 64;
        for (int k = 0; k < 64; k++) c[k] = 0;

        while (termsToDecode < 64) {
            BitReader::AcSym sym = acr.get_ac_symbol();
            if (sym.is_value) {
                c[termsToDecode] = (int16_t)sym.coef;
                termsToDecode++;
            } else {
                termsToDecode += sym.zeros;
            }
        }
        termsToDecode -= 64;

        dcPred += dcr.get_dc_delta();
        c[0] = (int16_t)dcPred;
    }

    dcr.align_plane();
    acr.align_plane();
    return ERR_OK;
}

Err Codec::entropy_decode()
{
    for (int i = 0; i < sliceCount_; i++) {
        SliceStreams& s = slices_[i];
        BitReader dcr, acr;
        dcr.reset(s.dc.data(), s.dc.size());
        acr.reset(s.ac.data(), s.ac.size());
        for (int p = 0; p < planes_; p++) {
            Err e = entropy_decode_plane(i, p, dcr, acr);
            if (e) return e;
        }
    }
    return ERR_OK;
}

// ---------------------------------------------------------------------------
// Whole frame convenience
// ---------------------------------------------------------------------------

Err Codec::encode_frame(int interlaced)
{
    (void)interlaced;
    Err e = transform_encode();
    if (e) return e;
    return entropy_encode();
}

Err Codec::decode_frame(int interlaced)
{
    (void)interlaced;
    Err e = entropy_decode();
    if (e) return e;
    return transform_decode();
}

Err Codec::decode_preview(std::vector<uint8_t>& out, int& outStride, int& outW, int& outH)
{
    outW = planeStride_[0] >> 3;
    outH = height_ >> 3;
    outStride = outW;
    out.assign((size_t)outStride * outH, 0);
    if (outW <= 0 || outH <= 0) return ERR_INVALID_PARAMETERS;

    for (int i = 0; i < sliceCount_; i++) {
        SliceStreams& s = slices_[i];
        BitReader dcr;
        dcr.reset(s.dc.data(), s.dc.size());
        for (int p = 0; p < planes_; p++) {
            int width = planeStride_[p] >> 3;
            int rows = SLICE_HEIGHT >> 3;
            int32_t dcPred = 0;
            for (int y = 0; y < rows; y++) {
                for (int x = 0; x < width; x++) {
                    int32_t dc = dcr.get_dc_delta();
                    if (dcShift_) dc <<= dcShift_;
                    dcPred += dc;
                    int v = (int)(((dcPred + 4) >> 3) + 128);
                    if (v < 0) v = 0;
                    if (v > 255) v = 255;
                    if (p == 0) {
                        size_t oy = (size_t)(i * rows + y) * outStride + x;
                        if (oy < out.size()) out[oy] = (uint8_t)v;
                    }
                }
            }
            dcr.align_plane();
        }
    }
    return ERR_OK;
}

// ---------------------------------------------------------------------------
// Container
// ---------------------------------------------------------------------------

size_t Codec::preview_length() const
{
    if (previewLen_) return previewLen_;
    size_t len = (dcShift_ > 0) ? 5 : 3;
    if (payloadCopied_) {
        for (int i = 0; i < sliceCount_; i++) len += 4 + slices_[i].dc.size();
    } else {
        for (int i = 0; i < sliceCount_; i++) len += 4 + spans_[i].dcLen;
    }
    return len;
}

int Codec::write_header(uint8_t* dst) const
{
    uint8_t* b = dst;
    if (dcShift_ > 0) {
        *b++ = CODEC_FORMAT_EXTENDED;
        *b++ = (uint8_t)dcShift_;
        *b++ = CODEC_FORMAT_PROGRESSIVE;
        *b++ = (uint8_t)quality_;
        *b++ = (uint8_t)sliceCount_;
    } else {
        *b++ = CODEC_FORMAT_PROGRESSIVE;
        *b++ = (uint8_t)quality_;
        *b++ = (uint8_t)sliceCount_;
    }
    return (int)(b - dst);
}

size_t Codec::save(uint8_t* dst, size_t cap)
{
    size_t total = preview_length();
    for (int i = 0; i < sliceCount_; i++) total += 4 + slices_[i].ac.size();
    if (total > cap) return 0;

    uint8_t* b = dst + write_header(dst);
    for (int i = 0; i < sliceCount_; i++) {
        uint32_t n = (uint32_t)slices_[i].dc.size();
        memcpy(b, &n, 4); b += 4;
        if (n) memcpy(b, slices_[i].dc.data(), n);
        b += n;
    }
    for (int i = 0; i < sliceCount_; i++) {
        uint32_t n = (uint32_t)slices_[i].ac.size();
        memcpy(b, &n, 4); b += 4;
        if (n) memcpy(b, slices_[i].ac.data(), n);
        b += n;
    }
    size_t len = (size_t)(b - dst);
    adjust_bitrate((int)len);
    return len;
}

Err Codec::load(const uint8_t* data, size_t len, bool copyPayload)
{
    if (!data || len < 2) return ERR_INVALID_PARAMETERS;
    const uint8_t* b = data;
    const uint8_t* end = data + len;
    int dcshift = 0;

    if (b[0] == CODEC_FORMAT_EXTENDED) {
        if (len < 5) return ERR_BUFFER_OVERFLOW;
        dcshift = b[1];
        b += 2;
    } else if (b[0] != CODEC_FORMAT_PROGRESSIVE && b[0] != CODEC_FORMAT_INTERLACED) {
        return ERR_INVALID_CODEC_FORMAT;
    }
    if (b + 3 > end) return ERR_BUFFER_OVERFLOW;
    int qualityByte = b[1];
    int sliceCount = b[2];
    if (sliceCount == 14 && sliceCount_ == 270) sliceCount = 270; // 8K
    if (sliceCount != sliceCount_) return ERR_INVALID_SLICE_COUNT;
    b += 3;

    quality_ = qualityByte;
    compute_tables();
    dcShift_ = dcshift;

    slices_.resize((size_t)sliceCount_);
    spans_.assign((size_t)sliceCount_, SliceSpan{0, 0, 0, 0});
    payloadCopied_ = copyPayload;
    previewLen_ = 0;

    // The two sections are walked the same way; only the destination differs.
    // A preview-only frame stops after the DC section, which leaves every
    // slice's AC span empty.
    for (int section = 0; section < 2; section++) {
        const bool ac = section != 0;
        if (ac && b >= end) break;
        for (int i = 0; i < sliceCount_; i++) {
            if (b + 4 > end) return ERR_BUFFER_OVERFLOW;
            uint32_t n; memcpy(&n, b, 4); b += 4;
            if (b + n > end) return ERR_BUFFER_OVERFLOW;
            SliceSpan& sp = spans_[(size_t)i];
            (ac ? sp.acOff : sp.dcOff) = (uint32_t)(b - data);
            (ac ? sp.acLen : sp.dcLen) = n;
            if (copyPayload) {
                std::vector<uint8_t>& dst = ac ? slices_[i].ac : slices_[i].dc;
                dst.assign(b, b + n);
            }
            b += n;
        }
    }
    if (copyPayload)
        for (int i = 0; i < sliceCount_; i++)
            if (!spans_[(size_t)i].acLen) slices_[i].ac.clear();
    return ERR_OK;
}

} // namespace vmx
