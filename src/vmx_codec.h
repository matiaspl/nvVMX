#pragma once
#include "vmx_internal.h"
#include "vmx_color.h"

#include <memory>
#include <vector>

namespace vmx {

struct SliceStreams {
    std::vector<uint8_t> dc;
    std::vector<uint8_t> ac;
};

// Where a slice's two streams sit inside the packet the caller handed to
// load(). The GPU decoder uploads the packet as it stands and decodes from
// these offsets, so the payload is never copied on the host.
struct SliceSpan {
    uint32_t dcOff, dcLen;
    uint32_t acOff, acLen;
};

// Quantised coefficient block in zig-zag order, DC first.
struct BlockCoeffs {
    int16_t c[64];
};

// One configured codec instance: dimensions, profile, quality, planar frame
// buffers, coefficient staging and per-slice bitstreams.
//
// The pipeline is split into four stages so that any of them can run on the
// GPU while the others stay on the host:
//
//   1. colour conversion   packed <-> planar          (convert_*)
//   2. block transform     DCT+quant / dequant+IDCT    (transform_encode/decode)
//   3. entropy coding      coefficients <-> bitstream  (entropy_encode/decode)
//   4. packing             planar -> packed output     (pack_*)
//
// Stages 1-2 and 4 are embarrassingly parallel; stage 3 is serial per
// (slice, plane) stream but there are up to 4 * sliceCount of them.
class Codec {
public:
    Codec(int width, int height, int profile, int colorSpace, int planes);
    ~Codec();

    Err  configure(int width, int height, int profile, int colorSpace, int planes);
    bool valid() const { return width_ > 0; }

    void set_quality(int q);
    int  quality() const { return quality_; }
    int  dc_shift() const { return dcShift_; }
    int  profile() const { return profile_; }
    int  min_quality() const { return minQuality_; }
    int  plane_count() const { return planes_; }
    int  width() const { return width_; }
    int  height() const { return height_; }
    int  slice_count() const { return sliceCount_; }
    int  aligned_height() const { return alignedHeight_; }
    int  color_space() const { return colorSpace_; }
    int  ten_bit() const { return tenBit_; }
    void set_ten_bit(int v) { tenBit_ = v; }

    int  target_bytes_min() const { return targetMin_; }
    int  target_bytes_max() const { return targetMax_; }
    void adjust_bitrate(int frameBytes);
    void set_encoding_parameters(int frameMin, int frameMax, int minQuality, int dcShift);

    Plane16 plane(int p) { return Plane16{ planeMem_[p].data(), planeStride_[p] }; }
    int plane_width(int p) const { return planeW_[p]; }
    int plane_height(int p) const { return planeH_[p]; }
    int plane_stride(int p) const { return planeStride_[p]; }
    int plane_samples(int p) const { return planeStride_[p] * alignedHeight_; }
    uint16_t* plane_data(int p) { return planeMem_[p].data(); }
    const uint16_t* plane_data(int p) const { return planeMem_[p].data(); }

    // Stage 2: fill coeffs() from plane() (or the reverse).
    Err  transform_encode();
    Err  transform_decode();

    // Stage 3: coefficients <-> per-slice bitstreams.
    Err  entropy_encode();
    Err  entropy_decode();

    // Whole-frame convenience paths (CPU reference pipeline).
    Err  encode_frame(int interlaced);
    Err  decode_frame(int interlaced);
    Err  decode_preview(std::vector<uint8_t>& out, int& outStride, int& outW, int& outH);

    // Coefficient staging area: sliceCount * planes * blocksPerSlice blocks.
    // Layout is [slice][plane][block] with block index = by * blocks_x + bx.
    int16_t* coeffs(int plane) { return coeffMeta_[plane].data.data(); }
    const int16_t* coeffs(int plane) const { return coeffMeta_[plane].data.data(); }
    size_t coeff_count(int plane) const { return coeffMeta_[plane].data.size(); }
    // Offset of a slice's first block within coeffs(plane).
    size_t coeff_slice_offset(int slice, int plane) const {
        return (size_t)slice * blocks_per_slice(plane) * 64;
    }
    int blocks_per_slice(int p) const { return blocks_x(p) * (SLICE_HEIGHT / 8); }

    int write_header(uint8_t* dst) const;
    size_t save(uint8_t* dst, size_t cap);
    size_t preview_length() const;
    // The GPU encoder assembles the packet on the device and never fills
    // slices(), so it reports the preview prefix its packing kernel measured.
    void set_preview_length(size_t n) { previewLen_ = n; }
    // Parses the container. With copyPayload the per-slice bitstreams are
    // copied into slices() for the host decoder; without it only spans() is
    // filled and the payload stays in the caller's buffer, which is what the
    // GPU decoder wants. Either way the header's quality and dcShift are
    // applied and the quantisation tables rebuilt.
    Err    load(const uint8_t* data, size_t len, bool copyPayload = true);

    // Drops the previous frame's bitstreams. Called before an encode fills
    // them, on the host or from the GPU backend.
    void reset_streams();

    std::vector<SliceStreams>& slices() { return slices_; }
    const std::vector<SliceStreams>& slices() const { return slices_; }
    const std::vector<SliceSpan>& spans() const { return spans_; }

    int blocks_x(int p) const { return planeStride_[p] >> 3; }

    const uint16_t* dequant() const { return dq_; }
    int dc_shift_value() const { return dcShift_; }

private:
    struct PlaneCoeffs { std::vector<int16_t> data; };

    void free_buffers();
    void compute_tables();

    Err transform_encode_slice(int sliceIndex, int plane);
    Err transform_decode_slice(int sliceIndex, int plane);
    Err entropy_encode_plane(int sliceIndex, int plane);
    Err entropy_decode_plane(int sliceIndex, int plane, BitReader& dcr, BitReader& acr);

    int width_ = 0, height_ = 0, alignedHeight_ = 0, sliceCount_ = 0;
    int profile_ = 0, colorSpace_ = 0, planes_ = 3, tenBit_ = 0;
    int quality_ = 80, qualityIndex_ = 0, dcShift_ = 0, minQuality_ = 80;
    int targetMin_ = 0, targetMax_ = 0;
    int planeW_[4] = {0, 0, 0, 0};
    int planeH_[4] = {0, 0, 0, 0};
    int planeStride_[4] = {0, 0, 0, 0};

    std::vector<uint16_t> planeMem_[4];
    PlaneCoeffs coeffMeta_[4];
    std::vector<SliceStreams> slices_;
    std::vector<SliceSpan> spans_;
    // Which of the two holds the current frame's stream lengths: slices_ after
    // an encode or a copying load, spans_ after a load that kept the payload
    // where it was.
    bool payloadCopied_ = true;
    size_t previewLen_ = 0;     // nonzero: measured by the device packer
    uint16_t dq_[64] = {0};
    int      qualityScalar_[64];
};

int quality_index_for(int quality);
int quality_value_for_index(int index);

} // namespace vmx
