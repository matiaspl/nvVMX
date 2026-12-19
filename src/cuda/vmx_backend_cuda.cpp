/*
 * CUDA backend: owns the device-side planes, coefficient staging and entropy
 * arenas, and drives the kernels for each stage.
 *
 * Everything a frame needs while it is being coded lives in a Slot: its own
 * stream, planes, coefficients, entropy arena, staging and the pinned host
 * buffers its results come back through. The synchronous entry points work in slot 0 and wait at the end of
 * every call. The pipelined ones -- encode_submit / encode_retrieve and their
 * decode counterparts -- give each frame the next slot in a ring, so the host
 * can queue the next frame while the device is still working on the last.
 */
#include "vmx_cuda_backend.h"
#include "cuda/vmx_cuda_common.h"
#include "nvvmx.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace vmx {

// cuda/vmx_cuda_common.h repeats this for the device translation units, which
// do not include vmx_internal.h. This is the only place both are visible.
static_assert(cuda::MAX_PLANES == MAX_PLANES, "plane limit out of step");

namespace {

#define CUDA_CHECK(expr)                                                       \
    do {                                                                       \
        cudaError_t err__ = (expr);                                             \
        if (err__ != cudaSuccess) {                                             \
            fprintf(stderr, "nvvmx: %s failed: %s\n", #expr,                   \
                    cudaGetErrorString(err__));                                 \
            return ERR_CUDA;                                                    \
        }                                                                       \
    } while (0)

void color_constants(int colorSpace, int height, int out[9])
{
    bool bt601 = (colorSpace == COLORSPACE_BT601) ||
                 (colorSpace == COLORSPACE_UNDEFINED && height < 720);
    const ShortRGB* t = bt601 ? RGB_YUV_601 : RGB_YUV_709;
    out[0] = t[0].R; out[1] = t[0].G; out[2] = t[0].B;
    out[3] = t[1].R; out[4] = t[1].G; out[5] = t[1].B;
    out[6] = t[2].R; out[7] = t[2].G; out[8] = t[2].B;
}

void yuv_table(int colorSpace, int height, int out[5])
{
    bool bt601 = (colorSpace == COLORSPACE_BT601) ||
                 (colorSpace == COLORSPACE_UNDEFINED && height < 720);
    const short* t = bt601 ? YUV_RGB_601 : YUV_RGB_709;
    for (int i = 0; i < 5; i++) out[i] = t[i];
}

} // namespace

class CudaBackendImpl : public CudaBackend {
public:
    CudaBackendImpl(int width, int height, int planes)
        : width_(width), height_(height), planes_(planes) {}

    ~CudaBackendImpl() override
    {
        for (Slot& s : slots_) free_slot(s);
    }

    Err init(Codec& c)
    {
        // basis + zigzag tables
        float basis[64];
        for (int u = 0; u < 8; u++) {
            double cu = (u == 0) ? 0.70710678118654752440 : 1.0;
            for (int x = 0; x < 8; x++)
                basis[u * 8 + x] = (float)(0.5 * cu * cos((2.0 * x + 1.0) * u * M_PI / 16.0));
        }
        cuda::set_basis(basis);
        cuda::set_zigzag(ZIGZAG);

        slices_ = c.slice_count();
        for (int p = 0; p < 4; p++) {
            blocksPerSlice_[p] = c.blocks_per_slice(p);
            planeStride_[p] = (p < planes_) ? c.plane_stride(p) : 0;
            planeSamples_[p] = (p < planes_) ? (size_t)c.plane_stride(p) * c.aligned_height() : 0;
            coeffBlocks_[p] = (size_t)blocksPerSlice_[p] * slices_;
        }
        streams_ = slices_ * planes_;

        // Entropy arena layout. The segment caps come from the bitstream: no
        // VMX1 codeword runs past 33 bits, a DC stream holds one delta per
        // block, and an AC stream holds at most one codeword per coefficient
        // -- a zero run stands for the positions it covers, so it cannot push
        // the count past that, and an all-nonzero plane is the worst case at
        // 33 bits each. A stream that would exceed its segment is reported
        // through lengths[2] rather than overrunning it.
        segOff_.assign((size_t)streams_ * 2, 0);
        size_t dcBytes = 0, acBytes = 0;
        for (int s = 0; s < slices_; s++)
            for (int p = 0; p < planes_; p++) {
                segOff_[(size_t)(s * planes_ + p) * 2] = dcBytes;
                dcBytes += dc_cap(blocksPerSlice_[p]);
            }
        for (int s = 0; s < slices_; s++)
            for (int p = 0; p < planes_; p++) {
                segOff_[(size_t)(s * planes_ + p) * 2 + 1] = acBytes;
                acBytes += ac_cap(blocksPerSlice_[p]);
            }
        arenaDc_ = dcBytes;
        arenaAc_ = acBytes;

        baseStagingCap_ = (size_t)width_ * height_ * 16 + 4096;
        packetCap_ = (size_t)width_ * height_ * 4 + 4096;

        offsets_.resize(streams_);
        lengths_.resize((size_t)streams_ * 4);
        decodeHost_.resize((size_t)slices_);

        slots_.resize(1);
        if (Err e = alloc_slot(c, slots_[0])) return e;
        cur_ = &slots_[0];
        return ERR_OK;
    }

    // ---- conversions -----------------------------------------------------

    Err convert_bgra_to_planar(Codec& c, const uint8_t* src, int stride, bool alpha) override
    {
        return uploadAndConvert(c, src, [&](cuda::PlanarYUV dst) {
            Slot& s = *cur_;
            color_constants(c.color_space(), c.height(), s.hColor);
            cudaMemcpyAsync(s.color, s.hColor, 9 * sizeof(int), cudaMemcpyHostToDevice, s.stream);
            cuda::launch_bgra_to_planar(in_, stride, dst, c.width(), c.height(),
                                        alpha ? 1 : 0, s.color, s.stream);
        }, (size_t)stride * c.height());
    }

    Err convert_uyvy_to_planar(Codec& c, const uint8_t* src, int stride, bool alpha) override
    {
        size_t bytes = (size_t)stride * c.height();
        if (alpha) bytes += (size_t)(stride / 2) * c.height();
        return uploadAndConvert(c, src, [&](cuda::PlanarYUV dst) {
            Slot& s = *cur_;
            cuda::launch_uyvy_to_planar(in_, stride, dst, c.width(), c.height(), s.stream);
            if (alpha) {
                const uint8_t* srcA = in_ + (size_t)stride * c.height();
                cuda::launch_planar_copy_u8(srcA, stride / 2, dst.a, dst.aStride,
                                            c.width(), c.height(), s.stream);
            }
        }, bytes);
    }

    Err convert_yuy2_to_planar(Codec& c, const uint8_t* src, int stride) override
    {
        return uploadAndConvert(c, src, [&](cuda::PlanarYUV dst) {
            Slot& s = *cur_;
            cuda::launch_yuy2_to_planar(in_, stride, dst, c.width(), c.height(), s.stream);
        }, (size_t)stride * c.height());
    }

    Err convert_nv12_to_planar(Codec& c, const uint8_t* srcY, int strideY,
                               const uint8_t* srcUV, int strideUV) override
    {
        Slot& s = *cur_;
        const uint8_t *y = srcY, *uv = srcUV;
        if (!deviceInput_) {
            const size_t yBytes = (size_t)strideY * c.height();
            const size_t uvBytes = (size_t)strideUV * ((c.height() + 1) / 2);
            if (yBytes + uvBytes > s.stagingCap) return ERR_BUFFER_OVERFLOW;
            if (Err e = stage(s, s.staging, srcY, yBytes)) return e;
            if (Err e = stage(s, s.staging + yBytes, srcUV, uvBytes)) return e;
            y = s.staging; uv = s.staging + yBytes;
        }
        cuda::PlanarYUV dst = target(c);
        cuda::launch_nv12_to_planar(y, strideY, uv, strideUV, dst,
                                    c.width(), c.height(), s.stream);
        return ERR_OK;
    }

    Err convert_yv12_to_planar(Codec& c, const uint8_t* srcY, int strideY,
                               const uint8_t* srcU, int strideU,
                               const uint8_t* srcV, int strideV) override
    {
        Slot& s = *cur_;
        cuda::PlanarYUV dst = target(c);
        const uint8_t *y = srcY, *u = srcU, *v = srcV;
        int yPitch = strideY, cPitch = strideU;
        if (!deviceInput_) {
            const size_t yBytes = (size_t)strideY * c.height();
            const size_t cBytes = (size_t)strideU * ((c.height() + 1) / 2);
            if (yBytes + 2 * cBytes > s.stagingCap) return ERR_BUFFER_OVERFLOW;
            if (Err e = stage(s, s.staging, srcY, yBytes)) return e;
            if (Err e = stage(s, s.staging + yBytes, srcU, cBytes)) return e;
            if (Err e = stage(s, s.staging + yBytes + cBytes, srcV, cBytes)) return e;
            y = s.staging; u = s.staging + yBytes; v = s.staging + yBytes + cBytes;
        } else if (strideU != strideV) {
            // The two chroma planes are read with one pitch.
            return ERR_INVALID_PARAMETERS;
        }
        cuda::launch_planar_copy_u8(y, yPitch, dst.y, dst.yStride, c.width(),
                                    c.height(), s.stream);
        cuda::launch_uv420_to_planar(u, v, cPitch, dst.u, dst.v, dst.uvStride,
                                     c.width(), c.height(), s.stream);
        return ERR_OK;
    }

    Err convert_p216_to_planar(Codec& c, const uint8_t* srcY, int strideY,
                               const uint8_t* srcUV, int strideUV, bool alpha,
                               const uint8_t* srcA) override
    {
        Slot& s = *cur_;
        const uint8_t *y = srcY, *uv = srcUV, *a = alpha ? srcA : nullptr;
        if (!deviceInput_) {
            const size_t yBytes = (size_t)strideY * c.height();
            const size_t uvBytes = (size_t)strideUV * c.height();
            const size_t total = yBytes + uvBytes + (alpha && srcA ? yBytes : 0);
            if (total > s.stagingCap) return ERR_BUFFER_OVERFLOW;
            if (Err e = stage(s, s.staging, srcY, yBytes)) return e;
            if (Err e = stage(s, s.staging + yBytes, srcUV, uvBytes)) return e;
            y = s.staging; uv = s.staging + yBytes; a = nullptr;
            if (alpha && srcA) {
                if (Err e = stage(s, s.staging + yBytes + uvBytes, srcA, yBytes)) return e;
                a = s.staging + yBytes + uvBytes;
            }
        }
        cuda::PlanarYUV dst = target(c);
        cuda::launch_p216_to_planar((const uint16_t*)y, strideY / 2,
                                    (const uint16_t*)uv, strideUV / 2,
                                    (const uint16_t*)a, dst, c.width(), c.height(), s.stream);
        return ERR_OK;
    }

    // ---- transform + entropy --------------------------------------------

    Err transform_encode(Codec& c) override
    {
        if (Err e = busy_guard()) return e;
        if (Err e = runTransformEncode(c)) return e;
        return runEntropyEncode(c);
    }

    Err encode_packet(Codec& c, uint8_t* dst, int capacity, int* bytes) override
    {
        if (Err e = busy_guard()) return e;
        Slot& s = *cur_;
        if (Err e = runTransformEncode(c)) return e;
        if (Err e = runEntropyPacket(c, dst, (size_t)capacity)) return e;
        CUDA_CHECK(cudaMemcpyAsync(s.hResult, s.lens + streams_ * 4, 2 * sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, s.stream));
        CUDA_CHECK(cudaStreamSynchronize(s.stream));
        if (!s.hResult[0]) return ERR_BUFFER_OVERFLOW;
        *bytes = (int)s.hResult[0];
        c.set_preview_length(s.hResult[1]);
        c.adjust_bitrate(*bytes);
        return ERR_OK;
    }

    Err transform_decode(Codec& c) override
    {
        if (Err e = busy_guard()) return e;
        if (Err e = runEntropyDecode(c)) return e;
        return runTransformDecode(c);
    }

    Err finish_decode(Codec& c, uint8_t* dst, int stride, int format, bool device) override
    {
        if (Err e = busy_guard()) return e;
        Slot& s = *cur_;
        size_t outBytes = 0;
        if (Err e = runOutput(c, device ? dst : s.staging, stride, format, &outBytes)) return e;
        if (Err e = checkLaunch()) return e;
        if (!device)
            CUDA_CHECK(cudaMemcpyAsync(dst, s.staging, outBytes, cudaMemcpyDeviceToHost,
                                       s.stream));
        CUDA_CHECK(cudaStreamSynchronize(s.stream));
        return ERR_OK;
    }

    Err upload_planes(Codec& c) override
    {
        if (Err e = busy_guard()) return e;
        if (Err e = runUploadPlanes(c)) return e;
        CUDA_CHECK(cudaStreamSynchronize(cur_->stream));
        return ERR_OK;
    }

    Err download_planes(Codec& c) override
    {
        if (Err e = busy_guard()) return e;
        Slot& s = *cur_;
        for (int p = 0; p < c.plane_count(); p++)
            CUDA_CHECK(cudaMemcpyAsync(c.plane_data(p), s.plane[p],
                                       (size_t)c.plane_samples(p) * sizeof(uint16_t),
                                       cudaMemcpyDeviceToHost, s.stream));
        CUDA_CHECK(cudaStreamSynchronize(s.stream));
        return ERR_OK;
    }

    Err upload_planes_native(Codec& c, int bytesPerSample, const uint8_t* const* data,
                             const int* stride) override
    {
        if (Err e = busy_guard()) return e;
        return runUploadPlanesNative(c, bytesPerSample, data, stride);
    }

    Err download_planes_native(Codec& c, int bytesPerSample, uint8_t* const* data,
                               const int* stride, int clampTo, bool device) override
    {
        if (Err e = busy_guard()) return e;
        Slot& s = *cur_;
        const bool clamp = clampTo > 0 && clampTo < 65535;
        if (device) {
            // Straight into the caller's CUDA memory: one kernel a plane, or a
            // device-to-device copy where there is nothing to change.
            for (int p = 0; p < c.plane_count(); p++) {
                if (!data[p]) continue;
                const size_t w = (size_t)c.plane_width(p), h = (size_t)c.plane_height(p);
                if (bytesPerSample == 2 && !clamp) {
                    CUDA_CHECK(cudaMemcpy2DAsync(data[p], (size_t)stride[p], s.plane[p],
                                                 (size_t)planeStride_[p] * 2, w * 2, h,
                                                 cudaMemcpyDeviceToDevice, s.stream));
                    continue;
                }
                narrowPlaneTo(s, p, bytesPerSample, data[p], stride[p], (int)w, (int)h,
                              clamp ? clampTo : 0);
                if (Err e = checkLaunch()) return e;
            }
            CUDA_CHECK(cudaStreamSynchronize(s.stream));
            return ERR_OK;
        }
        size_t off = 0;
        for (int p = 0; p < c.plane_count(); p++) {
            if (!data[p]) continue;
            const size_t w = (size_t)c.plane_width(p), h = (size_t)c.plane_height(p);
            if (bytesPerSample == 2 && !clamp) {
                // Nothing to change per sample: copy the image out of the
                // padded plane directly.
                CUDA_CHECK(cudaMemcpy2DAsync(data[p], (size_t)stride[p], s.plane[p],
                                             (size_t)planeStride_[p] * 2, w * 2, h,
                                             cudaMemcpyDeviceToHost, s.stream));
                continue;
            }
            const size_t rowBytes = w * (size_t)bytesPerSample;
            if (off + rowBytes * h > s.stagingCap) return ERR_BUFFER_OVERFLOW;
            narrowPlane(s, p, bytesPerSample, off, (int)w, (int)h, clampTo);
            if (Err e = checkLaunch()) return e;
            CUDA_CHECK(cudaMemcpy2DAsync(data[p], (size_t)stride[p], s.staging + off,
                                         rowBytes, rowBytes, h, cudaMemcpyDeviceToHost,
                                         s.stream));
            off += rowBytes * h;
        }
        CUDA_CHECK(cudaStreamSynchronize(s.stream));
        return ERR_OK;
    }

    Err download_state(Codec& c) override
    {
        if (Err e = busy_guard()) return e;
        Slot& s = *cur_;
        for (int p = 0; p < c.plane_count(); p++) {
            CUDA_CHECK(cudaMemcpyAsync(c.plane_data(p), s.plane[p],
                                       (size_t)c.plane_samples(p) * sizeof(uint16_t),
                                       cudaMemcpyDeviceToHost, s.stream));
            CUDA_CHECK(cudaMemcpyAsync(c.coeffs(p), s.coeff[p],
                                       c.coeff_count(p) * sizeof(int16_t),
                                       cudaMemcpyDeviceToHost, s.stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(s.stream));
        return ERR_OK;
    }

    // ---- pipelined path --------------------------------------------------

    int queue_depth() const override { return (int)slots_.size(); }
    int in_flight() const override { return inFlight_; }

    Err set_queue_depth(Codec& c, int depth) override
    {
        if (depth < 1 || depth > 16) return ERR_INVALID_PARAMETERS;
        if (inFlight_) return ERR_QUEUE_FULL;
        if (depth == (int)slots_.size()) return ERR_OK;
        if (depth < (int)slots_.size()) {
            for (size_t i = (size_t)depth; i < slots_.size(); i++) free_slot(slots_[i]);
            slots_.resize((size_t)depth);
        } else {
            const size_t had = slots_.size();
            slots_.resize((size_t)depth);
            for (size_t i = had; i < slots_.size(); i++)
                if (Err e = alloc_slot(c, slots_[i])) return e;
        }
        cur_ = &slots_[0];
        next_ = oldest_ = 0;
        return ERR_OK;
    }

    Err encode_submit(Codec& c, const EncodeRequest& req) override
    {
        if (inFlight_ >= (int)slots_.size()) return ERR_QUEUE_FULL;
        Slot& s = slots_[(size_t)next_];
        cur_ = &s;
        queued_ = true;
        deviceInput_ = req.deviceInput;
        Err e = submitEncodeWork(c, req, s);
        deviceInput_ = false;
        queued_ = false;
        cur_ = &slots_[0];
        if (e) return e;
        s.decode = false;
        CUDA_CHECK(cudaEventRecord(s.done, s.stream));
        next_ = (next_ + 1) % (int)slots_.size();
        inFlight_++;
        return ERR_OK;
    }

    Err encode_retrieve(Codec& c, uint8_t* dst, int maxLen, int* bytes) override
    {
        if (!inFlight_) return ERR_QUEUE_EMPTY;
        Slot& s = slots_[(size_t)oldest_];
        if (s.decode) return ERR_INVALID_PARAMETERS;
        CUDA_CHECK(cudaEventSynchronize(s.done));
        // A packet too large for the caller's buffer stays in the queue, so a
        // retry with a larger one gets it; one the device could not assemble
        // at all is lost with its slot.
        const uint32_t size = s.hResult[0];
        if (size && size > (uint32_t)maxLen) return ERR_BUFFER_OVERFLOW;
        oldest_ = (oldest_ + 1) % (int)slots_.size();
        inFlight_--;
        if (!size) return ERR_BUFFER_OVERFLOW;
        // Only now is the length known, so the packet itself follows the rest
        // of the frame's work. It comes back through pinned memory, which
        // keeps the device-to-host leg overlapped with the kernels of the
        // frames still in flight behind it.
        if (Err e = reserve_pinned(&s.hPacket, &s.hPacketCap, size)) return e;
        CUDA_CHECK(cudaMemcpyAsync(s.hPacket, s.packet, size, cudaMemcpyDeviceToHost, s.stream));
        CUDA_CHECK(cudaStreamSynchronize(s.stream));
        memcpy(dst, s.hPacket, size);
        *bytes = (int)size;
        c.set_preview_length(s.hResult[1]);
        c.adjust_bitrate((int)size);
        return ERR_OK;
    }

    Err decode_submit(Codec& c, const DecodeRequest& req) override
    {
        if (inFlight_ >= (int)slots_.size()) return ERR_QUEUE_FULL;
        Slot& s = slots_[(size_t)next_];
        cur_ = &s;
        queued_ = true;
        Err e = submitDecodeWork(c, req, s);
        queued_ = false;
        cur_ = &slots_[0];
        if (e) return e;
        s.decode = true;
        CUDA_CHECK(cudaEventRecord(s.done, s.stream));
        next_ = (next_ + 1) % (int)slots_.size();
        inFlight_++;
        return ERR_OK;
    }

    Err decode_retrieve(Codec& c) override
    {
        (void)c;
        if (!inFlight_) return ERR_QUEUE_EMPTY;
        Slot& s = slots_[(size_t)oldest_];
        if (!s.decode) return ERR_INVALID_PARAMETERS;
        CUDA_CHECK(cudaEventSynchronize(s.done));
        oldest_ = (oldest_ + 1) % (int)slots_.size();
        inFlight_--;
        // The device work, the output conversion included, ended with the
        // event; what is left is moving the pinned copy into the caller's own
        // buffer. A device destination leaves nothing to do at all.
        for (int i = 0; i < s.outCount; i++) {
            const Slot::OutCopy& o = s.out[i];
            if (o.rowBytes == o.dstStride)
                memcpy(o.dst, s.hOut + o.srcOff, o.rowBytes * (size_t)o.rows);
            else
                for (int y = 0; y < o.rows; y++)
                    memcpy(o.dst + (size_t)y * o.dstStride,
                           s.hOut + o.srcOff + (size_t)y * o.rowBytes, o.rowBytes);
        }
        return ERR_OK;
    }

private:
    // Everything one frame in flight needs. Slot 0 doubles as the working set
    // of the synchronous entry points.
    struct Slot {
        struct OutCopy { uint8_t* dst; size_t srcOff, rowBytes, dstStride; int rows; };

        cudaStream_t stream = nullptr;
        cudaEvent_t done = nullptr;
        cudaEvent_t ready = nullptr;       // the caller's device frame is written
        uint16_t* plane[4] = {nullptr, nullptr, nullptr, nullptr};
        int16_t* coeff[4] = {nullptr, nullptr, nullptr, nullptr};
        uint8_t* arena = nullptr;
        uint8_t* arenaDc = nullptr;
        uint8_t* arenaAc = nullptr;
        uint32_t* lens = nullptr;           // 4 per stream, then the 2 packet results
        cuda::PayloadOffsets* offsets = nullptr;
        cuda::EncodeStream* encodeStreams = nullptr;
        cuda::DecodeStream* decodeStreams = nullptr;
        uint8_t* staging = nullptr;
        size_t stagingCap = 0;
        uint8_t* packet = nullptr;          // the pipelined encoder's own packet
        uint16_t* quant = nullptr;
        int* color = nullptr;
        int* table = nullptr;

        uint8_t* hOut = nullptr;            // pinned: the decoded image
        size_t hOutCap = 0;
        uint8_t* hPacket = nullptr;         // pinned: the encoded packet
        size_t hPacketCap = 0;
        uint32_t* hResult = nullptr;        // pinned: packet length, preview length
        uint16_t* hQuant = nullptr;         // pinned: the small per-frame tables
        int* hColor = nullptr;
        int* hTable = nullptr;
        cuda::DecodeStream* hDecode = nullptr;

        OutCopy out[4];
        int outCount = 0;
        bool decode = false;
    };

    static size_t dc_cap(int blocks) { return (size_t)33 * (size_t)blocks / 8 + 64; }
    static size_t ac_cap(int blocks) { return (size_t)33 * (size_t)blocks * 64 / 8 + 64; }

    Err busy_guard() const { return inFlight_ ? ERR_QUEUE_FULL : ERR_OK; }

    void free_slot(Slot& s)
    {
        for (int p = 0; p < 4; p++) {
            if (s.plane[p]) cudaFree(s.plane[p]);
            if (s.coeff[p]) cudaFree(s.coeff[p]);
        }
        if (s.arena) cudaFree(s.arena);
        if (s.lens) cudaFree(s.lens);
        if (s.offsets) cudaFree(s.offsets);
        if (s.encodeStreams) cudaFree(s.encodeStreams);
        if (s.decodeStreams) cudaFree(s.decodeStreams);
        if (s.staging) cudaFree(s.staging);
        if (s.packet) cudaFree(s.packet);
        if (s.quant) cudaFree(s.quant);
        if (s.color) cudaFree(s.color);
        if (s.table) cudaFree(s.table);
        if (s.hOut) cudaFreeHost(s.hOut);
        if (s.hPacket) cudaFreeHost(s.hPacket);
        if (s.hResult) cudaFreeHost(s.hResult);
        if (s.hQuant) cudaFreeHost(s.hQuant);
        if (s.hColor) cudaFreeHost(s.hColor);
        if (s.hTable) cudaFreeHost(s.hTable);
        if (s.hDecode) cudaFreeHost(s.hDecode);
        if (s.done) cudaEventDestroy(s.done);
        if (s.ready) cudaEventDestroy(s.ready);
        if (s.stream) cudaStreamDestroy(s.stream);
        s = Slot{};
    }

    Err alloc_slot(Codec& c, Slot& s)
    {
        // Non-blocking, so nothing a slot queues waits on the legacy stream,
        // which is where FFmpeg's own uploads and any graph capture run.
        CUDA_CHECK(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&s.done, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&s.ready, cudaEventDisableTiming));
        CUDA_CHECK(cudaMalloc((void**)&s.quant, 64 * sizeof(uint16_t)));

        for (int p = 0; p < planes_; p++) {
            CUDA_CHECK(cudaMalloc((void**)&s.plane[p], planeSamples_[p] * sizeof(uint16_t)));
            // Match the host plane initialisation so the padding rows that the
            // last slice encodes (alignedHeight > height) produce the same
            // coefficients on both backends. On the slot's own stream and
            // drained here, so a slot added later cannot race the ones running.
            if (p == 1 || p == 2 || p == 3) {
                uint16_t fill = (p == 3) ? 255 : 128;
                std::vector<uint16_t> tmp(planeSamples_[p], fill);
                CUDA_CHECK(cudaMemcpyAsync(s.plane[p], tmp.data(),
                                           planeSamples_[p] * sizeof(uint16_t),
                                           cudaMemcpyHostToDevice, s.stream));
                CUDA_CHECK(cudaStreamSynchronize(s.stream));
            } else {
                CUDA_CHECK(cudaMemsetAsync(s.plane[p], 0,
                                           planeSamples_[p] * sizeof(uint16_t), s.stream));
            }
            CUDA_CHECK(cudaMalloc((void**)&s.coeff[p], coeffBlocks_[p] * 64 * sizeof(int16_t)));
        }

        CUDA_CHECK(cudaMalloc((void**)&s.arena, arenaDc_ + arenaAc_));
        s.arenaDc = s.arena;
        s.arenaAc = s.arena + arenaDc_;
        CUDA_CHECK(cudaMalloc((void**)&s.lens, ((size_t)streams_ * 4 + 2) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc((void**)&s.offsets,
                              (size_t)streams_ * sizeof(cuda::PayloadOffsets)));
        CUDA_CHECK(cudaMalloc((void**)&s.encodeStreams,
                              (size_t)streams_ * sizeof(cuda::EncodeStream)));
        CUDA_CHECK(cudaMalloc((void**)&s.decodeStreams,
                              (size_t)slices_ * sizeof(cuda::DecodeStream)));
        s.stagingCap = baseStagingCap_;
        CUDA_CHECK(cudaMalloc((void**)&s.staging, s.stagingCap));
        CUDA_CHECK(cudaMalloc((void**)&s.color, 9 * sizeof(int)));
        CUDA_CHECK(cudaMalloc((void**)&s.table, 5 * sizeof(int)));
        CUDA_CHECK(cudaHostAlloc((void**)&s.hResult, 2 * sizeof(uint32_t), cudaHostAllocDefault));
        s.hResult[0] = s.hResult[1] = 0;
        CUDA_CHECK(cudaHostAlloc((void**)&s.hQuant, 64 * sizeof(uint16_t), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc((void**)&s.hColor, 9 * sizeof(int), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc((void**)&s.hTable, 5 * sizeof(int), cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc((void**)&s.hDecode,
                                 (size_t)slices_ * sizeof(cuda::DecodeStream),
                                 cudaHostAllocDefault));

        std::vector<cuda::EncodeStream> host((size_t)streams_);
        for (int sl = 0; sl < slices_; sl++)
            for (int p = 0; p < c.plane_count(); p++) {
                const int idx = sl * planes_ + p;
                cuda::EncodeStream& d = host[(size_t)idx];
                d.coeffs = s.coeff[p] + (size_t)sl * blocksPerSlice_[p] * 64;
                d.nBlocks = blocksPerSlice_[p];
                d.dcOut = s.arenaDc + segOff_[(size_t)idx * 2];
                d.acOut = s.arenaAc + segOff_[(size_t)idx * 2 + 1];
                d.dcCap = dc_cap(blocksPerSlice_[p]);
                d.acCap = ac_cap(blocksPerSlice_[p]);
                d.lengths = s.lens + (size_t)idx * 4;
            }
        CUDA_CHECK(cudaMemcpy(s.encodeStreams, host.data(),
                              host.size() * sizeof(cuda::EncodeStream), cudaMemcpyHostToDevice));
        return ERR_OK;
    }

    Err reserve_pinned(uint8_t** buf, size_t* cap, size_t bytes)
    {
        if (bytes <= *cap) return ERR_OK;
        // Page-locking costs milliseconds and stalls the device, far more
        // than the memory is worth, so round the request well up: a buffer
        // sized from the frame itself, like the packet's, then stops
        // reallocating after the first frame or two.
        const size_t grain = 1u << 20;
        bytes = (bytes + bytes / 2 + grain - 1) & ~(grain - 1);
        if (*buf) cudaFreeHost(*buf);
        *buf = nullptr; *cap = 0;
        CUDA_CHECK(cudaHostAlloc((void**)buf, bytes, cudaHostAllocDefault));
        *cap = bytes;
        return ERR_OK;
    }

    // Moves `bytes` of the caller's image onto the slot's stream.
    //
    // CUDA copies a pageable host source into its own staging memory before
    // returning, so the caller's buffer is free again at once and a frame in
    // flight needs no bounce buffer of its own. Staging it through pinned
    // memory here instead was measured to cost 10-66% of the encode: it adds a
    // full host pass over the image, where the driver's own chunked copy
    // overlaps its pass with the transfer.
    Err stage(Slot& s, void* dstDev, const uint8_t* src, size_t bytes)
    {
        CUDA_CHECK(cudaMemcpyAsync(dstDev, src, bytes, cudaMemcpyHostToDevice, s.stream));
        return ERR_OK;
    }

    // The strided variant, for the caller's own planes.
    Err stage2d(Slot& s, void* dstDev, size_t dstPitch, const uint8_t* src, size_t srcPitch,
                size_t rowBytes, size_t rows)
    {
        CUDA_CHECK(cudaMemcpy2DAsync(dstDev, dstPitch, src, srcPitch, rowBytes, rows,
                                     cudaMemcpyHostToDevice, s.stream));
        return ERR_OK;
    }

    template <typename Fn>
    Err uploadAndConvert(Codec& c, const uint8_t* src, Fn fn, size_t bytes)
    {
        Slot& s = *cur_;
        if (deviceInput_) {
            in_ = src;
        } else {
            if (bytes > s.stagingCap) return ERR_BUFFER_OVERFLOW;
            if (Err e = stage(s, s.staging, src, bytes)) return e;
            in_ = s.staging;
        }
        cuda::PlanarYUV dst = target(c);
        fn(dst);
        return ERR_OK;
    }

    cuda::PlanarYUV target(Codec& c)
    {
        cuda::PlanarYUV d;
        d.y = cur_->plane[0]; d.yStride = planeStride_[0];
        d.u = cur_->plane[1]; d.v = cur_->plane[2]; d.uvStride = planeStride_[1];
        d.a = (c.plane_count() == 4) ? cur_->plane[3] : nullptr;
        d.aStride = (c.plane_count() == 4) ? planeStride_[3] : 0;
        return d;
    }

    void narrowPlane(Slot& s, int p, int bytesPerSample, size_t off, int w, int h, int clampTo)
    {
        narrowPlaneTo(s, p, bytesPerSample, s.staging + off, w * bytesPerSample, w, h, clampTo);
    }

    // The narrowing kernels already write at a destination stride, so a plane
    // can go straight into the caller's own memory, host staging or device,
    // with no gather pass either way. dstStride is in bytes.
    void narrowPlaneTo(Slot& s, int p, int bytesPerSample, uint8_t* dst, int dstStride,
                       int w, int h, int clampTo)
    {
        if (bytesPerSample == 2)
            cuda::launch_plane_to_u16(s.plane[p], planeStride_[p], (uint16_t*)dst,
                                      dstStride / 2, w, h, clampTo, s.stream);
        else
            cuda::launch_plane_to_u8(s.plane[p], planeStride_[p], dst, dstStride, w, h,
                                     clampTo, s.stream);
    }

    Err runUploadPlanes(Codec& c)
    {
        Slot& s = *cur_;
        for (int p = 0; p < c.plane_count(); p++)
            if (Err e = stage(s, s.plane[p], (const uint8_t*)c.plane_data(p),
                              (size_t)c.plane_samples(p) * sizeof(uint16_t)))
                return e;
        return ERR_OK;
    }

    Err runUploadPlanesNative(Codec& c, int bytesPerSample, const uint8_t* const* data,
                              const int* stride)
    {
        Slot& s = *cur_;
        if (bytesPerSample == 2) {
            // The internal planes are already 16 bit: a strided copy, no kernel.
            for (int p = 0; p < c.plane_count(); p++) {
                if (!data[p]) continue;
                if (deviceInput_) {
                    CUDA_CHECK(cudaMemcpy2DAsync(s.plane[p], (size_t)planeStride_[p] * 2,
                                                 data[p], (size_t)stride[p],
                                                 (size_t)c.plane_width(p) * 2,
                                                 (size_t)c.plane_height(p),
                                                 cudaMemcpyDeviceToDevice, s.stream));
                } else if (Err e = stage2d(s, s.plane[p], (size_t)planeStride_[p] * 2, data[p],
                                           (size_t)stride[p], (size_t)c.plane_width(p) * 2,
                                           (size_t)c.plane_height(p))) {
                    return e;
                }
            }
            return ERR_OK;
        }
        // 8 bit: the bytes are widened on the device. A host frame is uploaded
        // into the staging area first, which is free until the entropy stage;
        // a device frame is widened where it lies.
        size_t off = 0;
        for (int p = 0; p < c.plane_count(); p++) {
            if (!data[p]) continue;
            const size_t w = (size_t)c.plane_width(p), h = (size_t)c.plane_height(p);
            const uint8_t* src = data[p];
            int pitch = stride[p];
            if (!deviceInput_) {
                if (off + w * h > s.stagingCap) return ERR_BUFFER_OVERFLOW;
                if (Err e = stage2d(s, s.staging + off, w, data[p], (size_t)stride[p], w, h))
                    return e;
                src = s.staging + off;
                pitch = (int)w;
                off += w * h;
            }
            cuda::launch_planar_copy_u8(src, pitch, s.plane[p], planeStride_[p],
                                        (int)w, (int)h, s.stream);
        }
        return checkLaunch();
    }

    Err runTransformEncode(Codec& c)
    {
        Slot& s = *cur_;
        memcpy(s.hQuant, c.dequant(), 64 * sizeof(uint16_t));
        CUDA_CHECK(cudaMemcpyAsync(s.quant, s.hQuant, 64 * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, s.stream));
        for (int p = 0; p < planes_; ++p) {
            int addVal = (p == 0 || p == 3) ? -128 : 0;
            cuda::launch_fdct_quant(s.plane[p], planeStride_[p], c.blocks_x(p),
                                    slices_ * blocksPerSlice_[p], addVal, s.quant,
                                    c.dc_shift_value(), s.coeff[p], s.stream);
        }
        return checkLaunch();
    }

    Err runTransformDecode(Codec& c)
    {
        Slot& s = *cur_;
        memcpy(s.hQuant, c.dequant(), 64 * sizeof(uint16_t));
        CUDA_CHECK(cudaMemcpyAsync(s.quant, s.hQuant, 64 * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, s.stream));
        const int maxVal = c.ten_bit() ? 65535 : 255;
        for (int p = 0; p < planes_; ++p) {
            int addVal = (p == 0 || p == 3) ? 128 : 0;
            cuda::launch_dequant_idct(s.coeff[p], s.quant, c.dc_shift_value(), maxVal, addVal,
                                      s.plane[p], planeStride_[p], c.blocks_x(p),
                                      slices_ * blocksPerSlice_[p], s.stream);
        }
        return checkLaunch();
    }

    // The whole packet, header and length fields included, assembled on the
    // device. `dst` is at least `capacity` bytes of device memory; the two
    // result words land at lens[streams * 4].
    Err runEntropyPacket(Codec& c, uint8_t* dst, size_t capacity)
    {
        Slot& s = *cur_;
        cuda::launch_entropy_encode(s.encodeStreams, streams_, s.stream);
        if (Err e = checkLaunch()) return e;
        cuda::PacketHeader header{};
        header.length = c.write_header(header.data);
        cuda::launch_pack_packet(s.encodeStreams, s.offsets, slices_, planes_, header, dst,
                                 (int)capacity, s.lens + streams_ * 4, s.stream);
        return checkLaunch();
    }

    Err runEntropyEncode(Codec& c)
    {
        Slot& s = *cur_;
        c.reset_streams();
        cuda::launch_entropy_encode(s.encodeStreams, streams_, s.stream);
        if (Err e = checkLaunch()) return e;

        CUDA_CHECK(cudaMemcpyAsync(lengths_.data(), s.lens, lengths_.size() * sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, s.stream));
        CUDA_CHECK(cudaStreamSynchronize(s.stream));

        size_t bytes = 0;
        for (int i = 0; i < streams_; ++i) {
            if (lengths_[4 * i + 2]) return ERR_BUFFER_OVERFLOW;
            offsets_[i].dc = bytes;
            bytes += lengths_[4 * i];
        }
        const size_t acStart = bytes;
        for (int i = 0; i < streams_; ++i) {
            offsets_[i].ac = bytes;
            bytes += lengths_[4 * i + 1];
        }
        // The packed input has already been converted, so its staging area can
        // hold the entropy output. Grow it if a frame exceeds the initial size.
        if (bytes > s.stagingCap) {
            uint8_t* larger = nullptr;
            CUDA_CHECK(cudaMalloc((void**)&larger, bytes));
            cudaFree(s.staging);
            s.staging = larger;
            s.stagingCap = bytes;
        }
        packed_.resize(bytes);
        CUDA_CHECK(cudaMemcpyAsync(s.offsets, offsets_.data(),
                                   offsets_.size() * sizeof(offsets_[0]),
                                   cudaMemcpyHostToDevice, s.stream));
        cuda::launch_pack_payload(s.encodeStreams, s.offsets, streams_, s.staging, s.stream);
        if (Err e = checkLaunch()) return e;
        CUDA_CHECK(cudaMemcpyAsync(packed_.data(), s.staging, bytes, cudaMemcpyDeviceToHost,
                                   s.stream));
        CUDA_CHECK(cudaStreamSynchronize(s.stream));

        for (int sl = 0; sl < slices_; ++sl) {
            const int i = sl * planes_;
            const int next = i + planes_;
            const size_t dcEnd = next < streams_ ? offsets_[next].dc : acStart;
            const size_t acEnd = next < streams_ ? offsets_[next].ac : bytes;
            SliceStreams& slice = c.slices()[sl];
            slice.dc.assign(packed_.begin() + offsets_[i].dc, packed_.begin() + dcEnd);
            slice.ac.assign(packed_.begin() + offsets_[i].ac, packed_.begin() + acEnd);
        }
        return ERR_OK;
    }

    // Queues the decode of a packet already resident at `dPacket`, whose
    // per-slice streams begin at the offsets in `spans`.
    Err runEntropyDecodeSpans(Codec& c, const uint8_t* dPacket,
                              const std::vector<SliceSpan>& spans)
    {
        Slot& s = *cur_;
        if ((int)spans.size() < slices_) return ERR_INVALID_PARAMETERS;
        // A queued frame needs its own descriptor table: the next submit
        // would otherwise overwrite one still being uploaded.
        cuda::DecodeStream* host = queued_ ? s.hDecode : decodeHost_.data();
        for (int sl = 0; sl < slices_; sl++) {
            cuda::DecodeStream& d = host[(size_t)sl];
            const SliceSpan& sp = spans[(size_t)sl];
            d.dcIn = dPacket + sp.dcOff;
            d.dcLen = sp.dcLen;
            d.acIn = dPacket + sp.acOff;
            d.acLen = sp.acLen;
            d.planes = c.plane_count();
            for (int p = 0; p < 4; p++) {
                d.coeff[p] = (p < c.plane_count())
                                 ? s.coeff[p] + (size_t)sl * blocksPerSlice_[p] * 64
                                 : nullptr;
                d.nBlocks[p] = (p < c.plane_count()) ? blocksPerSlice_[p] : 0;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(s.decodeStreams, host,
                                   (size_t)slices_ * sizeof(cuda::DecodeStream),
                                   cudaMemcpyHostToDevice, s.stream));
        for (int p = 0; p < planes_; ++p)
            CUDA_CHECK(cudaMemsetAsync(s.coeff[p], 0, coeffBlocks_[p] * 64 * sizeof(int16_t),
                                       s.stream));
        cuda::launch_entropy_decode(s.decodeStreams, slices_, s.stream);
        return checkLaunch();
    }

    // The synchronous decode starts from Codec's copied bitstreams, so it
    // gathers them into one upload first.
    Err runEntropyDecode(Codec& c)
    {
        Slot& s = *cur_;
        spans_.assign((size_t)slices_, SliceSpan{0, 0, 0, 0});
        size_t pos = 0;
        for (int sl = 0; sl < slices_; sl++) {
            spans_[(size_t)sl].dcOff = (uint32_t)pos;
            spans_[(size_t)sl].dcLen = (uint32_t)c.slices()[sl].dc.size();
            pos += c.slices()[sl].dc.size();
        }
        for (int sl = 0; sl < slices_; sl++) {
            spans_[(size_t)sl].acOff = (uint32_t)pos;
            spans_[(size_t)sl].acLen = (uint32_t)c.slices()[sl].ac.size();
            pos += c.slices()[sl].ac.size();
        }
        if (pos > s.stagingCap) return ERR_BUFFER_OVERFLOW;
        gather_.resize(pos);
        for (int sl = 0; sl < slices_; sl++) {
            const SliceStreams& st = c.slices()[sl];
            if (!st.dc.empty())
                memcpy(gather_.data() + spans_[(size_t)sl].dcOff, st.dc.data(), st.dc.size());
            if (!st.ac.empty())
                memcpy(gather_.data() + spans_[(size_t)sl].acOff, st.ac.data(), st.ac.size());
        }
        if (pos)
            CUDA_CHECK(cudaMemcpyAsync(s.staging, gather_.data(), pos, cudaMemcpyHostToDevice,
                                       s.stream));
        return runEntropyDecodeSpans(c, s.staging, spans_);
    }

    // Queues the planar-to-packed stage into `output` and reports how many
    // bytes of it the format fills.
    Err runOutput(Codec& c, uint8_t* output, int stride, int format, size_t* outBytes)
    {
        Slot& s = *cur_;
        cuda::PlanarYUV src = target(c);
        yuv_table(c.color_space(), c.height(), s.hTable);
        cudaMemcpyAsync(s.table, s.hTable, 5 * sizeof(int), cudaMemcpyHostToDevice, s.stream);

        switch (format) {
        case VMXCUDA_FMT_BGRA:
            cuda::launch_planar_to_bgra(src, src.a, output, stride, c.width(), c.height(),
                                        1, s.table, s.stream);
            break;
        case VMXCUDA_FMT_BGRX:
            cuda::launch_planar_to_bgra(src, src.a, output, stride, c.width(), c.height(),
                                        0, s.table, s.stream);
            break;
        case VMXCUDA_FMT_UYVY:
            cuda::launch_planar_to_uyvy(src, output, stride, c.width(), c.height(), 0, s.stream);
            break;
        case VMXCUDA_FMT_UYVA:
            cuda::launch_planar_to_uyvy(src, output, stride, c.width(), c.height(), 1, s.stream);
            break;
        case VMXCUDA_FMT_YUY2:
            cuda::launch_planar_to_yuy2(src, output, stride, c.width(), c.height(), s.stream);
            break;
        case VMXCUDA_FMT_P216:
            cuda::launch_planar_to_p216(src, (uint16_t*)output, stride / 2,
                                        (uint16_t*)(output + (size_t)stride * c.height()),
                                        stride / 2, nullptr, 0, c.width(), c.height(), s.stream);
            break;
        case VMXCUDA_FMT_PA16:
            cuda::launch_planar_to_p216(src, (uint16_t*)output, stride / 2,
                                        (uint16_t*)(output + (size_t)stride * c.height()),
                                        stride / 2,
                                        (uint16_t*)(output + (size_t)stride * c.height() * 2),
                                        stride / 2, c.width(), c.height(), s.stream);
            break;
        default:
            return ERR_NOT_IMPLEMENTED;
        }
        switch (format) {
        case VMXCUDA_FMT_P216: *outBytes = (size_t)stride * c.height() * 2; break;
        case VMXCUDA_FMT_PA16: *outBytes = (size_t)stride * c.height() * 3; break;
        default: *outBytes = (size_t)stride * c.height(); break;
        }
        return ERR_OK;
    }

    // ---- pipelined work --------------------------------------------------

    Err submitEncodeWork(Codec& c, const EncodeRequest& req, Slot& s)
    {
        if (req.deviceInput) {
            // The caller's frame is on the device and was produced on their own
            // stream, which this slot's non-blocking stream is not ordered
            // against. Make it wait for what is already queued there.
            CUDA_CHECK(cudaEventRecord(s.ready, (cudaStream_t)req.srcStream));
            CUDA_CHECK(cudaStreamWaitEvent(s.stream, s.ready, 0));
        }
        if (req.format >= 0) {
            const int stride = req.stride[0];
            const uint8_t* src = req.data[0];
            if (!src) return ERR_INVALID_PARAMETERS;
            switch (req.format) {
            case VMXCUDA_FMT_BGRA:
            case VMXCUDA_FMT_BGRX:
                if (Err e = convert_bgra_to_planar(c, src, stride,
                        req.format == VMXCUDA_FMT_BGRA && c.plane_count() == 4)) return e;
                break;
            case VMXCUDA_FMT_UYVY:
            case VMXCUDA_FMT_UYVA:
                if (Err e = convert_uyvy_to_planar(c, src, stride,
                        req.format == VMXCUDA_FMT_UYVA && c.plane_count() == 4)) return e;
                break;
            case VMXCUDA_FMT_YUY2:
                if (Err e = convert_yuy2_to_planar(c, src, stride)) return e;
                break;
            case VMXCUDA_FMT_NV12: {
                // Semi-planar: the chroma plane follows the luma, either as the
                // caller's second pointer or packed behind the first.
                const uint8_t* uv = req.data[1] ? req.data[1]
                                                : src + (size_t)stride * c.height();
                const int uvStride = req.stride[1] ? req.stride[1] : stride;
                if (Err e = convert_nv12_to_planar(c, src, stride, uv, uvStride)) return e;
                break;
            }
            case VMXCUDA_FMT_YV12: {
                const size_t half = (size_t)(c.height() + 1) / 2;
                const int cStride = req.stride[1] ? req.stride[1] : stride / 2;
                const uint8_t* u = req.data[1] ? req.data[1]
                                               : src + (size_t)stride * c.height();
                const uint8_t* v = req.data[2] ? req.data[2] : u + (size_t)cStride * half;
                if (Err e = convert_yv12_to_planar(c, src, stride, u, cStride, v,
                                                   req.stride[2] ? req.stride[2] : cStride))
                    return e;
                break;
            }
            case VMXCUDA_FMT_P216:
            case VMXCUDA_FMT_PA16: {
                const bool alpha = req.format == VMXCUDA_FMT_PA16 && c.plane_count() == 4;
                const size_t planeBytes = (size_t)stride * c.height();
                // A null data[1] means the planes follow one another behind
                // data[0], which is how a packed host frame arrives; a frame
                // handed over in device memory gives each plane's own pointer.
                const uint8_t* uv = req.data[1] ? req.data[1] : src + planeBytes;
                const int uvStride = req.stride[1] ? req.stride[1] : stride;
                const uint8_t* a = !alpha              ? nullptr
                                   : req.data[2]       ? req.data[2]
                                                       : src + 2 * planeBytes;
                if (Err e = convert_p216_to_planar(c, src, stride, uv, uvStride, alpha, a))
                    return e;
                break;
            }
            default:
                return ERR_NOT_IMPLEMENTED;
            }
        } else if (req.bytesPerSample) {
            if (Err e = runUploadPlanesNative(c, req.bytesPerSample, req.data, req.stride))
                return e;
        } else {
            if (Err e = runUploadPlanes(c)) return e;
        }
        if (Err e = runTransformEncode(c)) return e;
        if (!s.packet) CUDA_CHECK(cudaMalloc((void**)&s.packet, packetCap_));
        if (Err e = runEntropyPacket(c, s.packet, packetCap_)) return e;
        CUDA_CHECK(cudaMemcpyAsync(s.hResult, s.lens + streams_ * 4, 2 * sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, s.stream));
        return ERR_OK;
    }

    Err submitDecodeWork(Codec& c, const DecodeRequest& req, Slot& s)
    {
        s.outCount = 0;
        if (!req.packet || !req.packetLen) return ERR_INVALID_PARAMETERS;
        // The packet goes to the device as it stands and every slice's streams
        // are decoded where they lie, so the payload is never gathered on the
        // host beyond this one pass into pinned memory.
        if (req.packetLen > s.stagingCap) return ERR_BUFFER_OVERFLOW;
        if (Err e = stage(s, s.staging, req.packet, req.packetLen)) return e;
        if (Err e = runEntropyDecodeSpans(c, s.staging, c.spans())) return e;
        if (Err e = runTransformDecode(c)) return e;

        if (req.format >= 0) {
            size_t outBytes = 0;
            uint8_t* output = req.deviceOutput ? req.dst[0] : s.staging;
            if (Err e = runOutput(c, output, req.stride[0], req.format, &outBytes)) return e;
            if (Err e = checkLaunch()) return e;
            if (!req.deviceOutput) {
                if (Err e = reserve_pinned(&s.hOut, &s.hOutCap, outBytes)) return e;
                CUDA_CHECK(cudaMemcpyAsync(s.hOut, s.staging, outBytes, cudaMemcpyDeviceToHost,
                                           s.stream));
                s.out[0] = {req.dst[0], 0, outBytes, outBytes, 1};
                s.outCount = 1;
            }
            return ERR_OK;
        }

        const bool clamp = req.clampTo > 0 && req.clampTo < 65535;
        if (req.deviceOutput) {
            // The caller's planes are on the device: write them where they are
            // and leave nothing for retrieve to copy.
            for (int p = 0; p < c.plane_count(); p++) {
                if (!req.dst[p]) continue;
                const size_t w = (size_t)c.plane_width(p), h = (size_t)c.plane_height(p);
                if (req.bytesPerSample == 2 && !clamp) {
                    CUDA_CHECK(cudaMemcpy2DAsync(req.dst[p], (size_t)req.stride[p],
                                                 s.plane[p], (size_t)planeStride_[p] * 2,
                                                 w * 2, h, cudaMemcpyDeviceToDevice,
                                                 s.stream));
                    continue;
                }
                narrowPlaneTo(s, p, req.bytesPerSample, req.dst[p], req.stride[p], (int)w,
                              (int)h, clamp ? req.clampTo : 0);
                if (Err e = checkLaunch()) return e;
            }
            return ERR_OK;
        }

        // The caller's own planes, narrowed on the device into staging and
        // fetched as one contiguous block.
        size_t need = 0;
        for (int p = 0; p < c.plane_count(); p++) {
            if (!req.dst[p]) continue;
            need += (size_t)c.plane_width(p) * (size_t)req.bytesPerSample
                    * (size_t)c.plane_height(p);
        }
        if (need > s.stagingCap) return ERR_BUFFER_OVERFLOW;
        if (Err e = reserve_pinned(&s.hOut, &s.hOutCap, need)) return e;
        size_t off = 0;
        for (int p = 0; p < c.plane_count(); p++) {
            if (!req.dst[p]) continue;
            const size_t w = (size_t)c.plane_width(p), h = (size_t)c.plane_height(p);
            const size_t rowBytes = w * (size_t)req.bytesPerSample;
            narrowPlane(s, p, req.bytesPerSample, off, (int)w, (int)h, clamp ? req.clampTo : 0);
            if (Err e = checkLaunch()) return e;
            CUDA_CHECK(cudaMemcpyAsync(s.hOut + off, s.staging + off, rowBytes * h,
                                       cudaMemcpyDeviceToHost, s.stream));
            s.out[s.outCount++] = {req.dst[p], off, rowBytes, (size_t)req.stride[p], (int)h};
            off += rowBytes * h;
        }
        return ERR_OK;
    }

    Err checkLaunch()
    {
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            fprintf(stderr, "nvvmx kernel: %s\n", cudaGetErrorString(e));
            return ERR_CUDA;
        }
        return ERR_OK;
    }

    int width_ = 0, height_ = 0, planes_ = 4;
    int slices_ = 0, streams_ = 0;
    int planeStride_[4] = {0, 0, 0, 0};
    int blocksPerSlice_[4] = {0, 0, 0, 0};
    size_t planeSamples_[4] = {0, 0, 0, 0};
    size_t coeffBlocks_[4] = {0, 0, 0, 0};
    std::vector<size_t> segOff_;            // per stream: dc offset, then ac offset
    size_t arenaDc_ = 0, arenaAc_ = 0;
    size_t baseStagingCap_ = 0, packetCap_ = 0;

    std::vector<Slot> slots_;
    Slot* cur_ = nullptr;
    int next_ = 0, oldest_ = 0, inFlight_ = 0;
    bool queued_ = false;   // inside a submit, so the work goes on a slot's own stream
    // Set while a submit's input is already in CUDA memory. in_ is where the
    // conversion kernels read the caller's image: the slot's staging area for
    // a host frame, the caller's own memory for a device one.
    bool deviceInput_ = false;
    const uint8_t* in_ = nullptr;

    std::vector<cuda::PayloadOffsets> offsets_;
    std::vector<uint32_t> lengths_;
    std::vector<uint8_t> packed_;
    std::vector<uint8_t> gather_;
    std::vector<SliceSpan> spans_;
    std::vector<cuda::DecodeStream> decodeHost_;
};

std::unique_ptr<CudaBackend> createCudaBackend(Codec& codec, int width, int height, int planes)
{
    if (!cuda::device_available()) return nullptr;
    auto impl = std::make_unique<CudaBackendImpl>(width, height, planes);
    if (impl->init(codec) != ERR_OK) return nullptr;
    return impl;
}

int cudaDeviceCount() { return cuda::device_count(); }

void* cudaHostAllocate(size_t bytes)
{
    return cuda::device_available() ? cuda::host_alloc(bytes) : nullptr;
}

void cudaHostRelease(void* p) { cuda::host_free(p); }

} // namespace vmx
