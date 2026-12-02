/*
 * CUDA backend: owns the device-side planes, coefficient staging and entropy
 * arenas, and drives the kernels for each stage.
 *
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
        for (int p = 0; p < 4; p++) {
            if (dPlane_[p]) cudaFree(dPlane_[p]);
            if (dCoeff_[p]) cudaFree(dCoeff_[p]);
        }
        if (dOffsets_) cudaFree(dOffsets_);
        if (dQuant_) cudaFree(dQuant_);
        if (dArena_) cudaFree(dArena_);
        if (dLens_) cudaFree(dLens_);
        if (dEncodeStreams_) cudaFree(dEncodeStreams_);
        if (dDecodeStreams_) cudaFree(dDecodeStreams_);
        if (dStaging_) cudaFree(dStaging_);
        if (dColor_) cudaFree(dColor_);
        if (dTable_) cudaFree(dTable_);
        if (stream_) cudaStreamDestroy(stream_);
    }

    Err init(Codec& c)
    {
        if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
            fprintf(stderr, "nvvmx: %s\n", cudaGetErrorString(cudaGetLastError()));
            return ERR_CUDA;
        }
        // basis + zigzag tables
        float basis[64];
        for (int u = 0; u < 8; u++) {
            double cu = (u == 0) ? 0.70710678118654752440 : 1.0;
            for (int x = 0; x < 8; x++)
                basis[u * 8 + x] = (float)(0.5 * cu * cos((2.0 * x + 1.0) * u * M_PI / 16.0));
        }
        cuda::set_basis(basis);
        cuda::set_zigzag(ZIGZAG);

        CUDA_CHECK(cudaMalloc((void**)&dQuant_, 64 * sizeof(uint16_t)));
        slices_ = c.slice_count();
        blocksPerSlice_[0] = c.blocks_per_slice(0);
        blocksPerSlice_[1] = c.blocks_per_slice(1);
        blocksPerSlice_[2] = c.blocks_per_slice(2);
        blocksPerSlice_[3] = c.blocks_per_slice(3);

        for (int p = 0; p < planes_; p++) {
            size_t samples = (size_t)c.plane_stride(p) * c.aligned_height();
            if (cudaMalloc((void**)&dPlane_[p], samples * sizeof(uint16_t)) != cudaSuccess) return ERR_CUDA;
            // Match the host plane initialisation so the padding rows that the
            // last slice encodes (alignedHeight > height) produce the same
            // coefficients on both backends.
            cudaMemset(dPlane_[p], 0, samples * sizeof(uint16_t));
            if (p == 1 || p == 2 || p == 3) {
                uint16_t fill = (p == 3) ? 255 : 128;
                std::vector<uint16_t> tmp(samples, fill);
                cudaMemcpy(dPlane_[p], tmp.data(), samples * sizeof(uint16_t),
                           cudaMemcpyHostToDevice);
            }
            size_t blocks = (size_t)c.blocks_per_slice(p) * slices_;
            if (cudaMalloc((void**)&dCoeff_[p], blocks * 64 * sizeof(int16_t)) != cudaSuccess) return ERR_CUDA;
            planeStride_[p] = c.plane_stride(p);
        }

        streams_ = slices_ * planes_;
        dcSegCap_ = (size_t)c.plane_stride(0) * SLICE_HEIGHT * 4 + 128;
        acSegCap_ = (size_t)c.plane_stride(0) * SLICE_HEIGHT * 8 + 128;
        arenaDc_ = (size_t)streams_ * dcSegCap_;
        arenaAc_ = (size_t)streams_ * acSegCap_;
        if (cudaMalloc((void**)&dArena_, arenaDc_ + arenaAc_) != cudaSuccess) return ERR_CUDA;
        dArenaDc_ = dArena_;
        dArenaAc_ = dArena_ + arenaDc_;
        if (cudaMalloc((void**)&dLens_, ((size_t)streams_ * 4 + 1) * sizeof(uint32_t)) != cudaSuccess) return ERR_CUDA;
        if (cudaMalloc((void**)&dEncodeStreams_, (size_t)streams_ * sizeof(cuda::EncodeStream)) != cudaSuccess) return ERR_CUDA;
        if (cudaMalloc((void**)&dDecodeStreams_, (size_t)slices_ * sizeof(cuda::DecodeStream)) != cudaSuccess) return ERR_CUDA;

        CUDA_CHECK(cudaMalloc((void**)&dOffsets_, streams_ * sizeof(cuda::PayloadOffsets)));
        offsets_.resize(streams_);
        lengths_.resize((size_t)streams_ * 4);
        std::vector<cuda::EncodeStream> host((size_t)streams_);
        for (int s = 0; s < slices_; s++) {
            for (int p = 0; p < c.plane_count(); p++) {
                int idx = s * planes_ + p;
                cuda::EncodeStream& d = host[(size_t)idx];
                d.coeffs = dCoeff_[p] + (size_t)s * blocksPerSlice_[p] * 64;
                d.nBlocks = blocksPerSlice_[p];
                d.dcOut = dArenaDc_ + (size_t)idx * dcSegCap_;
                d.acOut = dArenaAc_ + (size_t)idx * acSegCap_;
                d.dcCap = dcSegCap_;
                d.acCap = acSegCap_;
                d.lengths = dLens_ + (size_t)idx * 4;
            }
        }
        CUDA_CHECK(cudaMemcpy(dEncodeStreams_, host.data(),
                              host.size() * sizeof(cuda::EncodeStream), cudaMemcpyHostToDevice));

        stagingCap_ = (size_t)width_ * height_ * 16 + 4096;
        if (cudaMalloc((void**)&dStaging_, stagingCap_) != cudaSuccess) return ERR_CUDA;
        if (cudaMalloc((void**)&dColor_, 9 * sizeof(int)) != cudaSuccess) return ERR_CUDA;
        if (cudaMalloc((void**)&dTable_, 5 * sizeof(int)) != cudaSuccess) return ERR_CUDA;
        return ERR_OK;
    }

    // ---- conversions -----------------------------------------------------

    Err convert_bgra_to_planar(Codec& c, const uint8_t* src, int stride, bool alpha) override
    {
        return uploadAndConvert(c, src, stride, [&](cuda::PlanarYUV dst) {
            int ce_[9];
            color_constants(c.color_space(), c.height(), ce_);
            cudaMemcpyAsync(dColor_, ce_, sizeof(ce_), cudaMemcpyHostToDevice, stream_);
            cuda::launch_bgra_to_planar(dStaging_, stride, dst, c.width(), c.height(),
                                        alpha ? 1 : 0, dColor_, stream_);
        }, (size_t)stride * c.height());
    }

    Err convert_uyvy_to_planar(Codec& c, const uint8_t* src, int stride, bool alpha) override
    {
        size_t bytes = (size_t)stride * c.height();
        if (alpha) bytes += (size_t)(stride / 2) * c.height();
        return uploadAndConvert(c, src, stride, [&](cuda::PlanarYUV dst) {
            cuda::launch_uyvy_to_planar(dStaging_, stride, dst, c.width(), c.height(), stream_);
            if (alpha) {
                const uint8_t* srcA = dStaging_ + (size_t)stride * c.height();
                cuda::launch_planar_copy_u8(srcA, stride / 2, dst.a, dst.aStride,
                                            c.width(), c.height(), stream_);
            }
        }, bytes);
    }

    Err convert_yuy2_to_planar(Codec& c, const uint8_t* src, int stride) override
    {
        return uploadAndConvert(c, src, stride, [&](cuda::PlanarYUV dst) {
            cuda::launch_yuy2_to_planar(dStaging_, stride, dst, c.width(), c.height(), stream_);
        }, (size_t)stride * c.height());
    }

    Err convert_nv12_to_planar(Codec& c, const uint8_t* srcY, int strideY,
                               const uint8_t* srcUV, int strideUV) override
    {
        // upload luma then chroma into staging
        size_t yBytes = (size_t)strideY * c.height();
        size_t uvBytes = (size_t)strideUV * ((c.height() + 1) / 2);
        if (yBytes + uvBytes > stagingCap_) return ERR_BUFFER_OVERFLOW;
        cudaMemcpyAsync(dStaging_, srcY, yBytes, cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(dStaging_ + yBytes, srcUV, uvBytes, cudaMemcpyHostToDevice, stream_);
        cuda::PlanarYUV dst = target(c);
        cuda::launch_nv12_to_planar(dStaging_, strideY, dStaging_ + yBytes, strideUV, dst,
                                    c.width(), c.height(), stream_);
        return ERR_OK;
    }

    Err convert_yv12_to_planar(Codec& c, const uint8_t* srcY, int strideY,
                               const uint8_t* srcU, int strideU,
                               const uint8_t* srcV, int strideV) override
    {
        cuda::PlanarYUV dst = target(c);
        size_t yBytes = (size_t)strideY * c.height();
        size_t cBytes = (size_t)strideU * ((c.height() + 1) / 2);
        if (yBytes + 2 * cBytes > stagingCap_) return ERR_BUFFER_OVERFLOW;
        cudaMemcpyAsync(dStaging_, srcY, yBytes, cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(dStaging_ + yBytes, srcU, cBytes, cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(dStaging_ + yBytes + cBytes, srcV, cBytes, cudaMemcpyHostToDevice, stream_);
        cuda::launch_planar_copy_u8(dStaging_, strideY, dst.y, dst.yStride, c.width(),
                                    c.height(), stream_);
        cuda::launch_uv420_to_planar(dStaging_ + yBytes, dStaging_ + yBytes + cBytes,
                                     strideU, dst.u, dst.v, dst.uvStride, c.width(),
                                     c.height(), stream_);
        return ERR_OK;
    }

    Err convert_p216_to_planar(Codec& c, const uint8_t* srcY, int strideY,
                               const uint8_t* srcUV, int strideUV, bool alpha,
                               const uint8_t* srcA) override
    {
        size_t yBytes = (size_t)strideY * c.height();
        size_t uvBytes = (size_t)strideUV * c.height();
        size_t total = yBytes + uvBytes + (alpha ? yBytes : 0);
        if (total > stagingCap_) return ERR_BUFFER_OVERFLOW;
        cudaMemcpyAsync(dStaging_, srcY, yBytes, cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(dStaging_ + yBytes, srcUV, uvBytes, cudaMemcpyHostToDevice, stream_);
        const uint16_t* aPtr = nullptr;
        if (alpha && srcA) {
            cudaMemcpyAsync(dStaging_ + yBytes + uvBytes, srcA, yBytes,
                            cudaMemcpyHostToDevice, stream_);
            aPtr = (const uint16_t*)(dStaging_ + yBytes + uvBytes);
        }
        cuda::PlanarYUV dst = target(c);
        cuda::launch_p216_to_planar((const uint16_t*)dStaging_, strideY / 2,
                                    (const uint16_t*)(dStaging_ + yBytes), strideUV / 2,
                                    aPtr, dst, c.width(), c.height(), stream_);
        return ERR_OK;
    }

    // ---- transform + entropy --------------------------------------------

    Err transform_encode(Codec& c) override
    {
        if (Err e = runTransformEncode(c)) return e;
        return runEntropyEncode(c);
    }

    Err encode_packet(Codec& c, uint8_t* dst, int capacity, int* bytes) override
    {
        if (Err e = runTransformEncode(c)) return e;
        cuda::launch_entropy_encode(dEncodeStreams_, streams_, stream_);
        if (Err e = checkLaunch()) return e;
        cuda::PacketHeader header{};
        header.length = c.write_header(header.data);
        uint32_t* sizeOnDevice = dLens_ + streams_ * 4;
        cuda::launch_pack_packet(dEncodeStreams_, dOffsets_, slices_, planes_, header, dst,
                                 capacity, sizeOnDevice, stream_);
        if (Err e = checkLaunch()) return e;
        uint32_t size;
        CUDA_CHECK(cudaMemcpyAsync(&size, sizeOnDevice, sizeof(size), cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        if (!size) return ERR_BUFFER_OVERFLOW;
        *bytes = (int)size;
        c.adjust_bitrate(*bytes);
        return ERR_OK;
    }

    Err transform_decode(Codec& c) override
    {
        if (Err e = runEntropyDecode(c)) return e;
        return runTransformDecode(c);
    }

    Err finish_decode(Codec& c, uint8_t* dst, int stride, int format, bool device) override
    {
        uint8_t* output = device ? dst : dStaging_;
        cuda::PlanarYUV src = source(c);
        int t[5];
        yuv_table(c.color_space(), c.height(), t);
        cudaMemcpyAsync(dTable_, t, sizeof(t), cudaMemcpyHostToDevice, stream_);

        switch (format) {
        case VMXCUDA_FMT_BGRA:
            cuda::launch_planar_to_bgra(src, src.a, output, stride, c.width(), c.height(),
                                        1, dTable_, stream_);
            break;
        case VMXCUDA_FMT_BGRX:
            cuda::launch_planar_to_bgra(src, src.a, output, stride, c.width(), c.height(),
                                        0, dTable_, stream_);
            break;
        case VMXCUDA_FMT_UYVY:
            cuda::launch_planar_to_uyvy(src, output, stride, c.width(), c.height(), 0, stream_);
            break;
        case VMXCUDA_FMT_UYVA:
            cuda::launch_planar_to_uyvy(src, output, stride, c.width(), c.height(), 1, stream_);
            break;
        case VMXCUDA_FMT_YUY2:
            cuda::launch_planar_to_yuy2(src, output, stride, c.width(), c.height(), stream_);
            break;
        case VMXCUDA_FMT_P216:
            cuda::launch_planar_to_p216(src, (uint16_t*)output, stride / 2,
                                        (uint16_t*)(output + (size_t)stride * c.height()),
                                        stride / 2, nullptr, 0, c.width(), c.height(), stream_);
            break;
        case VMXCUDA_FMT_PA16:
            cuda::launch_planar_to_p216(src, (uint16_t*)output, stride / 2,
                                        (uint16_t*)(output + (size_t)stride * c.height()),
                                        stride / 2,
                                        (uint16_t*)(output + (size_t)stride * c.height() * 2),
                                        stride / 2, c.width(), c.height(), stream_);
            break;
        default:
            return ERR_NOT_IMPLEMENTED;
        }
        size_t outBytes;
        switch (format) {
        case VMXCUDA_FMT_P216: outBytes = (size_t)stride * c.height() * 2; break;
        case VMXCUDA_FMT_PA16: outBytes = (size_t)stride * c.height() * 3; break;
        default: outBytes = (size_t)stride * c.height(); break;
        }
        if (Err e = checkLaunch()) return e;
        if (!device) {
            CUDA_CHECK(cudaMemcpyAsync(dst, dStaging_, outBytes, cudaMemcpyDeviceToHost, stream_));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        return ERR_OK;
    }

    Err upload_planes(Codec& c) override
    {
        for (int p = 0; p < c.plane_count(); p++) {
            CUDA_CHECK(cudaMemcpyAsync(dPlane_[p], c.plane_data(p),
                                       (size_t)c.plane_samples(p) * sizeof(uint16_t),
                                       cudaMemcpyHostToDevice, stream_));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        return ERR_OK;
    }

    Err download_planes(Codec& c) override
    {
        for (int p = 0; p < c.plane_count(); p++) {
            CUDA_CHECK(cudaMemcpyAsync(c.plane_data(p), dPlane_[p],
                                       (size_t)c.plane_samples(p) * sizeof(uint16_t),
                                       cudaMemcpyDeviceToHost, stream_));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        return ERR_OK;
    }

    Err download_state(Codec& c) override
    {
        for (int p = 0; p < c.plane_count(); p++) {
            CUDA_CHECK(cudaMemcpyAsync(c.plane_data(p), dPlane_[p],
                                       (size_t)c.plane_samples(p) * sizeof(uint16_t),
                                       cudaMemcpyDeviceToHost, stream_));
            CUDA_CHECK(cudaMemcpyAsync(c.coeffs(p), dCoeff_[p],
                                       c.coeff_count(p) * sizeof(int16_t),
                                       cudaMemcpyDeviceToHost, stream_));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        return ERR_OK;
    }

private:
    template <typename Fn>
    Err uploadAndConvert(Codec& c, const uint8_t* src, int stride, Fn fn, size_t bytes)
    {
        if (bytes > stagingCap_) return ERR_BUFFER_OVERFLOW;
        CUDA_CHECK(cudaMemcpyAsync(dStaging_, src, bytes, cudaMemcpyHostToDevice, stream_));
        cuda::PlanarYUV dst = target(c);
        fn(dst);
        return ERR_OK;
    }

    cuda::PlanarYUV target(Codec& c)
    {
        cuda::PlanarYUV d;
        d.y = dPlane_[0]; d.yStride = planeStride_[0];
        d.u = dPlane_[1]; d.v = dPlane_[2]; d.uvStride = planeStride_[1];
        d.a = (c.plane_count() == 4) ? dPlane_[3] : nullptr;
        d.aStride = (c.plane_count() == 4) ? planeStride_[3] : 0;
        return d;
    }

    cuda::PlanarYUV source(Codec& c)
    {
        cuda::PlanarYUV d;
        d.y = dPlane_[0]; d.yStride = planeStride_[0];
        d.u = dPlane_[1]; d.v = dPlane_[2]; d.uvStride = planeStride_[1];
        d.a = (c.plane_count() == 4) ? dPlane_[3] : nullptr;
        d.aStride = (c.plane_count() == 4) ? planeStride_[3] : 0;
        return d;
    }

    Err runTransformEncode(Codec& c)
    {
        CUDA_CHECK(cudaMemcpyAsync(dQuant_, c.dequant(), 64 * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, stream_));
        for (int p = 0; p < planes_; ++p) {
            int addVal = (p == 0 || p == 3) ? -128 : 0;
            cuda::launch_fdct_quant(dPlane_[p], planeStride_[p], c.blocks_x(p),
                                    slices_ * blocksPerSlice_[p], addVal, dQuant_,
                                    c.dc_shift_value(), dCoeff_[p], stream_);
        }
        return checkLaunch();
    }

    Err runTransformDecode(Codec& c)
    {
        CUDA_CHECK(cudaMemcpyAsync(dQuant_, c.dequant(), 64 * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice, stream_));
        const int maxVal = c.ten_bit() ? 65535 : 255;
        for (int p = 0; p < planes_; ++p) {
            int addVal = (p == 0 || p == 3) ? 128 : 0;
            cuda::launch_dequant_idct(dCoeff_[p], dQuant_, c.dc_shift_value(), maxVal,
                                      addVal, dPlane_[p], planeStride_[p], c.blocks_x(p),
                                      slices_ * blocksPerSlice_[p], stream_);
        }
        return checkLaunch();
    }

    Err runEntropyEncode(Codec& c)
    {
        cuda::launch_entropy_encode(dEncodeStreams_, streams_, stream_);
        if (Err e = checkLaunch()) return e;

        CUDA_CHECK(cudaMemcpyAsync(lengths_.data(), dLens_, lengths_.size() * sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));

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
        if (bytes > stagingCap_) {
            uint8_t* larger = nullptr;
            CUDA_CHECK(cudaMalloc((void**)&larger, bytes));
            cudaFree(dStaging_);
            dStaging_ = larger;
            stagingCap_ = bytes;
        }
        packed_.resize(bytes);
        CUDA_CHECK(cudaMemcpyAsync(dOffsets_, offsets_.data(), offsets_.size() * sizeof(offsets_[0]),
                                   cudaMemcpyHostToDevice, stream_));
        cuda::launch_pack_payload(dEncodeStreams_, dOffsets_, streams_, dStaging_, stream_);
        if (Err e = checkLaunch()) return e;
        CUDA_CHECK(cudaMemcpyAsync(packed_.data(), dStaging_, bytes, cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));

        for (int s = 0; s < slices_; ++s) {
            const int i = s * planes_;
            const int next = i + planes_;
            const size_t dcEnd = next < streams_ ? offsets_[next].dc : acStart;
            const size_t acEnd = next < streams_ ? offsets_[next].ac : bytes;
            SliceStreams& slice = c.slices()[s];
            slice.dc.assign(packed_.begin() + offsets_[i].dc, packed_.begin() + dcEnd);
            slice.ac.assign(packed_.begin() + offsets_[i].ac, packed_.begin() + acEnd);
        }
        return ERR_OK;
    }

    Err runEntropyDecode(Codec& c)
    {
        std::vector<cuda::DecodeStream> host((size_t)slices_);
        std::vector<uint8_t> dcBuf, acBuf;
        std::vector<size_t> dcOff((size_t)slices_), acOff((size_t)slices_);
        size_t totalDc = 0, totalAc = 0;
        for (int s = 0; s < slices_; s++) {
            totalDc += c.slices()[s].dc.size();
            totalAc += c.slices()[s].ac.size();
        }
        dcBuf.resize(totalDc);
        acBuf.resize(totalAc);
        size_t dp = 0, ap = 0;
        for (int s = 0; s < slices_; s++) {
            const SliceStreams& st = c.slices()[s];
            dcOff[s] = dp; acOff[s] = ap;
            if (!st.dc.empty()) memcpy(dcBuf.data() + dp, st.dc.data(), st.dc.size());
            if (!st.ac.empty()) memcpy(acBuf.data() + ap, st.ac.data(), st.ac.size());
            dp += st.dc.size();
            ap += st.ac.size();
        }
        // one shared device copy of all streams
        size_t need = totalDc + totalAc;
        if (need > stagingCap_) return ERR_BUFFER_OVERFLOW;
        uint8_t* dDc = dStaging_;
        uint8_t* dAc = dStaging_ + totalDc;
        if (!totalDc) dDc = dStaging_;
        if (!totalAc) dAc = dStaging_;
        if (totalDc) CUDA_CHECK(cudaMemcpyAsync(dDc, dcBuf.data(), totalDc,
                                                cudaMemcpyHostToDevice, stream_));
        if (totalAc) CUDA_CHECK(cudaMemcpyAsync(dAc, acBuf.data(), totalAc,
                                                cudaMemcpyHostToDevice, stream_));

        for (int s = 0; s < slices_; s++) {
            cuda::DecodeStream& d = host[(size_t)s];
            d.dcIn = dDc + dcOff[s];
            d.dcLen = c.slices()[s].dc.size();
            d.acIn = dAc + acOff[s];
            d.acLen = c.slices()[s].ac.size();
            d.planes = c.plane_count();
            for (int p = 0; p < 4; p++) {
                d.coeff[p] = (p < c.plane_count())
                                 ? dCoeff_[p] + (size_t)s * blocksPerSlice_[p] * 64
                                 : nullptr;
                d.nBlocks[p] = (p < c.plane_count()) ? blocksPerSlice_[p] : 0;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(dDecodeStreams_, host.data(),
                                   host.size() * sizeof(cuda::DecodeStream),
                                   cudaMemcpyHostToDevice, stream_));
        for (int p = 0; p < planes_; ++p) {
            CUDA_CHECK(cudaMemsetAsync(dCoeff_[p], 0, c.coeff_count(p) * sizeof(int16_t), stream_));
        }
        cuda::launch_entropy_decode(dDecodeStreams_, slices_, stream_);
        return checkLaunch();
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

    uint16_t* dQuant_ = nullptr;
    int width_ = 0, height_ = 0, planes_ = 4;
    cudaStream_t stream_ = nullptr;
    int slices_ = 0, streams_ = 0;
    uint16_t* dPlane_[4] = {nullptr, nullptr, nullptr, nullptr};
    int16_t* dCoeff_[4] = {nullptr, nullptr, nullptr, nullptr};
    int planeStride_[4] = {0, 0, 0, 0};
    int blocksPerSlice_[4] = {0, 0, 0, 0};
    uint8_t* dArena_ = nullptr;
    uint8_t* dArenaDc_ = nullptr;
    uint8_t* dArenaAc_ = nullptr;
    size_t arenaDc_ = 0, arenaAc_ = 0, dcSegCap_ = 0, acSegCap_ = 0;
    uint32_t* dLens_ = nullptr;
    cuda::PayloadOffsets* dOffsets_ = nullptr;
    std::vector<cuda::PayloadOffsets> offsets_;
    std::vector<uint32_t> lengths_;
    std::vector<uint8_t> packed_;
    cuda::EncodeStream* dEncodeStreams_ = nullptr;
    cuda::DecodeStream* dDecodeStreams_ = nullptr;
    uint8_t* dStaging_ = nullptr;
    size_t stagingCap_ = 0;
    int* dColor_ = nullptr;
    int* dTable_ = nullptr;
};

std::unique_ptr<CudaBackend> createCudaBackend(Codec& codec, int width, int height, int planes)
{
    if (!cuda::device_available()) return nullptr;
    auto impl = std::make_unique<CudaBackendImpl>(width, height, planes);
    if (impl->init(codec) != ERR_OK) return nullptr;
    return impl;
}

int cudaDeviceCount() { return cuda::device_count(); }

} // namespace vmx
