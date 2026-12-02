/*
 * vmx1 -- FFmpeg wrapper for the VMX1 codec used by Open Media Transport.
 *
 * VMX1 is intra-only: one packet per frame, no reference frames, no delay.
 * This header holds the shared bits used by the encoder and decoder.
 *
 * The wrapper is out-of-tree: ffmpeg/apply.sh adds the codec id and registers
 * the encoder/decoder in an FFmpeg source tree.
 */
#ifndef AVCODEC_VMX1_H
#define AVCODEC_VMX1_H

#include "libavutil/frame.h"
#include "libavutil/pixfmt.h"
#include "nvvmx.h"

/* OMT carries the FourCC 'VMX1' (0x31584D56) as the codec id. FFmpeg has no
 * id for it yet, so use the FourCC value directly. Values above
 * AV_CODEC_ID_FIRST_UNKNOWN are reserved for exactly this. */
#define AV_CODEC_ID_VMX1 MKBETAG('V', 'M', 'X', '1')

typedef struct VMX1Context {
    const AVClass* av_class;
    VMXCUDA* inst;
    int profile;
    int colorspace;
    int quality;
    int backend;      /* "cpu" / "cuda", -1 = auto */
    int planes;       /* 3 or 4, derived from the pixel format */
    int ten_bit;
    int width;
    int height;
} VMX1Context;

/* Packed formats that map directly to a vmx_cuda_encode_* entry point. */
static inline int vmx1_encode_packed(VMXCUDA* inst, const AVFrame* frame)
{
    const uint8_t* d = frame->data[0];
    switch (frame->format) {
    case AV_PIX_FMT_UYVY422:
        return vmx_cuda_encode_uyvy(inst, d, frame->linesize[0], 0);
    case AV_PIX_FMT_YUYV422:
        return vmx_cuda_encode_yuy2(inst, d, frame->linesize[0], 0);
    case AV_PIX_FMT_BGRA:
        return vmx_cuda_encode_bgra(inst, d, frame->linesize[0], 0);
    case AV_PIX_FMT_BGR0:
        return vmx_cuda_encode_bgrx(inst, d, frame->linesize[0], 0);
    case AV_PIX_FMT_P216:
        return vmx_cuda_encode_p216(inst, d, frame->linesize[0], 0);
    default:
        return -1;
    }
}

#endif /* AVCODEC_VMX1_H */
