/*
 * vmx1 -- FFmpeg wrapper for the VMX1 codec used by Open Media Transport.
 *
 * VMX1 is intra-only: one packet per frame and no reference frames. The
 * wrapper still delays its output by async_depth frames, because the library
 * encodes and decodes several frames in flight; async_depth 1 turns that off.
 * This header holds the shared bits used by the encoder and decoder.
 *
 * The wrapper is out-of-tree: ffmpeg/apply.sh adds the codec id and registers
 * the encoder/decoder in an FFmpeg source tree.
 */
#ifndef AVCODEC_VMX1_H
#define AVCODEC_VMX1_H

#include "config.h"
#include "libavutil/frame.h"
#include "libavutil/pixfmt.h"
#if CONFIG_FFNVCODEC
#include "libavcodec/avcodec.h"
#include "libavutil/hwcontext.h"
#include "libavutil/hwcontext_cuda_internal.h"
#endif
#include "nvvmx.h"

/* OMT carries the FourCC 'VMX1' (0x31584D56) as the codec id. FFmpeg has no
 * id for it yet, so use the FourCC value directly. Values above
 * AV_CODEC_ID_FIRST_UNKNOWN are reserved for exactly this. */
#define AV_CODEC_ID_VMX1 MKBETAG('V', 'M', 'X', '1')

/* Frames in flight. The library allows more; this is what the wrapper keeps
 * frames and packets for. */
#define VMX1_MAX_DEPTH 8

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

    int async_depth;
    /* Encoding from CUDA memory: the frame's own pixel format, the stream its
     * producer used, and whether the input is hardware at all. */
    int hw;
    /* Which pixel format a CUDA output frame holds: 0 auto, 1 packed RGB,
     * 2 the stream's own planar YUV. Decoder only. */
    int cuda_format;
    int hw_planar;
    enum AVPixelFormat sw_format;
    void* cu_stream;  /* option: frames in flight, 1 = one at a time */
    int depth;        /* what the library accepted; 0 = one frame at a time */
    int draining;     /* the input has ended, only the queue is left */
    AVFrame* scratch; /* encoder: the frame being submitted */
    AVPacket* pkt;    /* decoder: the packet being submitted */
    /* One slot per frame in flight, in submission order. The encoder keeps
     * the input frame for the packet's timestamps, the decoder keeps the
     * output frame the device is writing into. */
    AVFrame* queue[VMX1_MAX_DEPTH];
    int qhead, qtail;
} VMX1Context;

/* Allocate the frames and packet the queue needs. */
static inline int vmx1_queue_init(VMX1Context* s, int decoder)
{
    int i;
    s->scratch = av_frame_alloc();
    if (!s->scratch) return AVERROR(ENOMEM);
    if (decoder) {
        s->pkt = av_packet_alloc();
        if (!s->pkt) return AVERROR(ENOMEM);
    }
    if (s->depth > VMX1_MAX_DEPTH) s->depth = VMX1_MAX_DEPTH;
    for (i = 0; i < s->depth; i++) {
        s->queue[i] = av_frame_alloc();
        if (!s->queue[i]) return AVERROR(ENOMEM);
    }
    s->qhead = s->qtail = 0;
    return 0;
}

static inline void vmx1_queue_free(VMX1Context* s)
{
    int i;
    av_frame_free(&s->scratch);
    av_packet_free(&s->pkt);
    for (i = 0; i < VMX1_MAX_DEPTH; i++) av_frame_free(&s->queue[i]);
}

#if CONFIG_FFNVCODEC
/* The CUDA device the codec runs on. The decoder is handed a device and makes
 * its own frames context; the encoder is handed a frames context that names
 * one, and may have no device of its own. */
static inline AVCUDADeviceContext* vmx1_cuda_device(AVCodecContext* avctx)
{
    AVBufferRef* ref = avctx->hw_frames_ctx
                           ? ((AVHWFramesContext*)avctx->hw_frames_ctx->data)->device_ref
                           : avctx->hw_device_ctx;
    return ref ? (AVCUDADeviceContext*)((AVHWDeviceContext*)ref->data)->hwctx : NULL;
}

static inline int vmx1_push_context(AVCodecContext* avctx)
{
    AVCUDADeviceContext* cu = vmx1_cuda_device(avctx);
    if (!cu) return AVERROR(EINVAL);
    return cu->internal->cuda_dl->cuCtxPushCurrent(cu->cuda_ctx) == CUDA_SUCCESS
               ? 0 : AVERROR_EXTERNAL;
}

static inline int vmx1_pop_context(AVCodecContext* avctx)
{
    CUcontext previous;
    AVCUDADeviceContext* cu = vmx1_cuda_device(avctx);
    if (!cu) return AVERROR(EINVAL);
    return cu->internal->cuda_dl->cuCtxPopCurrent(&previous) == CUDA_SUCCESS
               ? 0 : AVERROR_EXTERNAL;
}
#endif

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
