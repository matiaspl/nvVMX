/*
 * vmx1 encoder for FFmpeg.
 *
 * One packet per frame. The codec id is AV_CODEC_ID_VMX1 (the OMT FourCC).
 * Packed formats go straight to vmx_cuda_encode_*; planar 4:2:2 input goes to
 * vmx_cuda_encode_from_planes() at its own sample width, which avoids both a
 * colour conversion and any host pass over the image.
 *
 * With async_depth above 1 the frames are queued instead: the wrapper keeps
 * that many in flight in the library, so the host prepares the next frame
 * while the GPU is still working on the last, and the packets come out
 * async_depth frames behind the input.
 */
#include "config.h"
#include "hwconfig.h"
#include "libavutil/imgutils.h"
#include "libavutil/pixdesc.h"
#include "libavutil/mem.h"
#include "libavutil/intreadwrite.h"
#include "libavutil/opt.h"

#include "avcodec.h"
#include "codec_internal.h"
#include "encode.h"
#include "internal.h"
#include "vmx1.h"

#include <string.h>

static av_cold int vmx1_encode_init(AVCodecContext* avctx)
{
    VMX1Context* s = avctx->priv_data;
    int ret;

    if (avctx->width < 16 || avctx->height < 16) {
        av_log(avctx, AV_LOG_ERROR, "vmx1: minimum size is 16x16\n");
        return AVERROR(EINVAL);
    }
    if (avctx->width % 2) {
        av_log(avctx, AV_LOG_ERROR, "vmx1: width must be even\n");
        return AVERROR(EINVAL);
    }
    if (avctx->width > 7680 || avctx->height > 4320) {
        av_log(avctx, AV_LOG_ERROR, "vmx1: maximum size is 7680x4320\n");
        return AVERROR(EINVAL);
    }

    s->width = avctx->width;
    s->height = avctx->height;
    s->sw_format = avctx->pix_fmt;
#if CONFIG_FFNVCODEC
    if (avctx->pix_fmt == AV_PIX_FMT_CUDA) {
        AVHWFramesContext* frames;
        if (!avctx->hw_frames_ctx) {
            av_log(avctx, AV_LOG_ERROR, "vmx1: CUDA input needs a frames context\n");
            return AVERROR(EINVAL);
        }
        frames = (AVHWFramesContext*)avctx->hw_frames_ctx->data;
        s->hw = 1;
        s->sw_format = frames->sw_format;
        avctx->sw_pix_fmt = frames->sw_format;
        if (s->backend == VMXCUDA_BACKEND_CPU) {
            av_log(avctx, AV_LOG_ERROR, "vmx1: the CPU backend cannot read CUDA frames\n");
            return AVERROR(EINVAL);
        }
        s->backend = VMXCUDA_BACKEND_CUDA;
        s->cu_stream = vmx1_cuda_device(avctx)->stream;
    }
#endif
    s->ten_bit = s->sw_format == AV_PIX_FMT_P216 || s->sw_format == AV_PIX_FMT_YUV422P10;

    switch (s->sw_format) {
    case AV_PIX_FMT_YUVA422P:
    case AV_PIX_FMT_BGRA:
        s->planes = 4;
        break;
    case AV_PIX_FMT_YUV422P:
    case AV_PIX_FMT_YUV422P10:
    case AV_PIX_FMT_UYVY422:
    case AV_PIX_FMT_YUYV422:
    case AV_PIX_FMT_BGR0:
        s->planes = 3;
        break;
    case AV_PIX_FMT_P216:
        /* OMT's P216 carries its ten bits in the low end of each word, where
         * FFmpeg's carries them in the high end, so the wrapper shifts every
         * sample on the way in. That pass only exists on the host: a CUDA
         * frame of ten-bit 4:2:2 is taken as yuv422p10le, which needs none. */
        if (s->hw) {
            av_log(avctx, AV_LOG_ERROR,
                   "vmx1: p216 in CUDA memory is not supported; use yuv422p10le\n");
            return AVERROR(EINVAL);
        }
        s->planes = 3;
        break;
    case AV_PIX_FMT_NV12:
    case AV_PIX_FMT_YUV420P:
        /* 4:2:0, and only from CUDA memory: the chroma is upsampled on the
         * device. Software callers are steered to a 4:2:2 format instead, but
         * a frame an NVDEC decoder or a CUDA filter just produced is already
         * 4:2:0 and reading it in place beats moving it twice to convert it. */
        if (!s->hw) {
            av_log(avctx, AV_LOG_ERROR, "vmx1: %s input is accepted only in CUDA memory\n",
                   av_get_pix_fmt_name(s->sw_format));
            return AVERROR(EINVAL);
        }
        s->planes = 3;
        break;
    default:
        av_log(avctx, AV_LOG_ERROR, "vmx1: unsupported input format %s\n",
               av_get_pix_fmt_name(s->sw_format));
        return AVERROR(EINVAL);
    }

    if (!s->profile) s->profile = VMXCUDA_PROFILE_HQ;
    int colorspace = VMXCUDA_COLORSPACE_UNDEFINED;
    if (avctx->colorspace == AVCOL_SPC_BT709) colorspace = VMXCUDA_COLORSPACE_BT709;
    else if (avctx->colorspace == AVCOL_SPC_BT470BG || avctx->colorspace == AVCOL_SPC_SMPTE170M)
        colorspace = VMXCUDA_COLORSPACE_BT601;

#if CONFIG_FFNVCODEC
    /* Everything the library allocates must belong to the context the frames
     * do, so push it around init and around every call that follows. */
    if (s->hw && (ret = vmx1_push_context(avctx)) < 0) return ret;
#endif
    ret = 0;
    s->inst = vmx_cuda_create_ex(avctx->width, avctx->height, s->profile, colorspace,
                                 s->planes);
    if (!s->inst) {
        av_log(avctx, AV_LOG_ERROR, "vmx1: could not create codec instance\n");
        ret = AVERROR(ENOMEM);
    } else if (s->backend >= 0 &&
               vmx_cuda_set_backend(s->inst, s->backend) != VMXCUDA_OK) {
        av_log(avctx, AV_LOG_ERROR, "vmx1: requested backend unavailable\n");
        ret = AVERROR_EXTERNAL;
    } else {
        vmx_cuda_set_quality(s->inst, s->quality);

        /* Frames in flight. Rate control reacts to a frame's size when its
         * packet is collected, so with a queue it follows the bitrate a few
         * frames later; that is the trade for the throughput.
         *
         * A CUDA frame is only ever submitted, never encoded by a synchronous
         * call, so the queue is always on for it; at depth 1 it waits for each
         * frame in turn, exactly as the synchronous path does. */
        s->depth = 0;
        if ((s->async_depth > 1 || s->hw) && s->backend != VMXCUDA_BACKEND_CPU) {
            int want = FFMIN(FFMAX(s->async_depth, 1), VMX1_MAX_DEPTH);
            if (vmx_cuda_set_queue_depth(s->inst, want) == VMXCUDA_OK) {
                s->depth = want;
            } else if (s->hw) {
                av_log(avctx, AV_LOG_ERROR, "vmx1: CUDA input needs the frame queue\n");
                ret = AVERROR_EXTERNAL;
            } else {
                av_log(avctx, AV_LOG_WARNING,
                       "vmx1: frames in flight unavailable, encoding one at a time\n");
            }
        }
    }
#if CONFIG_FFNVCODEC
    if (s->hw) vmx1_pop_context(avctx);
#endif
    if (ret < 0) return ret;
    if ((ret = vmx1_queue_init(s, 0)) < 0) return ret;

    avctx->extradata = av_mallocz(12 + AV_INPUT_BUFFER_PADDING_SIZE);
    if (!avctx->extradata) return AVERROR(ENOMEM);
    avctx->extradata_size = 12;
    memcpy(avctx->extradata, "VMX1", 4);
    AV_WL16(avctx->extradata + 4, s->width);
    AV_WL16(avctx->extradata + 6, s->height);
    avctx->extradata[8] = s->profile;
    avctx->extradata[9] = avctx->colorspace;
    avctx->extradata[10] = s->planes;
    avctx->extradata[11] = s->ten_bit ? 10 : 8;
    avctx->bits_per_raw_sample = s->ten_bit ? 10 : 8;
    return 0;
}

/* Fill the codec's planar buffers from semi-planar 16-bit P216 input, taking
 * the upper ten bits of each sample. The fully planar formats go through
 * vmx_cuda_encode_from_planes() instead, which uploads the caller's planes as
 * they are and widens them on the GPU; P216 needs its chroma de-interleaved,
 * so it keeps the host pass. P216 input is always three planes. */
static int vmx1_fill_p216(VMX1Context* s, const AVFrame* frame)
{
    for (int p = 0; p < 3; p++) {
        uint16_t* dst = vmx_cuda_plane_ptr(s->inst, p);
        const int stride = vmx_cuda_plane_stride(s->inst, p);
        const int w = p ? s->width / 2 : s->width;
        const uint8_t* src = frame->data[p ? 1 : 0];
        const int linesize = frame->linesize[p ? 1 : 0];
        for (int y = 0; y < s->height; y++) {
            const uint16_t* sp = (const uint16_t*)(src + (ptrdiff_t)y * linesize);
            uint16_t* dp = dst + (size_t)y * stride;
            if (p)
                for (int x = 0; x < w; x++) dp[x] = sp[2 * x + p - 1] >> 6;
            else
                for (int x = 0; x < w; x++) dp[x] = sp[x] >> 6;
        }
    }
    return 0;
}

/* Hand one frame to the library, either one at a time or into the queue. */
/* A frame that is already in CUDA memory: hand the library its planes where
 * they lie. Nothing is uploaded, and the frame's own stream is what the codec
 * waits for before reading it. */
static int vmx1_feed_device(AVCodecContext* avctx, const AVFrame* frame)
{
    VMX1Context* s = avctx->priv_data;
    const int il = (frame->flags & AV_FRAME_FLAG_INTERLACED) ? 1 : 0;
    const uint8_t* data[4] = { frame->data[0], frame->data[1], frame->data[2],
                               frame->data[3] };
    const int stride[4] = { frame->linesize[0], frame->linesize[1], frame->linesize[2],
                            frame->linesize[3] };
    int fmt;

    switch (s->sw_format) {
    case AV_PIX_FMT_YUV422P:
    case AV_PIX_FMT_YUVA422P:
    case AV_PIX_FMT_YUV422P10:
        if (s->planes != 4) data[3] = NULL;
        return vmx_cuda_encode_submit_device_planes(
            s->inst, s->sw_format == AV_PIX_FMT_YUV422P10 ? 2 : 1, data, stride, il,
            s->cu_stream);
    case AV_PIX_FMT_UYVY422: fmt = VMXCUDA_FMT_UYVY; break;
    case AV_PIX_FMT_YUYV422: fmt = VMXCUDA_FMT_YUY2; break;
    case AV_PIX_FMT_BGRA:    fmt = VMXCUDA_FMT_BGRA; break;
    case AV_PIX_FMT_BGR0:    fmt = VMXCUDA_FMT_BGRX; break;
    case AV_PIX_FMT_NV12:    fmt = VMXCUDA_FMT_NV12; break;
    case AV_PIX_FMT_YUV420P: fmt = VMXCUDA_FMT_YV12; break;
    default:
        return VMXCUDA_ERR_INVALID_PARAMETERS;
    }
    return vmx_cuda_encode_submit_device(s->inst, fmt, data, stride, il, s->cu_stream);
}

static int vmx1_feed(AVCodecContext* avctx, const AVFrame* frame)
{
    VMX1Context* s = avctx->priv_data;
    const int il = (frame->flags & AV_FRAME_FLAG_INTERLACED) ? 1 : 0;
    const int queued = s->depth > 0;
    int ret;

    if (s->hw) {
        ret = vmx1_feed_device(avctx, frame);
        if (ret != VMXCUDA_OK) {
            av_log(avctx, AV_LOG_ERROR, "vmx1: encode failed (%d)\n", ret);
            return AVERROR_EXTERNAL;
        }
        return 0;
    }

    switch (frame->format) {
    case AV_PIX_FMT_YUV422P:
    case AV_PIX_FMT_YUVA422P:
    case AV_PIX_FMT_YUV422P10: {
        const uint8_t* data[4] = { frame->data[0], frame->data[1], frame->data[2],
                                   s->planes == 4 ? frame->data[3] : NULL };
        const int stride[4] = { frame->linesize[0], frame->linesize[1], frame->linesize[2],
                                s->planes == 4 ? frame->linesize[3] : 0 };
        const int bytes = frame->format == AV_PIX_FMT_YUV422P10 ? 2 : 1;
        ret = queued ? vmx_cuda_encode_submit_planes(s->inst, bytes, data, stride, il)
                     : vmx_cuda_encode_from_planes(s->inst, bytes, data, stride, il);
        break;
    }
    case AV_PIX_FMT_P216:
        /* The host planes are read during the call, so the next frame may
         * refill them as soon as it returns. */
        ret = vmx1_fill_p216(s, frame);
        if (!ret)
            ret = queued ? vmx_cuda_encode_submit_planar(s->inst, il)
                         : vmx_cuda_encode_planar(s->inst, il);
        break;
    case AV_PIX_FMT_UYVY422:
    case AV_PIX_FMT_YUYV422:
    case AV_PIX_FMT_BGRA:
    case AV_PIX_FMT_BGR0: {
        const int fmt = frame->format == AV_PIX_FMT_UYVY422 ? VMXCUDA_FMT_UYVY :
                        frame->format == AV_PIX_FMT_YUYV422 ? VMXCUDA_FMT_YUY2 :
                        frame->format == AV_PIX_FMT_BGRA    ? VMXCUDA_FMT_BGRA :
                                                              VMXCUDA_FMT_BGRX;
        ret = queued ? vmx_cuda_encode_submit_packed(s->inst, fmt, frame->data[0],
                                                     frame->linesize[0], il)
                     : vmx1_encode_packed(s->inst, frame);
        break;
    }
    default:
        return AVERROR(EINVAL);
    }
    if (ret != VMXCUDA_OK) {
        av_log(avctx, AV_LOG_ERROR, "vmx1: encode failed (%d)\n", ret);
        return AVERROR_EXTERNAL;
    }
    return 0;
}

/* Copy the timestamps and user data a packet inherits from its frame. */
static int vmx1_packet_props(AVCodecContext* avctx, AVPacket* pkt, const AVFrame* frame)
{
    pkt->pts = pkt->dts = frame->pts;
    pkt->duration = frame->duration;
    pkt->flags |= AV_PKT_FLAG_KEY;
    return ff_encode_reordered_opaque(avctx, pkt, frame);
}

static int vmx1_receive_packet_inner(AVCodecContext* avctx, AVPacket* pkt)
{
    VMX1Context* s = avctx->priv_data;
    AVFrame* src;
    int ret, n = 0;

    if (!s->depth) {
        if ((ret = ff_encode_get_frame(avctx, s->scratch)) < 0) return ret;
        ret = vmx1_feed(avctx, s->scratch);
        if (ret >= 0)
            ret = ff_get_encode_buffer(avctx, pkt,
                                       (size_t)avctx->width * avctx->height * 4, 0);
        if (ret >= 0) {
            n = vmx_cuda_save(s->inst, pkt->data, pkt->size);
            if (n <= 0) {
                av_log(avctx, AV_LOG_ERROR, "vmx1: frame does not fit the output buffer\n");
                ret = AVERROR(ENOMEM);
            } else {
                av_shrink_packet(pkt, n);
                ret = vmx1_packet_props(avctx, pkt, s->scratch);
            }
        }
        av_frame_unref(s->scratch);
        return ret;
    }

    /* Keep the queue full; only once it is, or the input has ended, is there
     * a packet to hand back. */
    while (!s->draining && vmx_cuda_encode_in_flight(s->inst) < s->depth) {
        ret = ff_encode_get_frame(avctx, s->scratch);
        if (ret == AVERROR_EOF) { s->draining = 1; break; }
        if (ret == AVERROR(EAGAIN)) break;
        if (ret < 0) return ret;
        ret = vmx1_feed(avctx, s->scratch);
        if (ret < 0) { av_frame_unref(s->scratch); return ret; }
        av_frame_unref(s->queue[s->qtail]);
        if (s->hw) {
            /* The device reads the caller's own frame, so it has to stay held
             * until its packet comes back: released here, the pool could hand
             * the same memory to the next producer mid-encode. */
            av_frame_move_ref(s->queue[s->qtail], s->scratch);
            ret = 0;
        } else {
            /* The pixels are in the codec's own memory now, so give the buffer
             * straight back and keep only what the packet inherits. Holding
             * async_depth frames instead makes the allocator fault in a fresh
             * buffer for every frame, which cost more than the queue gained. */
            ret = av_frame_copy_props(s->queue[s->qtail], s->scratch);
            av_frame_unref(s->scratch);
        }
        if (ret < 0) return ret;
        s->qtail = (s->qtail + 1) % s->depth;
    }
    if (!vmx_cuda_encode_in_flight(s->inst))
        return s->draining ? AVERROR_EOF : AVERROR(EAGAIN);
    if (!s->draining && vmx_cuda_encode_in_flight(s->inst) < s->depth)
        return AVERROR(EAGAIN);

    src = s->queue[s->qhead];
    if ((ret = ff_get_encode_buffer(avctx, pkt, (size_t)avctx->width * avctx->height * 4,
                                    0)) < 0)
        return ret;
    if (vmx_cuda_encode_retrieve(s->inst, pkt->data, pkt->size, &n) != VMXCUDA_OK || n <= 0) {
        av_log(avctx, AV_LOG_ERROR, "vmx1: frame does not fit the output buffer\n");
        return AVERROR(ENOMEM);
    }
    av_shrink_packet(pkt, n);
    ret = vmx1_packet_props(avctx, pkt, src);
    av_frame_unref(src);
    s->qhead = (s->qhead + 1) % s->depth;
    return ret;
}

static int vmx1_receive_packet(AVCodecContext* avctx, AVPacket* pkt)
{
#if CONFIG_FFNVCODEC
    VMX1Context* s = avctx->priv_data;
    if (s->hw) {
        int ret = vmx1_push_context(avctx);
        if (ret < 0) return ret;
        ret = vmx1_receive_packet_inner(avctx, pkt);
        vmx1_pop_context(avctx);
        return ret;
    }
#endif
    return vmx1_receive_packet_inner(avctx, pkt);
}

static av_cold int vmx1_encode_close(AVCodecContext* avctx)
{
    VMX1Context* s = avctx->priv_data;
    vmx1_queue_free(s);
#if CONFIG_FFNVCODEC
    /* What the instance frees belongs to the frames' context, as what it
     * allocated did. */
    if (s->hw && s->inst && vmx1_push_context(avctx) == 0) {
        vmx_cuda_destroy(s->inst);
        vmx1_pop_context(avctx);
        s->inst = NULL;
    }
#endif
    vmx_cuda_destroy(s->inst);
    s->inst = NULL;
    return 0;
}

#define OFFSET(x) offsetof(VMX1Context, x)
#define VE AV_OPT_FLAG_VIDEO_PARAM | AV_OPT_FLAG_ENCODING_PARAM
static const AVOption vmx1_encode_options[] = {
    { "quality", "VMX quality 0..100 (snapped to the preset table)", OFFSET(quality),
      AV_OPT_TYPE_INT, { .i64 = 80 }, 0, 100, VE },
    { "profile", "VMX profile (33 LQ, 66 SQ, 99 HQ, 133/166/199 OMT)", OFFSET(profile),
      AV_OPT_TYPE_INT, { .i64 = VMXCUDA_PROFILE_HQ }, 0, 255, VE },
    /* Encoding defaults to one frame at a time: through FFmpeg the encode is
     * host-bound, so a queue gains 8% at 1080p and loses 12-16% at 2160p with
     * alpha or 10 bits, where FFmpeg's own source handling already takes most
     * of the frame. A caller that can feed it faster, as the library bench
     * does, gains 2.3-3.2x; raise it then. Decoding defaults to 3. */
    { "async_depth", "frames in flight (1 = one at a time, no added delay)",
      OFFSET(async_depth), AV_OPT_TYPE_INT, { .i64 = 1 }, 1, VMX1_MAX_DEPTH, VE },
    { "backend", "cpu or cuda", OFFSET(backend), AV_OPT_TYPE_INT,
      { .i64 = VMXCUDA_BACKEND_CUDA }, -1, VMXCUDA_BACKEND_CUDA, VE, "backend" },
    { "cpu", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = VMXCUDA_BACKEND_CPU }, 0, 0, VE, "backend" },
    { "cuda", NULL, 0, AV_OPT_TYPE_CONST, { .i64 = VMXCUDA_BACKEND_CUDA }, 0, 0, VE, "backend" },
    { NULL }
};

static const AVClass vmx1_encode_class = {
    .class_name = "vmx_cuda",
    .item_name = av_default_item_name,
    .option = vmx1_encode_options,
    .version = LIBAVUTIL_VERSION_INT,
};

static const FFCodecDefault vmx1_encode_defaults[] = { { NULL } };

#if CONFIG_FFNVCODEC
static const AVCodecHWConfigInternal* const vmx1_enc_hw_configs[] = {
    HW_CONFIG_ENCODER_FRAMES(CUDA, CUDA),
    HW_CONFIG_ENCODER_DEVICE(NONE, CUDA),
    NULL,
};
#endif

const FFCodec ff_vmx_cuda_encoder = {
    .p.name         = "vmx_cuda",
    .p.wrapper_name = "cuda",
    CODEC_LONG_NAME("nvVMX encoder for Open Media Transport VMX1"),
    .p.type         = AVMEDIA_TYPE_VIDEO,
    .p.id           = AV_CODEC_ID_VMX1,
    .p.capabilities = AV_CODEC_CAP_DR1 | AV_CODEC_CAP_DELAY |
                      AV_CODEC_CAP_ENCODER_REORDERED_OPAQUE,
    .p.priv_class   = &vmx1_encode_class,
    .priv_data_size = sizeof(VMX1Context),
    .init           = vmx1_encode_init,
    FF_CODEC_RECEIVE_PACKET_CB(vmx1_receive_packet),
    .close          = vmx1_encode_close,
    .defaults       = vmx1_encode_defaults,
    /* AV_PIX_FMT_CUDA comes last so a software frame never negotiates its way
     * onto the hardware path; it is reached by a caller handing the encoder a
     * CUDA frames context, which also says what the frames hold. */
    CODEC_PIXFMTS(AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUVA422P, AV_PIX_FMT_YUV422P10,
                  AV_PIX_FMT_UYVY422, AV_PIX_FMT_YUYV422, AV_PIX_FMT_BGRA,
                  AV_PIX_FMT_BGR0, AV_PIX_FMT_P216
#if CONFIG_FFNVCODEC
                  , AV_PIX_FMT_CUDA
#endif
                  ),
#if CONFIG_FFNVCODEC
    .hw_configs     = vmx1_enc_hw_configs,
#endif
    .caps_internal  = FF_CODEC_CAP_INIT_CLEANUP,
};
