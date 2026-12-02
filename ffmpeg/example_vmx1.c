/*
 * example_vmx1 -- minimal encode/decode example for the FFmpeg vmx1 wrapper.
 *
 * Uses only the public libavcodec/libavutil API: builds a synthetic 4:2:2
 * frame, encodes it with the vmx1 encoder, decodes the packet with the vmx1
 * decoder and reports PSNR. Mirrors what an application or a demuxer would do.
 *
 * Build (after applying ffmpeg/apply.sh and building FFmpeg with vmx1):
 *
 *   cc -o example_vmx1 example_vmx1.c \
 *      $(pkg-config --cflags --libs libavcodec libavutil) \
 *      -L/path/to/nvvmx/build -lnvvmx -Wl,-rpath,/path/to/nvvmx/build
 */
#include <libavcodec/avcodec.h>
#include "nvvmx.h"
#include <libavutil/frame.h>
#include <libavutil/imgutils.h>
#include <libavutil/opt.h>

#include <math.h>
#include <stdio.h>
#include <string.h>

#define WIDTH 1920
#define HEIGHT 1080

static void fill_frame(AVFrame* f)
{
    for (int p = 0; p < 3; p++) {
        int w = p == 0 ? WIDTH : WIDTH / 2;
        int scale = p == 0 ? 0 : 128;
        for (int y = 0; y < HEIGHT; y++) {
            uint8_t* row = f->data[p] + (size_t)y * f->linesize[p];
            for (int x = 0; x < w; x++) {
                double v = scale + 90.0 * sin((x + (p ? y : 0)) * 0.013) *
                                      cos((y - (p ? x : 0)) * 0.009);
                row[x] = (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
            }
        }
    }
}

int main(int argc, char** argv)
{
    int ret;
    /* optional backend selection: cpu or cuda */
    int backend = -1;
    if (argc > 1) {
        if (!strcmp(argv[1], "cpu")) backend = VMXCUDA_BACKEND_CPU;
        else if (!strcmp(argv[1], "cuda")) backend = VMXCUDA_BACKEND_CUDA;
        else {
            fprintf(stderr, "usage: %s [cpu|cuda]\n", argv[0]);
            return 2;
        }
    }
    const AVCodec* encCodec = avcodec_find_encoder_by_name("vmx_cuda");
    const AVCodec* decCodec = avcodec_find_decoder_by_name("vmx_cuda");
    if (!encCodec || !decCodec) {
        fprintf(stderr, "vmx_cuda codec not found; apply ffmpeg/apply.sh and rebuild\n");
        return 1;
    }

    // ---- encoder
    AVCodecContext* ec = avcodec_alloc_context3(encCodec);
    ec->width = WIDTH;
    ec->height = HEIGHT;
    ec->time_base = (AVRational){ 1, 60 };
    ec->framerate = (AVRational){ 60, 1 };
    ec->pix_fmt = AV_PIX_FMT_YUV422P;
    av_opt_set_int(ec->priv_data, "quality", 80, 0);
    if (backend >= 0) av_opt_set_int(ec->priv_data, "backend", backend, 0);
    if ((ret = avcodec_open2(ec, encCodec, NULL)) < 0) {
        fprintf(stderr, "encoder open failed: %d\n", ret);
        return 1;
    }

    AVFrame* in = av_frame_alloc();
    in->format = AV_PIX_FMT_YUV422P;
    in->width = WIDTH;
    in->height = HEIGHT;
    av_frame_get_buffer(in, 0);
    fill_frame(in);

    AVPacket* pkt = av_packet_alloc();
    if ((ret = avcodec_send_frame(ec, in)) < 0 ||
        (ret = avcodec_receive_packet(ec, pkt)) < 0) {
        fprintf(stderr, "encode failed: %d\n", ret);
        return 1;
    }
    printf("encoded %dx%d -> %d bytes (%.2f Mbit at 60 fps)\n", WIDTH, HEIGHT, pkt->size,
           pkt->size * 8.0 * 60 / 1e6);

    // ---- decoder
    AVCodecContext* dc = avcodec_alloc_context3(decCodec);
    dc->width = WIDTH;
    dc->height = HEIGHT;
    dc->pix_fmt = AV_PIX_FMT_YUV422P;
    if (backend >= 0) av_opt_set_int(dc->priv_data, "backend", backend, 0);
    if ((ret = avcodec_open2(dc, decCodec, NULL)) < 0) {
        fprintf(stderr, "decoder open failed: %d\n", ret);
        return 1;
    }
    if ((ret = avcodec_send_packet(dc, pkt)) < 0) {
        fprintf(stderr, "decode send failed: %d\n", ret);
        return 1;
    }
    AVFrame* out = av_frame_alloc();
    if ((ret = avcodec_receive_frame(dc, out)) < 0) {
        fprintf(stderr, "decode failed: %d\n", ret);
        return 1;
    }

    // ---- compare
    double se = 0;
    long n = 0;
    int maxDiff = 0;
    for (int p = 0; p < 3; p++) {
        int w = p == 0 ? WIDTH : WIDTH / 2;
        for (int y = 0; y < HEIGHT; y++) {
            const uint8_t* a = in->data[p] + (size_t)y * in->linesize[p];
            const uint8_t* b = out->data[p] + (size_t)y * out->linesize[p];
            for (int x = 0; x < w; x++) {
                int d = (int)a[x] - (int)b[x];
                if (d < 0) d = -d;
                if (d > maxDiff) maxDiff = d;
                se += (double)d * d;
                n++;
            }
        }
    }
    double mse = se / (double)n;
    double psnr = mse == 0 ? 99.0 : 10.0 * log10(255.0 * 255.0 / mse);
    printf("decoded %dx%d %s, psnr %.2f dB, max diff %d\n", out->width, out->height,
           av_get_pix_fmt_name(out->format), psnr, maxDiff);

    int ok = psnr > 38.0 && out->width == WIDTH && out->height == HEIGHT;

    av_frame_free(&out);
    av_packet_free(&pkt);
    av_frame_free(&in);
    avcodec_free_context(&dc);
    avcodec_free_context(&ec);
    printf(ok ? "OK\n" : "FAILED\n");
    return ok ? 0 : 1;
}
