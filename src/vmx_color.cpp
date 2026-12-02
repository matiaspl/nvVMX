/*
 * Packed <-> planar conversion for the formats OMT/VMX1 carry.
 *
 * Matches libvmx's integer colour maths so that a frame encoded here and a
 * frame encoded by libvmx have the same luma/chroma (and therefore the same
 * rate/quality behaviour).
 */
#include "vmx_internal.h"
#include "vmx_color.h"

namespace vmx {

namespace {

inline int clamp8(int v) { return v < 0 ? 0 : (v > 255 ? 255 : v); }

struct ColorSet { const ShortRGB* rgb2yuv; const short* yuv2rgb; };

ColorSet colorset(int colorSpace, int height)
{
    ColorSet c;
    bool bt601 = (colorSpace == COLORSPACE_BT601) ||
                 (colorSpace == COLORSPACE_UNDEFINED && height < 720);
    c.rgb2yuv = bt601 ? RGB_YUV_601 : RGB_YUV_709;
    c.yuv2rgb = bt601 ? YUV_RGB_601 : YUV_RGB_709;
    return c;
}

inline int mulhi(int a, int b) { return (int)(((int32_t)a * (int32_t)b) >> 16); }

} // namespace

void bgra_to_planar(const uint8_t* src, int srcStride, Plane16* y, Plane16* u,
                    Plane16* v, Plane16* a, int width, int height, int colorSpace)
{
    ColorSet cs = colorset(colorSpace, height);
    const ShortRGB& cY = cs.rgb2yuv[0];
    const ShortRGB& cU = cs.rgb2yuv[1];
    const ShortRGB& cV = cs.rgb2yuv[2];

    for (int row = 0; row < height; row++) {
        const uint8_t* s = src + (size_t)row * srcStride;
        uint16_t* dy = y->data + (size_t)row * y->stride;
        uint16_t* du = u->data + (size_t)row * u->stride;
        uint16_t* dv = v->data + (size_t)row * v->stride;
        uint16_t* da = a ? a->data + (size_t)row * a->stride : nullptr;
        for (int x = 0; x < width; x += 2) {
            const uint8_t* p0 = s + x * 4;
            const uint8_t* p1 = p0 + 4;
            int b0 = p0[0], g0 = p0[1], r0 = p0[2];
            int b1 = p1[0], g1 = p1[1], r1 = p1[2];

            dy[x + 0] = (uint16_t)clamp8(((cY.R * r0 + cY.G * g0 + cY.B * b0 + 128) >> 8) + 16);
            dy[x + 1] = (uint16_t)clamp8(((cY.R * r1 + cY.G * g1 + cY.B * b1 + 128) >> 8) + 16);

            int u0 = ((cU.R * r0 + cU.G * g0 + cU.B * b0 + 128) >> 8) + 128;
            int u1 = ((cU.R * r1 + cU.G * g1 + cU.B * b1 + 128) >> 8) + 128;
            int v0 = ((cV.R * r0 + cV.G * g0 + cV.B * b0 + 128) >> 8) + 128;
            int v1 = ((cV.R * r1 + cV.G * g1 + cV.B * b1 + 128) >> 8) + 128;
            du[x >> 1] = (uint16_t)clamp8((u0 + u1) >> 1);
            dv[x >> 1] = (uint16_t)clamp8((v0 + v1) >> 1);

            if (da) {
                da[x + 0] = p0[3];
                da[x + 1] = p1[3];
            }
        }
    }
}

void planar_to_bgra(const Plane16* y, const Plane16* u, const Plane16* v,
                    const Plane16* a, uint8_t* dst, int dstStride, int width,
                    int height, int colorSpace, int withAlpha)
{
    ColorSet cs = colorset(colorSpace, height);
    const short* t = cs.yuv2rgb;
    for (int row = 0; row < height; row++) {
        const uint16_t* sy = y->data + (size_t)row * y->stride;
        const uint16_t* su = u->data + (size_t)row * u->stride;
        const uint16_t* sv = v->data + (size_t)row * v->stride;
        const uint16_t* sa = a ? a->data + (size_t)row * a->stride : nullptr;
        uint8_t* d = dst + (size_t)row * dstStride;
        for (int x = 0; x < width; x++) {
            int yy = (sy[x] - 16) << 6;
            int uu = ((int)su[x >> 1] - 128) << 6;
            int vv = ((int)sv[x >> 1] - 128) << 6;
            int y0 = mulhi(yy, t[0]);
            int r = mulhi(vv, t[1]) + y0;
            int b = mulhi(uu << 1, t[4]) + y0;
            int g = y0 - mulhi(uu, t[2]) - mulhi(vv, t[3]);
            r = (r + 8) >> 4;
            g = (g + 8) >> 4;
            b = (b + 8) >> 4;
            d[x * 4 + 0] = (uint8_t)clamp8(b);
            d[x * 4 + 1] = (uint8_t)clamp8(g);
            d[x * 4 + 2] = (uint8_t)clamp8(r);
            d[x * 4 + 3] = (withAlpha && sa) ? (uint8_t)clamp8(sa[x]) : 255;
        }
    }
}

void uyvy_to_planar(const uint8_t* src, int srcStride, Plane16* y, Plane16* u,
                    Plane16* v, int width, int height)
{
    for (int row = 0; row < height; row++) {
        const uint8_t* s = src + (size_t)row * srcStride;
        uint16_t* dy = y->data + (size_t)row * y->stride;
        uint16_t* du = u->data + (size_t)row * u->stride;
        uint16_t* dv = v->data + (size_t)row * v->stride;
        for (int x = 0; x < width; x += 2) {
            du[x >> 1] = s[x * 2 + 0];
            dy[x + 0] = s[x * 2 + 1];
            dv[x >> 1] = s[x * 2 + 2];
            dy[x + 1] = s[x * 2 + 3];
        }
    }
}

void planar_to_uyvy(const Plane16* y, const Plane16* u, const Plane16* v,
                    const Plane16* a, uint8_t* dst, int dstStride, int width,
                    int height, int withAlpha)
{
    for (int row = 0; row < height; row++) {
        const uint16_t* sy = y->data + (size_t)row * y->stride;
        const uint16_t* su = u->data + (size_t)row * u->stride;
        const uint16_t* sv = v->data + (size_t)row * v->stride;
        uint8_t* d = dst + (size_t)row * dstStride;
        for (int x = 0; x < width; x += 2) {
            d[x * 2 + 0] = (uint8_t)clamp8(su[x >> 1]);
            d[x * 2 + 1] = (uint8_t)clamp8(sy[x + 0]);
            d[x * 2 + 2] = (uint8_t)clamp8(sv[x >> 1]);
            d[x * 2 + 3] = (uint8_t)clamp8(sy[x + 1]);
        }
        if (withAlpha && a) {
            const uint16_t* sa = a->data + (size_t)row * a->stride;
            uint8_t* da = dst + (size_t)(height + row) * dstStride;
            for (int x = 0; x < width; x++) da[x] = (uint8_t)clamp8(sa[x]);
        }
    }
}

void yuy2_to_planar(const uint8_t* src, int srcStride, Plane16* y, Plane16* u,
                    Plane16* v, int width, int height)
{
    for (int row = 0; row < height; row++) {
        const uint8_t* s = src + (size_t)row * srcStride;
        uint16_t* dy = y->data + (size_t)row * y->stride;
        uint16_t* du = u->data + (size_t)row * u->stride;
        uint16_t* dv = v->data + (size_t)row * v->stride;
        for (int x = 0; x < width; x += 2) {
            dy[x + 0] = s[x * 2 + 0];
            du[x >> 1] = s[x * 2 + 1];
            dy[x + 1] = s[x * 2 + 2];
            dv[x >> 1] = s[x * 2 + 3];
        }
    }
}

void planar_to_yuy2(const Plane16* y, const Plane16* u, const Plane16* v,
                    uint8_t* dst, int dstStride, int width, int height)
{
    for (int row = 0; row < height; row++) {
        const uint16_t* sy = y->data + (size_t)row * y->stride;
        const uint16_t* su = u->data + (size_t)row * u->stride;
        const uint16_t* sv = v->data + (size_t)row * v->stride;
        uint8_t* d = dst + (size_t)row * dstStride;
        for (int x = 0; x < width; x += 2) {
            d[x * 2 + 0] = (uint8_t)clamp8(sy[x + 0]);
            d[x * 2 + 1] = (uint8_t)clamp8(su[x >> 1]);
            d[x * 2 + 2] = (uint8_t)clamp8(sy[x + 1]);
            d[x * 2 + 3] = (uint8_t)clamp8(sv[x >> 1]);
        }
    }
}

void nv12_to_planar(const uint8_t* srcY, int srcStrideY, const uint8_t* srcUV,
                    int srcStrideUV, Plane16* y, Plane16* u, Plane16* v,
                    int width, int height)
{
    for (int row = 0; row < height; row++) {
        const uint8_t* s = srcY + (size_t)row * srcStrideY;
        uint16_t* dy = y->data + (size_t)row * y->stride;
        for (int x = 0; x < width; x++) dy[x] = s[x];
        if ((row & 1) == 0) {
            const uint8_t* suv = srcUV + (size_t)(row >> 1) * srcStrideUV;
            uint16_t* du = u->data + (size_t)row * u->stride;
            uint16_t* dv = v->data + (size_t)row * v->stride;
            for (int x = 0; x < width; x += 2) {
                du[x >> 1] = suv[x];
                dv[x >> 1] = suv[x + 1];
            }
        }
        // 4:2:0 -> 4:2:2: duplicate the chroma row vertically
        if ((row & 1) == 1) {
            memcpy(u->data + (size_t)row * u->stride,
                   u->data + (size_t)(row - 1) * u->stride, (size_t)(width / 2) * 2);
            memcpy(v->data + (size_t)row * v->stride,
                   v->data + (size_t)(row - 1) * v->stride, (size_t)(width / 2) * 2);
        }
    }
}

void p216_to_planar(const uint8_t* srcY, int srcStrideY, const uint8_t* srcUV,
                    int srcStrideUV, Plane16* y, Plane16* u, Plane16* v,
                    int width, int height)
{
    for (int row = 0; row < height; row++) {
        const uint16_t* s = (const uint16_t*)(srcY + (size_t)row * srcStrideY);
        uint16_t* dy = y->data + (size_t)row * y->stride;
        for (int x = 0; x < width; x++) dy[x] = s[x];
        const uint16_t* suv = (const uint16_t*)(srcUV + (size_t)row * srcStrideUV);
        uint16_t* du = u->data + (size_t)row * u->stride;
        uint16_t* dv = v->data + (size_t)row * v->stride;
        for (int x = 0; x < width; x += 2) {
            du[x >> 1] = suv[x];
            dv[x >> 1] = suv[x + 1];
        }
    }
}

void planar_to_p216(const Plane16* y, const Plane16* u, const Plane16* v,
                    const Plane16* a, uint8_t* dstY, int dstStrideY, uint8_t* dstUV,
                    int dstStrideUV, uint8_t* dstA, int dstStrideA, int width, int height)
{
    for (int row = 0; row < height; row++) {
        const uint16_t* sy = y->data + (size_t)row * y->stride;
        uint16_t* dy = (uint16_t*)(dstY + (size_t)row * dstStrideY);
        for (int x = 0; x < width; x++) dy[x] = sy[x];
        const uint16_t* su = u->data + (size_t)row * u->stride;
        const uint16_t* sv = v->data + (size_t)row * v->stride;
        uint16_t* duv = (uint16_t*)(dstUV + (size_t)row * dstStrideUV);
        for (int x = 0; x < width; x += 2) {
            duv[x] = su[x >> 1];
            duv[x + 1] = sv[x >> 1];
        }
        if (dstA && a) {
            const uint16_t* sa = a->data + (size_t)row * a->stride;
            uint16_t* da = (uint16_t*)(dstA + (size_t)row * dstStrideA);
            for (int x = 0; x < width; x++) da[x] = sa[x];
        }
    }
}

} // namespace vmx
