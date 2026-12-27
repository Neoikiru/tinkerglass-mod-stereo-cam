/*
 * test_host.c — Host ASan + UBSan unit tests for stereo_cam pure-C components:
 *   1. fast_math.h  (fast_sinf, fast_cosf, fast_roundi)
 *   2. nv12_jpeg.h  (NV12 -> Baseline YUV 4:2:0 JPEG encoder + bounds/overflow safety)
 *   3. stereo_wire.h (protocol constants, packed struct sizes, ctrl.shm ABI, endianness)
 *
 * SPDX-License-Identifier: AGPL-3.0-or-later
 */
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fast_math.h"
#include "nv12_jpeg.h"
#include "stereo_wire.h"

static int g_checks = 0;

#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        g_checks++;                                                          \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s — ", __FILE__, __LINE__, #cond); \
            fprintf(stderr, __VA_ARGS__);                                    \
            fprintf(stderr, "\n");                                           \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

/* ---- 1. Pure-C trig & rounding (fast_math.h) ---- */
static void test_fast_math(void) {
    const float PI = 3.14159265358979323846f;
    const float max_tol = 0.002f;
    float max_sin_err = 0.0f;
    float max_cos_err = 0.0f;

    const int steps = 10000;
    for (int i = 0; i <= steps; i++) {
        float x = -4.0f * PI + (8.0f * PI) * ((float)i / (float)steps);
        float s_err = fabsf(fast_sinf(x) - sinf(x));
        float c_err = fabsf(fast_cosf(x) - cosf(x));
        if (s_err > max_sin_err) max_sin_err = s_err;
        if (c_err > max_cos_err) max_cos_err = c_err;
        CHECK(s_err < max_tol, "fast_sinf(%f) err=%f >= %f", x, s_err, max_tol);
        CHECK(c_err < max_tol, "fast_cosf(%f) err=%f >= %f", x, c_err, max_tol);
    }

    /* Key angles & symmetry */
    CHECK(fabsf(fast_sinf(0.0f)) < 1e-6f, "fast_sinf(0)");
    CHECK(fabsf(fast_cosf(0.0f) - 1.0f) < max_tol, "fast_cosf(0)");
    CHECK(fabsf(fast_sinf(PI * 0.5f) - 1.0f) < max_tol, "fast_sinf(pi/2)");
    CHECK(fabsf(fast_sinf(-PI * 0.5f) + 1.0f) < max_tol, "fast_sinf(-pi/2)");
    CHECK(fabsf(fast_cosf(PI) + 1.0f) < max_tol, "fast_cosf(pi)");
    CHECK(fabsf(fast_sinf(-1.234f) + fast_sinf(1.234f)) < 1e-5f, "sin odd symmetry");
    CHECK(fabsf(fast_cosf(-1.234f) - fast_cosf(1.234f)) < 1e-4f, "cos even symmetry");

    /* fast_roundi */
    CHECK(fast_roundi(0.0f) == 0, "round(0)");
    CHECK(fast_roundi(0.49f) == 0, "round(0.49)");
    CHECK(fast_roundi(0.5f) == 1, "round(0.5)");
    CHECK(fast_roundi(0.51f) == 1, "round(0.51)");
    CHECK(fast_roundi(-0.49f) == 0, "round(-0.49)");
    CHECK(fast_roundi(-0.5f) == -1, "round(-0.5)");
    CHECK(fast_roundi(-0.51f) == -1, "round(-0.51)");
    CHECK(fast_roundi(123.6f) == 124, "round(123.6)");
    CHECK(fast_roundi(-123.6f) == -124, "round(-123.6)");
    CHECK(fast_roundi(1279.4f) == 1279, "round(1279.4)");
    CHECK(fast_roundi(-1279.6f) == -1280, "round(-1279.6)");

    printf("  [PASS] fast_math: max_sin_err=%.6f max_cos_err=%.6f across [-4pi, +4pi]\n",
           max_sin_err, max_cos_err);
}

/* ---- 2. Pure-C NV12 -> JPEG encoder (nv12_jpeg.h) ---- */
static uint8_t *make_nv12_textured(uint32_t w, uint32_t h) {
    size_t y_sz = (size_t)w * (size_t)h;
    size_t uv_sz = (size_t)w * (size_t)(h / 2u);
    uint8_t *buf = (uint8_t *)malloc(y_sz + uv_sz);
    CHECK(buf != NULL, "malloc nv12 %ux%u", w, h);

    /* Mix of gradients, high-contrast checkerboard, and flat bands to hit both
     * flat-block early-out, full AAN DCT, and 0xFF byte-stuffing paths. */
    for (uint32_t y = 0; y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            uint8_t val;
            if (y < 16 && x < 16) {
                val = 16; /* flat dark block */
            } else if (y < 16 && x < 32) {
                val = 235; /* flat bright block */
            } else if (((x >> 2) ^ (y >> 2)) & 1u) {
                val = (uint8_t)((x * 7u + y * 13u) & 0xFFu);
            } else {
                val = (uint8_t)(((x * 255u) / (w > 1 ? w - 1 : 1)) ^ ((y * 3u) & 0x3Fu));
            }
            buf[(size_t)y * w + x] = val;
        }
    }
    uint8_t *uv = buf + y_sz;
    for (uint32_t y = 0; y < h / 2u; y++) {
        for (uint32_t x = 0; x < w; x += 2) {
            if (y < 8 && x < 16) {
                uv[(size_t)y * w + x]     = 128; /* flat neutral chroma */
                uv[(size_t)y * w + x + 1] = 128;
            } else {
                uv[(size_t)y * w + x]     = (uint8_t)(64u + ((x * 3u + y * 5u) & 0x7Fu));
                uv[(size_t)y * w + x + 1] = (uint8_t)(64u + ((x * 5u + y * 7u) & 0x7Fu));
            }
        }
    }
    return buf;
}

static uint8_t *make_nv12_flat(uint32_t w, uint32_t h, uint8_t Y, uint8_t U, uint8_t V) {
    size_t y_sz = (size_t)w * (size_t)h;
    size_t uv_sz = (size_t)w * (size_t)(h / 2u);
    uint8_t *buf = (uint8_t *)malloc(y_sz + uv_sz);
    CHECK(buf != NULL, "malloc flat nv12 %ux%u", w, h);
    memset(buf, Y, y_sz);
    uint8_t *uv = buf + y_sz;
    for (size_t i = 0; i < uv_sz; i += 2) {
        uv[i]     = U;
        uv[i + 1] = V;
    }
    return buf;
}

static void verify_jpeg_structure(const uint8_t *jpg, size_t len, uint32_t w, uint32_t h) {
    CHECK(len > 100, "jpeg too small: %zu", len);
    /* SOI */
    CHECK(jpg[0] == 0xFF && jpg[1] == 0xD8, "missing SOI marker");
    /* APP0 JFIF */
    CHECK(jpg[2] == 0xFF && jpg[3] == 0xE0, "missing APP0 marker");
    CHECK(memcmp(jpg + 6, "JFIF\0", 5) == 0, "missing JFIF signature");
    /* EOI */
    CHECK(jpg[len - 2] == 0xFF && jpg[len - 1] == 0xD9, "missing EOI marker");

    /* Locate SOF0 (0xFF 0xC0) in header and verify coded width/height */
    int found_sof0 = 0;
    size_t pos = 2;
    while (pos + 4 <= len) {
        if (jpg[pos] != 0xFF) break;
        uint8_t marker = jpg[pos + 1];
        if (marker == 0xDA) break; /* SOS starts entropy-coded data */
        uint16_t seg_len = (uint16_t)((jpg[pos + 2] << 8) | jpg[pos + 3]);
        CHECK(seg_len >= 2 && pos + 2 + seg_len <= len, "invalid segment length at %zu", pos);
        if (marker == 0xC0) {
            CHECK(seg_len >= 17, "SOF0 too short");
            uint16_t coded_h = (uint16_t)((jpg[pos + 5] << 8) | jpg[pos + 6]);
            uint16_t coded_w = (uint16_t)((jpg[pos + 7] << 8) | jpg[pos + 8]);
            CHECK(coded_w == w && coded_h == h, "SOF0 dims %ux%u != %ux%u", coded_w, coded_h, w, h);
            found_sof0 = 1;
        }
        pos += 2 + seg_len;
    }
    CHECK(found_sof0 == 1, "SOF0 marker not found in JPEG header");
}

static void test_nv12_jpeg_case(const nv12_jpeg_enc_t *enc, const uint8_t *nv12,
                                uint32_t w, uint32_t h, const char *label) {
    size_t cap = (size_t)w * (size_t)h * 2u + 4096u;
    uint8_t *out = (uint8_t *)malloc(cap);
    CHECK(out != NULL, "malloc jpeg out");

    size_t n = nv12_encode_jpeg(enc, nv12, w, h, out, cap);
    verify_jpeg_structure(out, n, w, h);

    /* Exact-capacity allocation under ASan: must succeed with 0 overrun */
    uint8_t *exact = (uint8_t *)malloc(n);
    CHECK(exact != NULL, "malloc exact");
    size_t n2 = nv12_encode_jpeg(enc, nv12, w, h, exact, n);
    CHECK(n2 == n, "%s exact-fit encode size mismatch (%zu vs %zu)", label, n2, n);
    CHECK(memcmp(out, exact, n) == 0, "%s deterministic output mismatch", label);
    free(exact);

    /* Small / truncated output buffers under ASan: must cleanly return 0, never overrun */
    const size_t small_caps[] = { 0, 1, 2, 19, 20, 64, 256, 600, n - 2, n - 1 };
    for (size_t i = 0; i < sizeof(small_caps) / sizeof(small_caps[0]); i++) {
        size_t sc = small_caps[i];
        uint8_t *tiny = (uint8_t *)malloc(sc > 0 ? sc : 1);
        CHECK(tiny != NULL, "malloc tiny %zu", sc);
        size_t r = nv12_encode_jpeg(enc, nv12, w, h, tiny, sc);
        CHECK(r == 0, "%s expected 0 on small cap=%zu (full=%zu), got %zu", label, sc, n, r);
        free(tiny);
    }

    free(out);
    printf("  [PASS] nv12_jpeg (%s %ux%u): %zu bytes, exact-fit & %zu small-cap guards OK\n",
           label, w, h, n, sizeof(small_caps) / sizeof(small_caps[0]));
}

static void test_nv12_jpeg(void) {
    nv12_jpeg_enc_t enc_q75, enc_q20, enc_q95, enc_clamped_lo, enc_clamped_hi;
    nv12_jpeg_init(&enc_q75, 75);
    nv12_jpeg_init(&enc_q20, 20);
    nv12_jpeg_init(&enc_q95, 95);
    nv12_jpeg_init(&enc_clamped_lo, 0);
    nv12_jpeg_init(&enc_clamped_hi, 150);

    /* 64x64 textured and flat */
    uint8_t *tex64 = make_nv12_textured(64, 64);
    uint8_t *flat64 = make_nv12_flat(64, 64, 16, 128, 128);
    test_nv12_jpeg_case(&enc_q75, tex64, 64, 64, "textured");
    test_nv12_jpeg_case(&enc_q75, flat64, 64, 64, "flat");

    /* Quality monotonic sanity on textured 64x64 */
    uint8_t qbuf[32768];
    size_t n_lo = nv12_encode_jpeg(&enc_q20, tex64, 64, 64, qbuf, sizeof qbuf);
    size_t n_hi = nv12_encode_jpeg(&enc_q95, tex64, 64, 64, qbuf, sizeof qbuf);
    CHECK(n_lo > 100 && n_hi > n_lo, "Q95 (%zu) should exceed Q20 (%zu)", n_hi, n_lo);

    /* Clamped quality levels still produce valid JPEGs */
    size_t n_cl_lo = nv12_encode_jpeg(&enc_clamped_lo, tex64, 64, 64, qbuf, sizeof qbuf);
    verify_jpeg_structure(qbuf, n_cl_lo, 64, 64);
    size_t n_cl_hi = nv12_encode_jpeg(&enc_clamped_hi, tex64, 64, 64, qbuf, sizeof qbuf);
    verify_jpeg_structure(qbuf, n_cl_hi, 64, 64);

    /* 464x360 textured (exercises non-multiple-of-16 height edge MCU clamping: 360 % 16 == 8) */
    uint8_t *tex464 = make_nv12_textured(464, 360);
    test_nv12_jpeg_case(&enc_q75, tex464, 464, 360, "textured-edge-mcu");

    /* 640x360 textured (production scale=2 resolution) */
    uint8_t *tex640 = make_nv12_textured(640, 360);
    test_nv12_jpeg_case(&enc_q75, tex640, 640, 360, "scale2-640x360");

    /* Invalid parameter handling */
    CHECK(nv12_encode_jpeg(NULL, tex64, 64, 64, qbuf, sizeof qbuf) == 0, "NULL enc");
    CHECK(nv12_encode_jpeg(&enc_q75, NULL, 64, 64, qbuf, sizeof qbuf) == 0, "NULL nv12");
    CHECK(nv12_encode_jpeg(&enc_q75, tex64, 64, 64, NULL, sizeof qbuf) == 0, "NULL out");
    CHECK(nv12_encode_jpeg(&enc_q75, tex64, 63, 64, qbuf, sizeof qbuf) == 0, "odd w");
    CHECK(nv12_encode_jpeg(&enc_q75, tex64, 64, 63, qbuf, sizeof qbuf) == 0, "odd h");
    CHECK(nv12_encode_jpeg(&enc_q75, tex64, 0, 64, qbuf, sizeof qbuf) == 0, "w=0");
    CHECK(nv12_encode_jpeg(&enc_q75, tex64, 64, 0, qbuf, sizeof qbuf) == 0, "h=0");
    CHECK(nv12_encode_jpeg(&enc_q75, tex64, 65536, 64, qbuf, sizeof qbuf) == 0, "w>65535");

    free(tex64);
    free(flat64);
    free(tex464);
    free(tex640);
}

/* ---- 3. Protocol structs, ABI sizes & endianness (stereo_wire.h) ---- */
static void test_stereo_wire(void) {
    /* Packed wire edge size (6 * int16 + 2 * uint8 = 14 bytes) */
    CHECK(sizeof(stereo_edge3d_t) == 14u, "sizeof(stereo_edge3d_t)=%zu != 14", sizeof(stereo_edge3d_t));
    CHECK(offsetof(stereo_edge3d_t, ax_mm) == 0u, "ax_mm offset");
    CHECK(offsetof(stereo_edge3d_t, bx_mm) == 6u, "bx_mm offset");
    CHECK(offsetof(stereo_edge3d_t, col) == 12u, "col offset");
    CHECK(offsetof(stereo_edge3d_t, pad) == 13u, "pad offset");

    /* Protocol header & body sizes */
    CHECK(STEREO_WIRE_VERSION == 1u, "wire version");
    CHECK(STEREO_DEFAULT_PORT == 47900u, "default port");
    CHECK(STEREO_HELO_BODY == 16u, "HELO body");
    CHECK(STEREO_INFO_BODY == 16u, "INFO body");
    CHECK(STEREO_IMUS_BODY == 32u, "IMUS body");
    CHECK(STEREO_FRAM_HEAD == 32u, "FRAM head");
    CHECK(STEREO_MSH3_HEAD == 132u, "MSH3 head");
    CHECK(STEREO_MMAP_HEAD == 4u, "MMAP head");
    CHECK(STEREO_MPOS_BODY == 16u, "MPOS body");
    CHECK(STEREO_CAM2_BODY == 128u, "CAM2 body");
    CHECK(STEREO_MAX_FRAME_BYTES == 1382400u, "max frame bytes");
    CHECK(STEREO_MAX_RECORD == 4u + 32u + 1382400u, "max record bytes");

    /* Flag bits must not collide */
    uint32_t low_flags = STEREO_FLAG_LUMA_ONLY | STEREO_FLAG_JPEG | STEREO_FLAG_CFG_MODE;
    uint32_t minimap_bits = STEREO_INFO_MINIMAP_MASK << STEREO_INFO_MINIMAP_SHIFT;
    CHECK((low_flags & minimap_bits) == 0u, "low flags overlap minimap bits");
    CHECK((low_flags & STEREO_INFO_CROSSHAIR_BIT) == 0u, "low flags overlap crosshair bit");
    CHECK((minimap_bits & STEREO_INFO_CROSSHAIR_BIT) == 0u, "minimap overlaps crosshair bit");

    /* ctrl.shm double-buffer capacities */
    stereo_ctrl_t ctrl;
    memset(&ctrl, 0, sizeof ctrl);
    CHECK(sizeof(ctrl.hud_slot) / sizeof(ctrl.hud_slot[0]) == 2u, "hud_slot double-buffered");
    CHECK(sizeof(ctrl.hud_slot[0].edges) / sizeof(ctrl.hud_slot[0].edges[0]) == STEREO_MAX_EDGES,
          "hud_slot edges cap");
    CHECK(sizeof(ctrl.mmap_slot) / sizeof(ctrl.mmap_slot[0]) == 2u, "mmap_slot double-buffered");
    CHECK(sizeof(ctrl.mmap_slot[0].edges) / sizeof(ctrl.mmap_slot[0].edges[0]) == STEREO_MAX_MMAP_EDGES,
          "mmap_slot edges cap");
    CHECK(sizeof(ctrl.cam2) / sizeof(ctrl.cam2[0]) == 2u, "cam2 2 eyes");
    CHECK(sizeof(stereo_ipc_hdr_t) >= 36u, "stereo_ipc_hdr_t size");

    /* Endianness helpers */
    uint8_t b4[4];
    put_be32(b4, 0x01020304u);
    CHECK(b4[0] == 0x01 && b4[1] == 0x02 && b4[2] == 0x03 && b4[3] == 0x04, "put_be32 bytes");
    CHECK(get_be32(b4) == 0x01020304u, "get_be32 roundtrip");

    put_be32(b4, 0xDEADBEEFu);
    CHECK(get_be32(b4) == 0xDEADBEEFu, "get_be32 0xDEADBEEF");
    put_be32(b4, 0u);
    CHECK(get_be32(b4) == 0u, "get_be32 0");
    put_be32(b4, 0xFFFFFFFFu);
    CHECK(get_be32(b4) == 0xFFFFFFFFu, "get_be32 max");

    uint8_t b8[8];
    put_be64(b8, 0x0102030405060708ULL);
    CHECK(b8[0] == 0x01 && b8[1] == 0x02 && b8[2] == 0x03 && b8[3] == 0x04 &&
          b8[4] == 0x05 && b8[5] == 0x06 && b8[6] == 0x07 && b8[7] == 0x08, "put_be64 bytes");

    /* IEEE-754 big-endian float: -1.5f == 0xBFC00000 */
    put_bef32(b4, -1.5f);
    CHECK(b4[0] == 0xBF && b4[1] == 0xC0 && b4[2] == 0x00 && b4[3] == 0x00, "put_bef32(-1.5f)");
    uint32_t u = get_be32(b4);
    float f_back = 0.0f;
    memcpy(&f_back, &u, 4);
    CHECK(f_back == -1.5f, "put_bef32 roundtrip");

    printf("  [PASS] stereo_wire: edge3d=%zuB, ctrl=%zuB, endianness & header invariants OK\n",
           sizeof(stereo_edge3d_t), sizeof(stereo_ctrl_t));
}

int main(void) {
    printf("stereo_cam host tests (ASan + UBSan):\n");
    test_fast_math();
    test_nv12_jpeg();
    test_stereo_wire();
    printf("ALL %d CHECKS PASSED\n", g_checks);
    return 0;
}
