/*
 * nv12_jpeg.h — Self-contained, zero-dependency, ABI-safe NV12 -> Baseline
 * YUV 4:2:0 JPEG encoder (ITU-T T.81 / JFIF) for stereo_cam.
 *
 * Encodes directly from NV12 (Y + interleaved CbCr) in 16x16 MCUs using
 * the AAN fast 8x8 DCT and Annex K quantization/Huffman tables, with zero
 * heap allocations, zero external library calls, and strict bounds checking.
 *
 * SPDX-License-Identifier: AGPL-3.0-or-later
 */
#ifndef NV12_JPEG_H
#define NV12_JPEG_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    uint16_t code;
    uint8_t  len;
} nv12_huff_entry_t;

typedef struct {
    uint8_t  q_y_zz[64];     /* Quantization table for Y in zigzag order */
    uint8_t  q_c_zz[64];     /* Quantization table for Cb/Cr in zigzag order */
    float    fdtbl_y[64];    /* Pre-scaled 1/(8*aasf[r]*aasf[c]*q) in natural order */
    float    fdtbl_c[64];
    nv12_huff_entry_t dc_y[12];
    nv12_huff_entry_t ac_y[256];
    nv12_huff_entry_t dc_c[12];
    nv12_huff_entry_t ac_c[256];
} nv12_jpeg_enc_t;

static const uint8_t nv12_jpeg_zigzag[64] = {
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63
};

/* Standard ITU-T T.81 Annex K.1 luminance & chrominance quantization tables (natural order) */
static const uint8_t nv12_jpeg_std_q_y[64] = {
    16, 11, 10, 16,  24,  40,  51,  61,
    12, 12, 14, 19,  26,  58,  60,  55,
    14, 13, 16, 24,  40,  57,  69,  56,
    14, 17, 22, 29,  51,  87,  80,  62,
    18, 22, 37, 56,  68, 109, 103,  77,
    24, 35, 55, 64,  81, 104, 113,  92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103,  99
};

static const uint8_t nv12_jpeg_std_q_c[64] = {
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99
};

/* Standard ITU-T T.81 Annex K.3 Huffman tables */
static const uint8_t nv12_jpeg_dc_y_bits[16] = {
    0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0
};
static const uint8_t nv12_jpeg_dc_y_vals[12] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
};

static const uint8_t nv12_jpeg_dc_c_bits[16] = {
    0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0
};
static const uint8_t nv12_jpeg_dc_c_vals[12] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11
};

static const uint8_t nv12_jpeg_ac_y_bits[16] = {
    0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125
};
static const uint8_t nv12_jpeg_ac_y_vals[162] = {
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12,
    0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08,
    0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16,
    0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
    0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
    0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
    0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
    0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6,
    0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4,
    0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea,
    0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa
};

static const uint8_t nv12_jpeg_ac_c_bits[16] = {
    0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119
};
static const uint8_t nv12_jpeg_ac_c_vals[162] = {
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21,
    0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
    0xa1, 0xb1, 0xc1, 0x09, 0x23, 0x33, 0x52, 0xf0,
    0x15, 0x62, 0x72, 0xd1, 0x0a, 0x16, 0x24, 0x34,
    0xe1, 0x25, 0xf1, 0x17, 0x18, 0x19, 0x1a, 0x26,
    0x27, 0x28, 0x29, 0x2a, 0x35, 0x36, 0x37, 0x38,
    0x39, 0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
    0x59, 0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78,
    0x79, 0x7a, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8a, 0x92, 0x93, 0x94, 0x95, 0x96,
    0x97, 0x98, 0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5,
    0xa6, 0xa7, 0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4,
    0xb5, 0xb6, 0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3,
    0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2,
    0xd3, 0xd4, 0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda,
    0xe2, 0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9,
    0xea, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa
};

static inline void nv12_jpeg_build_huff(
    const uint8_t bits[16], const uint8_t *vals,
    nv12_huff_entry_t *tbl, size_t tbl_len)
{
    memset(tbl, 0, tbl_len * sizeof(*tbl));
    uint32_t code = 0;
    size_t idx = 0;
    for (int len = 1; len <= 16; len++) {
        int count = bits[len - 1];
        for (int i = 0; i < count; i++) {
            uint8_t sym = vals[idx++];
            if (sym < tbl_len) {
                tbl[sym].code = (uint16_t)code;
                tbl[sym].len  = (uint8_t)len;
            }
            code++;
        }
        code <<= 1;
    }
}

static inline void nv12_jpeg_init(nv12_jpeg_enc_t *enc, int quality) {
    static const float aasf[8] = {
        1.0f, 1.387039845f, 1.306562965f, 1.175875602f,
        1.0f, 0.785694958f, 0.541196100f, 0.275899379f
    };

    if (quality < 1) quality = 1;
    if (quality > 100) quality = 100;
    int scale = (quality < 50) ? (5000 / quality) : (200 - 2 * quality);

    uint8_t qy_nat[64], qc_nat[64];
    for (int i = 0; i < 64; i++) {
        int vy = ((int)nv12_jpeg_std_q_y[i] * scale + 50) / 100;
        int vc = ((int)nv12_jpeg_std_q_c[i] * scale + 50) / 100;
        if (vy < 1) vy = 1; else if (vy > 255) vy = 255;
        if (vc < 1) vc = 1; else if (vc > 255) vc = 255;
        qy_nat[i] = (uint8_t)vy;
        qc_nat[i] = (uint8_t)vc;
    }
    for (int i = 0; i < 64; i++) {
        enc->q_y_zz[i] = qy_nat[nv12_jpeg_zigzag[i]];
        enc->q_c_zz[i] = qc_nat[nv12_jpeg_zigzag[i]];
    }
    for (int r = 0; r < 8; r++) {
        for (int c = 0; c < 8; c++) {
            int i = r * 8 + c;
            float denom = 8.0f * aasf[r] * aasf[c];
            enc->fdtbl_y[i] = 1.0f / (denom * (float)qy_nat[i]);
            enc->fdtbl_c[i] = 1.0f / (denom * (float)qc_nat[i]);
        }
    }

    nv12_jpeg_build_huff(nv12_jpeg_dc_y_bits, nv12_jpeg_dc_y_vals, enc->dc_y, 12);
    nv12_jpeg_build_huff(nv12_jpeg_ac_y_bits, nv12_jpeg_ac_y_vals, enc->ac_y, 256);
    nv12_jpeg_build_huff(nv12_jpeg_dc_c_bits, nv12_jpeg_dc_c_vals, enc->dc_c, 12);
    nv12_jpeg_build_huff(nv12_jpeg_ac_c_bits, nv12_jpeg_ac_c_vals, enc->ac_c, 256);
}

typedef struct {
    uint8_t *out;
    size_t   pos;
    size_t   cap;
    uint64_t bitbuf;
    int      bitcnt;
    int      overflow;
} nv12_jpeg_bw_t;

static inline void nv12_bw_byte(nv12_jpeg_bw_t *bw, uint8_t b) {
    if (bw->pos < bw->cap) bw->out[bw->pos++] = b;
    else bw->overflow = 1;
}

static inline void nv12_bw_bytes(nv12_jpeg_bw_t *bw, const uint8_t *src, size_t n) {
    if (bw->pos + n <= bw->cap) {
        memcpy(bw->out + bw->pos, src, n);
        bw->pos += n;
    } else {
        bw->overflow = 1;
    }
}

static inline void nv12_bw_bits(nv12_jpeg_bw_t *bw, uint32_t bits, int nbits) {
    bw->bitbuf = (bw->bitbuf << nbits) | (uint64_t)(bits & ((1u << nbits) - 1u));
    bw->bitcnt += nbits;
    while (bw->bitcnt >= 8) {
        bw->bitcnt -= 8;
        uint8_t b = (uint8_t)(bw->bitbuf >> bw->bitcnt);
        if (bw->pos + 2 <= bw->cap) {
            bw->out[bw->pos++] = b;
            if (b == 0xFF) bw->out[bw->pos++] = 0x00;
        } else {
            bw->overflow = 1;
            bw->bitcnt = 0;
            return;
        }
    }
}

static inline void nv12_bw_flush(nv12_jpeg_bw_t *bw) {
    if (bw->bitcnt > 0) {
        int pad = 8 - bw->bitcnt;
        nv12_bw_bits(bw, (1u << pad) - 1u, pad);
    }
}

static inline int nv12_jpeg_nbits(int v) {
    unsigned u = (unsigned)(v < 0 ? -v : v);
    if (u == 0) return 0;
    return 32 - __builtin_clz(u);
}

static inline void nv12_jpeg_dct_quant_encode(
    nv12_jpeg_bw_t *bw,
    float data[64],
    const float fdtbl[64],
    const nv12_huff_entry_t *dc_tbl,
    const nv12_huff_entry_t *ac_tbl,
    int *prev_dc)
{
    /* Pass 1: AAN 1D DCT on rows */
    for (int r = 0; r < 64; r += 8) {
        float *p = data + r;
        float t0 = p[0] + p[7], t7 = p[0] - p[7];
        float t1 = p[1] + p[6], t6 = p[1] - p[6];
        float t2 = p[2] + p[5], t5 = p[2] - p[5];
        float t3 = p[3] + p[4], t4 = p[3] - p[4];

        float t10 = t0 + t3, t13 = t0 - t3;
        float t11 = t1 + t2, t12 = t1 - t2;

        p[0] = t10 + t11;
        p[4] = t10 - t11;

        float z1 = (t12 + t13) * 0.707106781f;
        p[2] = t13 + z1;
        p[6] = t13 - z1;

        t10 = t4 + t5;
        t11 = t5 + t6;
        t12 = t6 + t7;

        float z5 = (t10 - t12) * 0.382683433f;
        float z2 = 0.541196100f * t10 + z5;
        float z4 = 1.306562965f * t12 + z5;
        float z3 = t11 * 0.707106781f;

        float z11 = t7 + z3;
        float z13 = t7 - z3;

        p[5] = z13 + z2;
        p[3] = z13 - z2;
        p[1] = z11 + z4;
        p[7] = z11 - z4;
    }

    /* Pass 2: AAN 1D DCT on columns */
    for (int c = 0; c < 8; c++) {
        float *p = data + c;
        float t0 = p[0]  + p[56], t7 = p[0]  - p[56];
        float t1 = p[8]  + p[48], t6 = p[8]  - p[48];
        float t2 = p[16] + p[40], t5 = p[16] - p[40];
        float t3 = p[24] + p[32], t4 = p[24] - p[32];

        float t10 = t0 + t3, t13 = t0 - t3;
        float t11 = t1 + t2, t12 = t1 - t2;

        p[0]  = t10 + t11;
        p[32] = t10 - t11;

        float z1 = (t12 + t13) * 0.707106781f;
        p[16] = t13 + z1;
        p[48] = t13 - z1;

        t10 = t4 + t5;
        t11 = t5 + t6;
        t12 = t6 + t7;

        float z5 = (t10 - t12) * 0.382683433f;
        float z2 = 0.541196100f * t10 + z5;
        float z4 = 1.306562965f * t12 + z5;
        float z3 = t11 * 0.707106781f;

        float z11 = t7 + z3;
        float z13 = t7 - z3;

        p[40] = z13 + z2;
        p[24] = z13 - z2;
        p[8]  = z11 + z4;
        p[56] = z11 - z4;
    }

    /* Quantize into zigzag order */
    int zz[64];
    for (int i = 0; i < 64; i++) {
        int idx = nv12_jpeg_zigzag[i];
        float v = data[idx] * fdtbl[idx];
        int q = (int)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
        if (q > 1023) q = 1023;
        else if (q < -1023) q = -1023;
        zz[i] = q;
    }

    /* Encode DC coefficient */
    int diff = zz[0] - *prev_dc;
    *prev_dc = zz[0];
    if (diff == 0) {
        nv12_bw_bits(bw, dc_tbl[0].code, dc_tbl[0].len);
    } else {
        int cat = nv12_jpeg_nbits(diff);
        if (cat > 11) cat = 11;
        nv12_bw_bits(bw, dc_tbl[cat].code, dc_tbl[cat].len);
        nv12_bw_bits(bw, (uint32_t)(diff < 0 ? diff - 1 : diff), cat);
    }

    /* Find last non-zero AC coefficient */
    int last_nz = 63;
    while (last_nz > 0 && zz[last_nz] == 0) last_nz--;
    if (last_nz == 0) {
        nv12_bw_bits(bw, ac_tbl[0x00].code, ac_tbl[0x00].len); /* EOB */
        return;
    }

    /* Encode AC coefficients */
    int run = 0;
    for (int i = 1; i <= last_nz; i++) {
        int v = zz[i];
        if (v == 0) {
            run++;
        } else {
            while (run >= 16) {
                nv12_bw_bits(bw, ac_tbl[0xF0].code, ac_tbl[0xF0].len); /* ZRL */
                run -= 16;
            }
            int cat = nv12_jpeg_nbits(v);
            if (cat > 10) cat = 10;
            uint8_t sym = (uint8_t)((run << 4) | cat);
            nv12_bw_bits(bw, ac_tbl[sym].code, ac_tbl[sym].len);
            nv12_bw_bits(bw, (uint32_t)(v < 0 ? v - 1 : v), cat);
            run = 0;
        }
    }
    if (last_nz < 63) {
        nv12_bw_bits(bw, ac_tbl[0x00].code, ac_tbl[0x00].len); /* EOB */
    }
}

static inline void nv12_jpeg_write_dht(
    nv12_jpeg_bw_t *bw, uint8_t tc_th,
    const uint8_t bits[16], const uint8_t *vals, size_t nvals)
{
    uint16_t len = (uint16_t)(2 + 1 + 16 + nvals);
    uint8_t hdr[5] = {
        0xFF, 0xC4, (uint8_t)(len >> 8), (uint8_t)(len & 0xFF), tc_th
    };
    nv12_bw_bytes(bw, hdr, 5);
    nv12_bw_bytes(bw, bits, 16);
    nv12_bw_bytes(bw, vals, nvals);
}

/*
 * Encode an NV12 frame (w x h, Y plane = w*h bytes, interleaved UV = w*(h/2) bytes)
 * into a standard Baseline YUV 4:2:0 JPEG in `out` (capacity `out_cap`).
 * Returns encoded byte length (> 0) on success, or 0 on error / buffer overflow.
 */
static inline size_t nv12_encode_jpeg(
    const nv12_jpeg_enc_t *enc,
    const uint8_t *nv12, uint32_t w, uint32_t h,
    uint8_t *out, size_t out_cap)
{
    if (!enc || !nv12 || !out || w < 2 || h < 2 || (w & 1u) || (h & 1u) || w > 65535u || h > 65535u) {
        return 0;
    }

    nv12_jpeg_bw_t bw;
    bw.out = out;
    bw.pos = 0;
    bw.cap = out_cap;
    bw.bitbuf = 0;
    bw.bitcnt = 0;
    bw.overflow = 0;

    /* SOI + APP0 (JFIF 1.01) */
    static const uint8_t soi_app0[20] = {
        0xFF, 0xD8,
        0xFF, 0xE0, 0x00, 0x10, 'J', 'F', 'I', 'F', 0x00,
        0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00
    };
    nv12_bw_bytes(&bw, soi_app0, sizeof soi_app0);

    /* DQT (table 0 = Y, table 1 = CbCr) */
    static const uint8_t dqt0_hdr[5] = { 0xFF, 0xDB, 0x00, 0x43, 0x00 };
    static const uint8_t dqt1_hdr[5] = { 0xFF, 0xDB, 0x00, 0x43, 0x01 };
    nv12_bw_bytes(&bw, dqt0_hdr, 5);
    nv12_bw_bytes(&bw, enc->q_y_zz, 64);
    nv12_bw_bytes(&bw, dqt1_hdr, 5);
    nv12_bw_bytes(&bw, enc->q_c_zz, 64);

    /* SOF0 (Baseline DCT, 8-bit, YCbCr 4:2:0) */
    uint8_t sof0[19] = {
        0xFF, 0xC0, 0x00, 0x11, 0x08,
        (uint8_t)(h >> 8), (uint8_t)(h & 0xFF),
        (uint8_t)(w >> 8), (uint8_t)(w & 0xFF),
        0x03,
        0x01, 0x22, 0x00, /* Y:  2x2, q0 */
        0x02, 0x11, 0x01, /* Cb: 1x1, q1 */
        0x03, 0x11, 0x01  /* Cr: 1x1, q1 */
    };
    nv12_bw_bytes(&bw, sof0, sizeof sof0);

    /* DHT (DC/AC luma & chroma) */
    nv12_jpeg_write_dht(&bw, 0x00, nv12_jpeg_dc_y_bits, nv12_jpeg_dc_y_vals, 12);
    nv12_jpeg_write_dht(&bw, 0x10, nv12_jpeg_ac_y_bits, nv12_jpeg_ac_y_vals, 162);
    nv12_jpeg_write_dht(&bw, 0x01, nv12_jpeg_dc_c_bits, nv12_jpeg_dc_c_vals, 12);
    nv12_jpeg_write_dht(&bw, 0x11, nv12_jpeg_ac_c_bits, nv12_jpeg_ac_c_vals, 162);

    /* SOS */
    static const uint8_t sos[14] = {
        0xFF, 0xDA, 0x00, 0x0C, 0x03,
        0x01, 0x00,
        0x02, 0x11,
        0x03, 0x11,
        0x00, 0x3F, 0x00
    };
    nv12_bw_bytes(&bw, sos, sizeof sos);

    const uint8_t *y_plane  = nv12;
    const uint8_t *uv_plane = nv12 + (size_t)w * (size_t)h;
    const uint32_t uv_w = w >> 1;
    const uint32_t uv_h = h >> 1;

    int prev_y = 0, prev_cb = 0, prev_cr = 0;
    float blk[64], blk_cr[64];

    for (uint32_t my = 0; my < h; my += 16) {
        for (uint32_t mx = 0; mx < w; mx += 16) {
            /* Fast interior MCU path (no per-pixel bounds clamping) */
            if (mx + 16 <= w && my + 16 <= h) {
                /* 4 Y blocks: (0,0), (8,0), (0,8), (8,8) */
                static const uint32_t ox[4] = { 0, 8, 0, 8 };
                static const uint32_t oy[4] = { 0, 0, 8, 8 };
                for (int b = 0; b < 4; b++) {
                    const uint8_t *row = y_plane + (size_t)(my + oy[b]) * w + (mx + ox[b]);
                    for (int r = 0; r < 8; r++) {
                        float *dst = blk + r * 8;
                        dst[0] = (float)row[0] - 128.0f;
                        dst[1] = (float)row[1] - 128.0f;
                        dst[2] = (float)row[2] - 128.0f;
                        dst[3] = (float)row[3] - 128.0f;
                        dst[4] = (float)row[4] - 128.0f;
                        dst[5] = (float)row[5] - 128.0f;
                        dst[6] = (float)row[6] - 128.0f;
                        dst[7] = (float)row[7] - 128.0f;
                        row += w;
                    }
                    nv12_jpeg_dct_quant_encode(&bw, blk, enc->fdtbl_y, enc->dc_y, enc->ac_y, &prev_y);
                }
                /* 1 Cb + 1 Cr block directly from interleaved NV12 UV plane */
                const uint8_t *uvrow = uv_plane + (size_t)(my >> 1) * w + mx;
                for (int r = 0; r < 8; r++) {
                    float *dcb = blk + r * 8;
                    float *dcr = blk_cr + r * 8;
                    for (int c = 0; c < 8; c++) {
                        dcb[c] = (float)uvrow[c * 2]     - 128.0f;
                        dcr[c] = (float)uvrow[c * 2 + 1] - 128.0f;
                    }
                    uvrow += w;
                }
                nv12_jpeg_dct_quant_encode(&bw, blk,    enc->fdtbl_c, enc->dc_c, enc->ac_c, &prev_cb);
                nv12_jpeg_dct_quant_encode(&bw, blk_cr, enc->fdtbl_c, enc->dc_c, enc->ac_c, &prev_cr);
            } else {
                /* Edge MCU path (e.g. 640x360 where 360 % 16 == 8): clamp coordinates */
                static const uint32_t ox[4] = { 0, 8, 0, 8 };
                static const uint32_t oy[4] = { 0, 0, 8, 8 };
                for (int b = 0; b < 4; b++) {
                    for (int r = 0; r < 8; r++) {
                        uint32_t yy = my + oy[b] + (uint32_t)r;
                        if (yy >= h) yy = h - 1;
                        const uint8_t *row = y_plane + (size_t)yy * w;
                        float *dst = blk + r * 8;
                        for (int c = 0; c < 8; c++) {
                            uint32_t xx = mx + ox[b] + (uint32_t)c;
                            if (xx >= w) xx = w - 1;
                            dst[c] = (float)row[xx] - 128.0f;
                        }
                    }
                    nv12_jpeg_dct_quant_encode(&bw, blk, enc->fdtbl_y, enc->dc_y, enc->ac_y, &prev_y);
                }
                uint32_t umy = my >> 1;
                uint32_t umx = mx >> 1;
                for (int r = 0; r < 8; r++) {
                    uint32_t yy = umy + (uint32_t)r;
                    if (yy >= uv_h) yy = uv_h - 1;
                    const uint8_t *uvrow = uv_plane + (size_t)yy * w;
                    float *dcb = blk + r * 8;
                    float *dcr = blk_cr + r * 8;
                    for (int c = 0; c < 8; c++) {
                        uint32_t xx = umx + (uint32_t)c;
                        if (xx >= uv_w) xx = uv_w - 1;
                        dcb[c] = (float)uvrow[xx * 2]     - 128.0f;
                        dcr[c] = (float)uvrow[xx * 2 + 1] - 128.0f;
                    }
                }
                nv12_jpeg_dct_quant_encode(&bw, blk,    enc->fdtbl_c, enc->dc_c, enc->ac_c, &prev_cb);
                nv12_jpeg_dct_quant_encode(&bw, blk_cr, enc->fdtbl_c, enc->dc_c, enc->ac_c, &prev_cr);
            }
            if (bw.overflow) return 0;
        }
    }

    nv12_bw_flush(&bw);
    nv12_bw_byte(&bw, 0xFF);
    nv12_bw_byte(&bw, 0xD9); /* EOI */
    return bw.overflow ? 0 : bw.pos;
}

#endif /* NV12_JPEG_H */
