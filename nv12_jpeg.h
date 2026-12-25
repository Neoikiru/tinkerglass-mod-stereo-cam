/*
 * nv12_jpeg.h — Self-contained, zero-dependency, ABI-safe NV12 -> Baseline
 * YUV 4:2:0 JPEG encoder (ITU-T T.81 / JFIF) for stereo_cam.
 *
 * Uses pure integer fixed-point AAN 8x8 DCT (Q12) with AArch64 NEON 4-lane
 * vectorization, fixed-point reciprocal quantization (zero division/float in
 * the inner loop), and fast flat-block early-out (near-zero cost on black
 * letterbox/pillarbox regions).
 *
 * SPDX-License-Identifier: AGPL-3.0-or-later
 */
#ifndef NV12_JPEG_H
#define NV12_JPEG_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#define NV12_JPEG_USE_NEON 1
#else
#define NV12_JPEG_USE_NEON 0
#endif

typedef struct {
    uint16_t code;
    uint8_t  len;
} nv12_huff_entry_t;

typedef struct {
    uint8_t  q_y_zz[64];     /* Quantization table for Y in zigzag order */
    uint8_t  q_c_zz[64];     /* Quantization table for Cb/Cr in zigzag order */
    uint8_t  q_y_dc;         /* Natural-order DC quantizer for Y */
    uint8_t  q_c_dc;         /* Natural-order DC quantizer for Cb/Cr */
    int32_t  idtbl_y[64];    /* Q20 reciprocal quantizers in natural order */
    int32_t  idtbl_c[64];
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
    static const double aasf[8] = {
        1.0, 1.3870398453221475, 1.3065629648763766, 1.1758756024193588,
        1.0, 0.7856949583871022, 0.5411961001461970, 0.2758993792829431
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
    enc->q_y_dc = qy_nat[0];
    enc->q_c_dc = qc_nat[0];

    for (int i = 0; i < 64; i++) {
        enc->q_y_zz[i] = qy_nat[nv12_jpeg_zigzag[i]];
        enc->q_c_zz[i] = qc_nat[nv12_jpeg_zigzag[i]];
    }
    /* Inputs to integer AAN DCT are pre-scaled by << 2 (factor 4), so total DCT scale is 32 * aasf[r] * aasf[c] */
    for (int r = 0; r < 8; r++) {
        for (int c = 0; c < 8; c++) {
            int i = r * 8 + c;
            double denom = 32.0 * aasf[r] * aasf[c];
            enc->idtbl_y[i] = (int32_t)((double)(1 << 20) / (denom * (double)qy_nat[i]) + 0.5);
            enc->idtbl_c[i] = (int32_t)((double)(1 << 20) / (denom * (double)qc_nat[i]) + 0.5);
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

static inline void nv12_bw_drain(nv12_jpeg_bw_t *bw) {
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

static inline void nv12_bw_bits(nv12_jpeg_bw_t *bw, uint32_t bits, int nbits) {
    bw->bitbuf = (bw->bitbuf << nbits) | (uint64_t)(bits & ((1u << nbits) - 1u));
    bw->bitcnt += nbits;
    if (bw->bitcnt >= 32) {
        nv12_bw_drain(bw);
    }
}

static inline void nv12_bw_flush(nv12_jpeg_bw_t *bw) {
    nv12_bw_drain(bw);
    if (bw->bitcnt > 0) {
        int pad = 8 - bw->bitcnt;
        bw->bitbuf = (bw->bitbuf << pad) | (uint64_t)((1u << pad) - 1u);
        bw->bitcnt = 8;
        nv12_bw_drain(bw);
    }
}

static inline int nv12_jpeg_nbits(int v) {
    unsigned u = (unsigned)(v < 0 ? -v : v);
    if (u == 0) return 0;
    return 32 - __builtin_clz(u);
}

/* Emit a flat 8x8 block (all pixels == val): DC only + EOB, zero DCT! */
static inline void nv12_jpeg_encode_flat(
    nv12_jpeg_bw_t *bw,
    uint8_t val,
    uint8_t q_dc,
    const nv12_huff_entry_t *dc_tbl,
    const nv12_huff_entry_t *ac_tbl,
    int *prev_dc)
{
    int dc = ((int)val - 128) * 8;
    int qdc = (dc >= 0) ? ((dc + ((int)q_dc >> 1)) / (int)q_dc)
                        : -((-dc + ((int)q_dc >> 1)) / (int)q_dc);
    if (qdc > 1023) qdc = 1023;
    else if (qdc < -1023) qdc = -1023;

    int diff = qdc - *prev_dc;
    *prev_dc = qdc;
    if (diff == 0) {
        nv12_bw_bits(bw, dc_tbl[0].code, dc_tbl[0].len);
    } else {
        int cat = nv12_jpeg_nbits(diff);
        if (cat > 11) cat = 11;
        uint32_t amp = (uint32_t)(diff < 0 ? diff - 1 : diff) & ((1u << cat) - 1u);
        nv12_bw_bits(bw, ((uint32_t)dc_tbl[cat].code << cat) | amp, dc_tbl[cat].len + cat);
    }
    nv12_bw_bits(bw, ac_tbl[0x00].code, ac_tbl[0x00].len); /* EOB */
}

#if NV12_JPEG_USE_NEON
static inline void nv12_transpose4x4_s32(
    int32x4_t *r0, int32x4_t *r1, int32x4_t *r2, int32x4_t *r3)
{
    int32x4_t t0 = vtrn1q_s32(*r0, *r1);
    int32x4_t t1 = vtrn2q_s32(*r0, *r1);
    int32x4_t t2 = vtrn1q_s32(*r2, *r3);
    int32x4_t t3 = vtrn2q_s32(*r2, *r3);
    *r0 = vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2)));
    *r1 = vreinterpretq_s32_s64(vtrn1q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3)));
    *r2 = vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(t0), vreinterpretq_s64_s32(t2)));
    *r3 = vreinterpretq_s32_s64(vtrn2q_s64(vreinterpretq_s64_s32(t1), vreinterpretq_s64_s32(t3)));
}

static inline void nv12_transpose8x8_s32(int32x4_t lo[8], int32x4_t hi[8]) {
    nv12_transpose4x4_s32(&lo[0], &lo[1], &lo[2], &lo[3]);
    nv12_transpose4x4_s32(&hi[4], &hi[5], &hi[6], &hi[7]);
    nv12_transpose4x4_s32(&hi[0], &hi[1], &hi[2], &hi[3]);
    nv12_transpose4x4_s32(&lo[4], &lo[5], &lo[6], &lo[7]);
    for (int i = 0; i < 4; i++) {
        int32x4_t tmp = hi[i];
        hi[i] = lo[i + 4];
        lo[i + 4] = tmp;
    }
}

static inline void nv12_dct_4cols_neon(int32x4_t p[8]) {
    int32x4_t t0 = vaddq_s32(p[0], p[7]), t7 = vsubq_s32(p[0], p[7]);
    int32x4_t t1 = vaddq_s32(p[1], p[6]), t6 = vsubq_s32(p[1], p[6]);
    int32x4_t t2 = vaddq_s32(p[2], p[5]), t5 = vsubq_s32(p[2], p[5]);
    int32x4_t t3 = vaddq_s32(p[3], p[4]), t4 = vsubq_s32(p[3], p[4]);

    int32x4_t t10 = vaddq_s32(t0, t3), t13 = vsubq_s32(t0, t3);
    int32x4_t t11 = vaddq_s32(t1, t2), t12 = vsubq_s32(t1, t2);

    p[0] = vaddq_s32(t10, t11);
    p[4] = vsubq_s32(t10, t11);

    int32x4_t z1 = vrshrq_n_s32(vmulq_n_s32(vaddq_s32(t12, t13), 2896), 12);
    p[2] = vaddq_s32(t13, z1);
    p[6] = vsubq_s32(t13, z1);

    t10 = vaddq_s32(t4, t5);
    t11 = vaddq_s32(t5, t6);
    t12 = vaddq_s32(t6, t7);

    int32x4_t z5 = vrshrq_n_s32(vmulq_n_s32(vsubq_s32(t10, t12), 1567), 12);
    int32x4_t z2 = vaddq_s32(vrshrq_n_s32(vmulq_n_s32(t10, 2217), 12), z5);
    int32x4_t z4 = vaddq_s32(vrshrq_n_s32(vmulq_n_s32(t12, 5352), 12), z5);
    int32x4_t z3 = vrshrq_n_s32(vmulq_n_s32(t11, 2896), 12);

    int32x4_t z11 = vaddq_s32(t7, z3);
    int32x4_t z13 = vsubq_s32(t7, z3);

    p[5] = vaddq_s32(z13, z2);
    p[3] = vsubq_s32(z13, z2);
    p[1] = vaddq_s32(z11, z4);
    p[7] = vsubq_s32(z11, z4);
}
#endif

static inline void nv12_jpeg_dct_quant_encode(
    nv12_jpeg_bw_t *bw,
    int32_t data[64],
    const int32_t idtbl[64],
    const nv12_huff_entry_t *dc_tbl,
    const nv12_huff_entry_t *ac_tbl,
    int *prev_dc)
{
#if NV12_JPEG_USE_NEON
    int32x4_t lo[8], hi[8];
    for (int r = 0; r < 8; r++) {
        lo[r] = vld1q_s32(data + r * 8);
        hi[r] = vld1q_s32(data + r * 8 + 4);
    }
    nv12_transpose8x8_s32(lo, hi);
    nv12_dct_4cols_neon(lo);
    nv12_dct_4cols_neon(hi);
    nv12_transpose8x8_s32(lo, hi);
    nv12_dct_4cols_neon(lo);
    nv12_dct_4cols_neon(hi);
    for (int r = 0; r < 8; r++) {
        vst1q_s32(data + r * 8,     lo[r]);
        vst1q_s32(data + r * 8 + 4, hi[r]);
    }
#else
    /* Pass 1: Pure integer Q12 AAN 1D DCT on rows */
    for (int r = 0; r < 64; r += 8) {
        int32_t *p = data + r;
        int32_t t0 = p[0] + p[7], t7 = p[0] - p[7];
        int32_t t1 = p[1] + p[6], t6 = p[1] - p[6];
        int32_t t2 = p[2] + p[5], t5 = p[2] - p[5];
        int32_t t3 = p[3] + p[4], t4 = p[3] - p[4];

        int32_t t10 = t0 + t3, t13 = t0 - t3;
        int32_t t11 = t1 + t2, t12 = t1 - t2;

        p[0] = t10 + t11;
        p[4] = t10 - t11;

        int32_t z1 = ((t12 + t13) * 2896 + 2048) >> 12;
        p[2] = t13 + z1;
        p[6] = t13 - z1;

        t10 = t4 + t5;
        t11 = t5 + t6;
        t12 = t6 + t7;

        int32_t z5 = ((t10 - t12) * 1567 + 2048) >> 12;
        int32_t z2 = ((t10 * 2217 + 2048) >> 12) + z5;
        int32_t z4 = ((t12 * 5352 + 2048) >> 12) + z5;
        int32_t z3 = (t11 * 2896 + 2048) >> 12;

        int32_t z11 = t7 + z3;
        int32_t z13 = t7 - z3;

        p[5] = z13 + z2;
        p[3] = z13 - z2;
        p[1] = z11 + z4;
        p[7] = z11 - z4;
    }

    /* Pass 2: Pure integer Q12 AAN 1D DCT on columns */
    for (int c = 0; c < 8; c++) {
        int32_t *p = data + c;
        int32_t t0 = p[0]  + p[56], t7 = p[0]  - p[56];
        int32_t t1 = p[8]  + p[48], t6 = p[8]  - p[48];
        int32_t t2 = p[16] + p[40], t5 = p[16] - p[40];
        int32_t t3 = p[24] + p[32], t4 = p[24] - p[32];

        int32_t t10 = t0 + t3, t13 = t0 - t3;
        int32_t t11 = t1 + t2, t12 = t1 - t2;

        p[0]  = t10 + t11;
        p[32] = t10 - t11;

        int32_t z1 = ((t12 + t13) * 2896 + 2048) >> 12;
        p[16] = t13 + z1;
        p[48] = t13 - z1;

        t10 = t4 + t5;
        t11 = t5 + t6;
        t12 = t6 + t7;

        int32_t z5 = ((t10 - t12) * 1567 + 2048) >> 12;
        int32_t z2 = ((t10 * 2217 + 2048) >> 12) + z5;
        int32_t z4 = ((t12 * 5352 + 2048) >> 12) + z5;
        int32_t z3 = (t11 * 2896 + 2048) >> 12;

        int32_t z11 = t7 + z3;
        int32_t z13 = t7 - z3;

        p[40] = z13 + z2;
        p[24] = z13 - z2;
        p[8]  = z11 + z4;
        p[56] = z11 - z4;
    }
#endif

    /* Quantize & encode DC coefficient */
    int32_t v0 = data[0];
    int q0 = (int)(((int64_t)v0 * idtbl[0] + (1LL << 19)) >> 20);
    if (q0 > 1023) q0 = 1023;
    else if (q0 < -1023) q0 = -1023;

    int diff = q0 - *prev_dc;
    *prev_dc = q0;
    if (diff == 0) {
        nv12_bw_bits(bw, dc_tbl[0].code, dc_tbl[0].len);
    } else {
        int cat = nv12_jpeg_nbits(diff);
        if (cat > 11) cat = 11;
        uint32_t amp = (uint32_t)(diff < 0 ? diff - 1 : diff) & ((1u << cat) - 1u);
        nv12_bw_bits(bw, ((uint32_t)dc_tbl[cat].code << cat) | amp, dc_tbl[cat].len + cat);
    }

    /* Single-pass zigzag quantization + AC Huffman encoding */
    int run = 0;
    for (int i = 1; i < 64; i++) {
        int idx = nv12_jpeg_zigzag[i];
        int32_t v = data[idx];
        int q = (int)(((int64_t)v * idtbl[idx] + (1LL << 19)) >> 20);
        if (q == 0) {
            run++;
        } else {
            if (q > 1023) q = 1023;
            else if (q < -1023) q = -1023;
            while (run >= 16) {
                nv12_bw_bits(bw, ac_tbl[0xF0].code, ac_tbl[0xF0].len); /* ZRL */
                run -= 16;
            }
            int cat = nv12_jpeg_nbits(q);
            uint8_t sym = (uint8_t)((run << 4) | cat);
            uint32_t amp = (uint32_t)(q < 0 ? q - 1 : q) & ((1u << cat) - 1u);
            nv12_bw_bits(bw, ((uint32_t)ac_tbl[sym].code << cat) | amp, ac_tbl[sym].len + cat);
            run = 0;
        }
    }
    if (run > 0) {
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
    int32_t blk[64], blk_cr[64];

    for (uint32_t my = 0; my < h; my += 16) {
        for (uint32_t mx = 0; mx < w; mx += 16) {
            /* Fast interior MCU path (no per-pixel bounds clamping + flat-block early-out) */
            if (mx + 16 <= w && my + 16 <= h) {
                static const uint32_t ox[4] = { 0, 8, 0, 8 };
                static const uint32_t oy[4] = { 0, 0, 8, 8 };
                for (int b = 0; b < 4; b++) {
                    const uint8_t *base = y_plane + (size_t)(my + oy[b]) * w + (mx + ox[b]);
                    uint8_t first = base[0];
                    uint64_t pat = (uint64_t)first * 0x0101010101010101ULL;
                    uint64_t diff_acc = 0;
                    const uint8_t *row = base;
                    for (int r = 0; r < 8; r++) {
                        uint64_t w64;
                        memcpy(&w64, row, 8);
                        diff_acc |= (w64 ^ pat);
                        row += w;
                    }
                    if (diff_acc == 0) {
                        nv12_jpeg_encode_flat(&bw, first, enc->q_y_dc, enc->dc_y, enc->ac_y, &prev_y);
                    } else {
                        row = base;
                        for (int r = 0; r < 8; r++) {
                            int32_t *dst = blk + r * 8;
                            dst[0] = ((int32_t)row[0] - 128) << 2;
                            dst[1] = ((int32_t)row[1] - 128) << 2;
                            dst[2] = ((int32_t)row[2] - 128) << 2;
                            dst[3] = ((int32_t)row[3] - 128) << 2;
                            dst[4] = ((int32_t)row[4] - 128) << 2;
                            dst[5] = ((int32_t)row[5] - 128) << 2;
                            dst[6] = ((int32_t)row[6] - 128) << 2;
                            dst[7] = ((int32_t)row[7] - 128) << 2;
                            row += w;
                        }
                        nv12_jpeg_dct_quant_encode(&bw, blk, enc->idtbl_y, enc->dc_y, enc->ac_y, &prev_y);
                    }
                }
                /* 1 Cb + 1 Cr block directly from interleaved NV12 UV plane */
                const uint8_t *uvbase = uv_plane + (size_t)(my >> 1) * w + mx;
                uint8_t u0 = uvbase[0], v0 = uvbase[1];
                uint64_t uv_pat = (uint64_t)((uint16_t)u0 | ((uint16_t)v0 << 8)) * 0x0001000100010001ULL;
                uint64_t uv_diff = 0;
                const uint8_t *uvrow = uvbase;
                for (int r = 0; r < 8; r++) {
                    uint64_t a, b64;
                    memcpy(&a, uvrow, 8);
                    memcpy(&b64, uvrow + 8, 8);
                    uv_diff |= (a ^ uv_pat) | (b64 ^ uv_pat);
                    uvrow += w;
                }
                if (uv_diff == 0) {
                    nv12_jpeg_encode_flat(&bw, u0, enc->q_c_dc, enc->dc_c, enc->ac_c, &prev_cb);
                    nv12_jpeg_encode_flat(&bw, v0, enc->q_c_dc, enc->dc_c, enc->ac_c, &prev_cr);
                } else {
                    uvrow = uvbase;
                    for (int r = 0; r < 8; r++) {
                        int32_t *dcb = blk + r * 8;
                        int32_t *dcr = blk_cr + r * 8;
                        for (int c = 0; c < 8; c++) {
                            dcb[c] = ((int32_t)uvrow[c * 2]     - 128) << 2;
                            dcr[c] = ((int32_t)uvrow[c * 2 + 1] - 128) << 2;
                        }
                        uvrow += w;
                    }
                    nv12_jpeg_dct_quant_encode(&bw, blk,    enc->idtbl_c, enc->dc_c, enc->ac_c, &prev_cb);
                    nv12_jpeg_dct_quant_encode(&bw, blk_cr, enc->idtbl_c, enc->dc_c, enc->ac_c, &prev_cr);
                }
            } else {
                /* Edge MCU path (e.g. 640x360 where 360 % 16 == 8): clamp coordinates */
                static const uint32_t ox[4] = { 0, 8, 0, 8 };
                static const uint32_t oy[4] = { 0, 0, 8, 8 };
                for (int b = 0; b < 4; b++) {
                    for (int r = 0; r < 8; r++) {
                        uint32_t yy = my + oy[b] + (uint32_t)r;
                        if (yy >= h) yy = h - 1;
                        const uint8_t *row = y_plane + (size_t)yy * w;
                        int32_t *dst = blk + r * 8;
                        for (int c = 0; c < 8; c++) {
                            uint32_t xx = mx + ox[b] + (uint32_t)c;
                            if (xx >= w) xx = w - 1;
                            dst[c] = ((int32_t)row[xx] - 128) << 2;
                        }
                    }
                    nv12_jpeg_dct_quant_encode(&bw, blk, enc->idtbl_y, enc->dc_y, enc->ac_y, &prev_y);
                }
                uint32_t umy = my >> 1;
                uint32_t umx = mx >> 1;
                for (int r = 0; r < 8; r++) {
                    uint32_t yy = umy + (uint32_t)r;
                    if (yy >= uv_h) yy = uv_h - 1;
                    const uint8_t *uvrow = uv_plane + (size_t)yy * w;
                    int32_t *dcb = blk + r * 8;
                    int32_t *dcr = blk_cr + r * 8;
                    for (int c = 0; c < 8; c++) {
                        uint32_t xx = umx + (uint32_t)c;
                        if (xx >= uv_w) xx = uv_w - 1;
                        dcb[c] = ((int32_t)uvrow[xx * 2]     - 128) << 2;
                        dcr[c] = ((int32_t)uvrow[xx * 2 + 1] - 128) << 2;
                    }
                }
                nv12_jpeg_dct_quant_encode(&bw, blk,    enc->idtbl_c, enc->dc_c, enc->ac_c, &prev_cb);
                nv12_jpeg_dct_quant_encode(&bw, blk_cr, enc->idtbl_c, enc->dc_c, enc->ac_c, &prev_cr);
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
