/*
 * stereo_wire.h — shared TCP wire protocol & ctrl.shm ABI for stereo_cam (goggles <-> PC).
 *
 * Framing: [u32be total_payload_len][4-byte ASCII tag][body...]
 *   where total_payload_len = 4 + body_len.
 *
 *   PC -> goggles:
 *     HELO  u32be version(1), u32be scale(0=cfg,1=1280x720,2=640x360),
 *           u32be fps(0=cfg,1..30), u32be flags(bit0=luma_only,bit1=jpeg,bit2=cfg_mode)
 *     CAM2  2 eyes * (fx,fy,cx,cy,R[9],t[3]) = 32 x f32le (128 B)
 *     MSH3  u16be n_edges, u8 pct, u8 minimap_corner, char text[60], 17 x f32le, n_edges x edge3d
 *     MMAP  u16be n_edges, u8 corner(0..4), u8 pad, n_edges x edge3d (normalized [-10000..+10000])
 *     MPOS  4 x f32le (ux, uy, uz in [-1..+1], uyaw in rad)
 *     QUIT  (empty)
 *
 *   goggles -> PC:
 *     INFO  u32be version(1), u32be scale, u32be fps,
 *           u32be flags(bit0=luma_only, bit1=jpeg, bits8..10=minimap_corner, bit11=crosshair)
 *     IMUS  u64be t_us, u32be mcu_t_us, u32be seq, f32be w, f32be x, f32be y, f32be z
 *     FRAM  u64be t_us, u64be fb_ts, u32be eye(0=L,1=R), u32be w, u32be h, u32be fmt(1=Y8,2=NV12,3=JPEG),
 *           raw pixels (w*h for Y8, w*h*3/2 for NV12, variable bytes for JPEG)
 *     DONE  utf-8 reason
 *
 * SPDX-License-Identifier: AGPL-3.0-or-later
 */
#ifndef STEREO_WIRE_H
#define STEREO_WIRE_H

#include <stdint.h>
#include <string.h>

#define STEREO_WIRE_VERSION 1u
#define STEREO_DEFAULT_PORT 47900u

#define STEREO_FMT_Y8   1u
#define STEREO_FMT_NV12 2u
#define STEREO_FMT_JPEG 3u

#define STEREO_FLAG_LUMA_ONLY     1u
#define STEREO_FLAG_JPEG          2u
#define STEREO_FLAG_CFG_MODE      4u

/* INFO flags upper bits (goggles -> PC config defaults) */
#define STEREO_INFO_MINIMAP_SHIFT 8u
#define STEREO_INFO_MINIMAP_MASK  7u
#define STEREO_INFO_CROSSHAIR_BIT (1u << 11)

#define STEREO_HELO_BODY 16u
#define STEREO_INFO_BODY 16u
#define STEREO_IMUS_BODY 32u
#define STEREO_FRAM_HEAD  32u
#define STEREO_MAX_EDGES      2560u
#define STEREO_MAX_MMAP_EDGES 1024u
/* MSH3 body: n_edges(2) pct(1) minimap_corner(1: 0=off,1=tl,2=tr,3=bl,4=br) text(60)
 *            + fx,fy,cx,cy,baseline(20) + t_wc(12) + R_imu_ref(36) = 132 B + edges(n*14) */
#define STEREO_MSH3_HEAD      132u
/* MMAP body: n_edges(2) corner(1: 0=off,1=tl,2=tr,3=bl,4=br) pad(1) + edges(n*14) */
#define STEREO_MMAP_HEAD      4u
/* MPOS body: ux, uy, uz (normalized [-1..+1]), uyaw (rad) = 4 floats = 16 bytes */
#define STEREO_MPOS_BODY      16u
/* CAM2 body: 2 eyes * (fx, fy, cx, cy, R[9], t[3]) = 32 floats = 128 bytes */
#define STEREO_CAM2_BODY      128u

/* Max single eye frame: 1280 * 720 * 3/2 = 1,382,400 bytes + headers */
#define STEREO_MAX_FRAME_BYTES (1280u * 720u * 3u / 2u)
#define STEREO_MAX_RECORD      (4u + STEREO_FRAM_HEAD + STEREO_MAX_FRAME_BYTES)

typedef struct __attribute__((packed)) {
    int16_t ax_mm, ay_mm, az_mm;
    int16_t bx_mm, by_mm, bz_mm;
    uint8_t col; /* 0 = Quest Cyan (Y=215, U=220, V=40)  — well-scanned (>=2 angles)
                  * 1 = Warm Amber (Y=195, U=45, V=195)  — single angle / uncertain
                  * 2 = Bright Magenta (Y=165, U=210, V=225) — "You Are Here" minimap arrow
                  * 3 = Bright Lime Green (Y=210, U=50, V=55) — locked center crosshair
                  * 4 = Crisp White (Y=240, U=128, V=128) — UI accents */
    uint8_t pad;
} stereo_edge3d_t;

/* Shared-memory control block ($TG_RUN_DIR/ctrl.shm): carries 100 Hz live IMU
 * and 3D world mesh edges for <5 ms 60 Hz on-device stereo reprojection in hook.c. */
typedef struct {
    uint32_t active;
    uint32_t scale;
    uint32_t fps;
    uint32_t luma_only;

    /* Live 100 Hz on-device IMU quaternion (seqlock: odd = writing, even = stable) */
    uint32_t imu_seq;
    float    imu_qw, imu_qx, imu_qy, imu_qz;

    /* Exact calibrated raw Left/Right camera projection (sent once via CAM2) */
    uint32_t cam2_valid;
    struct {
        float fx, fy, cx, cy;
        float R[9]; /* R_rect_left_to_raw_eye (row-major) */
        float t[3]; /* translation in meters in raw eye frame */
    } cam2[2];

    /* Double-buffered 3D world mesh (zero mid-frame tearing / underdrawing!) */
    uint32_t hud_active;
    uint32_t hud_front; /* 0 or 1: active read slot for 60 Hz hook.c */
    struct {
        uint16_t n_edges;
        uint8_t  hud_pct;
        uint8_t  minimap_corner; /* 0=off, 1=tl, 2=tr, 3=bl, 4=br */
        char     hud_text[60];
        float    fx, fy, cx, cy, baseline_m;
        float    t_wc[3];
        float    R_imu_ref[9];
        stereo_edge3d_t edges[STEREO_MAX_EDGES];
    } hud_slot[2];

    /* Double-buffered on-device rotating 3D minimap (1 Hz PC updates -> 60 Hz rotation) */
    uint32_t mmap_active;
    uint32_t mmap_front;
    uint8_t  mmap_corner;
    float    mmap_pos[4]; /* ux, uy, uz, uyaw */
    struct {
        uint16_t n_edges;
        stereo_edge3d_t edges[STEREO_MAX_MMAP_EDGES];
    } mmap_slot[2];
} stereo_ctrl_t;

typedef struct {
    uint64_t t_us;
    uint64_t fb_ts;
    uint32_t eye;
    uint32_t w;
    uint32_t h;
    uint32_t fmt;
    uint32_t data_len;
} stereo_ipc_hdr_t;

static inline void put_be32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v >> 24);
    p[1] = (uint8_t)(v >> 16);
    p[2] = (uint8_t)(v >> 8);
    p[3] = (uint8_t)v;
}

static inline void put_be64(uint8_t *p, uint64_t v) {
    put_be32(p, (uint32_t)(v >> 32));
    put_be32(p + 4, (uint32_t)v);
}

static inline void put_bef32(uint8_t *p, float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    put_be32(p, u);
}

static inline uint32_t get_be32(const uint8_t *p) {
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) | (uint32_t)p[3];
}

#endif /* STEREO_WIRE_H */
