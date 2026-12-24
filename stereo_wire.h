/*
 * stereo_wire.h — shared wire protocol for stereo_cam (goggles <-> PC).
 *
 * Framing: [u32be total_payload_len][4-byte ASCII tag][body...]
 *   where total_payload_len = 4 + body_len.
 *
 *   PC -> goggles:
 *     HELO  u32be version(1), u32be scale(0=cfg,1=1280x720,2=640x360),
 *           u32be fps(0=cfg,1..30), u32be flags(bit0=luma_only)
 *     QUIT  (empty)
 *
 *   goggles -> PC:
 *     INFO  u32be version(1), u32be scale, u32be fps, u32be flags
 *     IMUS  u64be t_us, u32be mcu_t_us, u32be seq, f32be w, f32be x, f32be y, f32be z
 *     FRAM  u64be t_us, u64be fb_ts, u32be eye(0=L,1=R), u32be w, u32be h, u32be fmt(1=Y8,2=NV12),
 *           raw pixels (w*h for Y8, w*h*3/2 for NV12)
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

#define STEREO_FLAG_LUMA_ONLY 1u

#define STEREO_HELO_BODY 16u
#define STEREO_INFO_BODY 16u
#define STEREO_IMUS_BODY 32u
#define STEREO_FRAM_HEAD 32u
#define STEREO_HUD_GW    48u
#define STEREO_HUD_GH    36u
#define STEREO_HUD_N     (STEREO_HUD_GW * STEREO_HUD_GH)
#define STEREO_HUDS_HEAD 68u  /* gw(2) gh(2) pct(1) pad(3) text(60) + cells(N) + disp_px(N) */

/* Max single eye frame: 1280 * 720 * 3/2 = 1,382,400 bytes + headers */
#define STEREO_MAX_FRAME_BYTES (1280u * 720u * 3u / 2u)
#define STEREO_MAX_RECORD      (4u + STEREO_FRAM_HEAD + STEREO_MAX_FRAME_BYTES)

/* Shared-memory control block ($TG_RUN_DIR/ctrl.shm): avoids ptrace per connect/disconnect
 * and carries the live 3D stereo AR HUD grid + disparity + floating stats into hook.c. */
typedef struct {
    uint32_t active;
    uint32_t scale;
    uint32_t fps;
    uint32_t luma_only;
    uint32_t hud_active;
    uint16_t hud_gw;
    uint16_t hud_gh;
    uint8_t  hud_pct;
    char     hud_text[60];
    uint8_t  hud_cells[STEREO_HUD_N]; /* 0=clear, 1=red needs angles, 2=yellow partial */
    uint8_t  hud_disp[STEREO_HUD_N];  /* stereo disparity in 928x720 pixels for Right eye */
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
