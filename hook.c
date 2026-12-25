/*
 * hook.c — stereo_cam shared library (loaded in two processes):
 *   1. dji_media_server (injected once via ptrace stereo_cam_arm): hooks
 *      dji::DisplaySink (libOmxLiveDispSink.so) in 3D Real View (PiP off) to
 *      capture shutter-synced L+R NV12/Y8 frames and render the 60 Hz binocular
 *      3D AR HUD + rotating minimap directly onto both eyes' NV12 buffers.
 *   2. dji_glasses (LD_PRELOAD via tg_mod_init): optionally suppresses DJI's
 *      O4 "Connection failed" toast/capsule while streaming or enabled.
 *
 * Zero overhead when no PC client is connected (single atomic check in hook_push).
 * Zero libm dependency (uses self-contained fast trig/rounding + ARM64 fsqrt).
 * Does NOT touch dji_camera3 or any flash partition.
 *
 * SPDX-License-Identifier: AGPL-3.0-or-later
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <link.h>
#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "stereo_wire.h"
#include "tg.h"

TG_MOD("stereo_cam");

#define SINK_LIB          "libOmxLiveDispSink.so"
#define SINK_HANDLE_AT    0x250
#define SINK_PLANE_AT     0x259
#define SINK_SMOOTHER_AT  0x5c0
#define PLANE_TYPE_VIDEO  1

/* duss_frame_buffer offsets (verified in screencast/drone.c & realview_wide/display.c) */
#define FB_MEM_HANDLE 0x20
#define FB_FORMAT     0x28
#define FB_TS         0x30
#define FB_W          0x38
#define FB_H          0x3c
#define FB_STRIDE     0x40
#define FB_UV_STRIDE  0x5c
#define FB_UV_OFF     0x60
#define FMT_NV12      2u
#define DIM_MAX       1920u

typedef int (*acquire_fn)(void *h, int type, uint8_t *plane);
typedef int (*release_fn)(void *h, uint8_t plane);
typedef int (*push_fn)(void *h, uint8_t plane, void *frame);
typedef int (*mem_map_fn)(uint64_t handle, void **va);
typedef int (*mem_unmap_fn)(uint64_t handle);

static acquire_fn   real_acquire;
static release_fn   real_release;
static push_fn      real_push;
static mem_map_fn   hal_mem_map;
static mem_unmap_fn hal_mem_unmap;

#define N_PLANES 6
static struct {
    bool used;
    const uint8_t *sink; /* NULL if auto-discovered in hook_push */
    void *h;
    uint8_t plane;
    bool drone;
    uint32_t eye; /* 0 = first Real View video plane (L), 1 = second (R) */
    uint64_t next_us;
} g_planes[N_PLANES];

#define Q_CAP 8
typedef struct {
    stereo_ipc_hdr_t ih;
    uint8_t *data;
} q_item_t;

static pthread_mutex_t g_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_q_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_q_cv = PTHREAD_COND_INITIALIZER;
static q_item_t g_q[Q_CAP];
static int g_q_head, g_q_count;
static int g_tx_started;

static int g_armed;
static stereo_ctrl_t *g_ctrl;
static uint64_t g_next_fb_ts; /* next hardware fb_ts target (shared by both eyes) */
static uint64_t g_cur_fb_ts;  /* hardware fb_ts of the currently selected shutter pair */
static uint32_t g_cur_mask;   /* bit 0 = eye 0 sent, bit 1 = eye 1 sent */
static char g_sock_path[256];
static int g_sock = -1;

static int is_active(void) {
    return g_ctrl && __atomic_load_n(&g_ctrl->active, __ATOMIC_ACQUIRE) != 0;
}

static uint64_t now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000L);
}

static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }

/* ---- In-frame NV12 3D stereo AR HUD + minimal 5x7 font (draws on BOTH eyes!) ---- */
static void nv12_rect(uint8_t *va, uint32_t st, uint32_t uvs, uint32_t uvo,
                      int max_w, int max_h, int x0, int y0, int x1, int y1,
                      uint8_t Y, uint8_t U, uint8_t V) {
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > max_w) x1 = max_w;
    if (y1 > max_h) y1 = max_h;
    if (x0 >= x1 || y0 >= y1) return;
    for (int y = y0; y < y1; y++)
        memset(va + (size_t)y * st + x0, Y, (size_t)(x1 - x0));
    int ux0 = x0 & ~1, ux1 = (x1 + 1) & ~1;
    if (ux1 > max_w) ux1 = max_w & ~1;
    for (int y = y0 / 2; y < (y1 + 1) / 2; y++) {
        uint8_t *row = va + uvo + (size_t)y * uvs;
        for (int x = ux0; x < ux1; x += 2) { row[x] = U; row[x + 1] = V; }
    }
}

static void nv12_darken_rect(uint8_t *va, uint32_t st,
                             int max_w, int max_h, int x0, int y0, int x1, int y1) {
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > max_w) x1 = max_w;
    if (y1 > max_h) y1 = max_h;
    if (x0 >= x1 || y0 >= y1) return;
    for (int y = y0; y < y1; y++) {
        uint8_t *row = va + (size_t)y * st;
        for (int x = x0; x < x1; x++)
            row[x] = (uint8_t)((row[x] * 5u) >> 4);
    }
}

static void nv12_box(uint8_t *va, uint32_t st, uint32_t uvs, uint32_t uvo,
                     int mw, int mh, int x0, int y0, int x1, int y1, int th,
                     uint8_t Y, uint8_t U, uint8_t V) {
    nv12_rect(va, st, uvs, uvo, mw, mh, x0, y0, x1, y0 + th, Y, U, V);
    nv12_rect(va, st, uvs, uvo, mw, mh, x0, y1 - th, x1, y1, Y, U, V);
    nv12_rect(va, st, uvs, uvo, mw, mh, x0, y0, x0 + th, y1, Y, U, V);
    nv12_rect(va, st, uvs, uvo, mw, mh, x1 - th, y0, x1, y1, Y, U, V);
}

/* Compact 5x7 bitmap glyphs for digits, uppercase letters, and HUD symbols */
static const uint8_t *glyph5x7(char ch) {
    static const struct { char c; uint8_t b[7]; } F[] = {
        {'0',{14,17,19,21,25,17,14}}, {'1',{4,12,4,4,4,4,14}}, {'2',{14,17,1,6,8,16,31}},
        {'3',{30,1,1,14,1,1,30}},     {'4',{2,6,10,18,31,2,2}}, {'5',{31,16,30,1,1,17,14}},
        {'6',{14,16,30,17,17,17,14}}, {'7',{31,1,2,4,8,8,8}},   {'8',{14,17,17,14,17,17,14}},
        {'9',{14,17,17,15,1,1,14}},   {':',{0,4,4,0,4,4,0}},    {'|',{4,4,4,4,4,4,4}},
        {'%',{25,26,2,4,8,11,19}},    {'.',{0,0,0,0,0,12,12}},  {'/',{1,2,2,4,8,8,16}},
        {'-',{0,0,0,31,0,0,0}},       {'A',{14,17,17,31,17,17,17}}, {'C',{14,17,16,16,16,17,14}},
        {'D',{30,17,17,17,17,17,30}}, {'E',{31,16,16,30,16,16,31}}, {'F',{31,16,16,30,16,16,16}},
        {'G',{14,17,16,23,17,17,15}}, {'H',{17,17,17,31,17,17,17}}, {'I',{14,4,4,4,4,4,14}},
        {'K',{17,18,20,24,20,18,17}}, {'L',{16,16,16,16,16,16,31}}, {'M',{17,27,21,17,17,17,17}},
        {'N',{17,25,21,19,17,17,17}}, {'O',{14,17,17,17,17,17,14}}, {'P',{30,17,17,30,16,16,16}},
        {'R',{30,17,17,30,20,18,17}}, {'S',{15,16,16,14,1,1,30}},   {'T',{31,4,4,4,4,4,4}},
        {'U',{17,17,17,17,17,17,14}}, {'V',{17,17,17,17,17,10,4}},  {'W',{17,17,17,21,21,27,17}},
        {'X',{17,17,10,4,10,17,17}},  {'Y',{17,17,10,4,4,4,4}},     {'Z',{31,1,2,4,8,16,31}},
    };
    if (ch >= 'a' && ch <= 'z') ch = (char)(ch - 'a' + 'A');
    for (size_t i = 0; i < sizeof F / sizeof F[0]; i++)
        if (F[i].c == ch) return F[i].b;
    return NULL;
}

static void nv12_text(uint8_t *va, uint32_t st, uint32_t uvs, uint32_t uvo,
                      int mw, int mh, int x0, int y0, int scale, const char *txt) {
    for (const char *p = txt; *p; p++, x0 += 6 * scale) {
        const uint8_t *g = glyph5x7(*p);
        if (!g) continue;
        for (int r = 0; r < 7; r++) {
            for (int c = 0; c < 5; c++) {
                if (g[r] & (1u << (4 - c)))
                    nv12_rect(va, st, uvs, uvo, mw, mh,
                              x0 + c * scale, y0 + r * scale,
                              x0 + (c + 1) * scale, y0 + (r + 1) * scale,
                              240, 128, 128);
            }
        }
    }
}

/* Fast Bresenham line drawer on NV12 (2px thick glowing Meta Quest cyan/amber wireframe) */
static void nv12_line(uint8_t *va, uint32_t st, uint32_t uvs, uint32_t uvo,
                      int mw, int mh, int x0, int y0, int x1, int y1,
                      uint8_t Y, uint8_t U, uint8_t V) {
    int dx = abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
    int dy = -abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;
    int steps = 0;
    for (;;) {
        if (x0 >= 0 && x0 + 1 < mw && y0 >= 0 && y0 + 1 < mh) {
            va[(size_t)y0 * st + x0] = Y;
            va[(size_t)y0 * st + x0 + 1] = Y;
            va[(size_t)(y0 + 1) * st + x0] = Y;
            uint8_t *uv = va + uvo + (size_t)(y0 >> 1) * uvs + (x0 & ~1);
            uv[0] = U;
            uv[1] = V;
        }
        if ((x0 == x1 && y0 == y1) || ++steps > 1200) break;
        int e2 = err * 2;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
    }
}

/* Self-contained libm-free math helpers (no libm dependency in preload .so) */
static float fast_sinf(float x) {
    const float PI = 3.14159265f, TWO_PI = 6.28318531f;
    while (x >  PI) x -= TWO_PI;
    while (x < -PI) x += TWO_PI;
    float y = (1.27323954f * x) - (0.405284735f * x * (x < 0.0f ? -x : x));
    return 0.225f * (y * (y < 0.0f ? -y : y) - y) + y;
}
static float fast_cosf(float x) { return fast_sinf(x + 1.57079633f); }
static int fast_roundi(float x) { return (int)(x + (x >= 0.0f ? 0.5f : -0.5f)); }

/* Clipped Bresenham line drawer on NV12 strictly inside [cx0, cx1) x [cy0, cy1) */
static void nv12_line_clip(uint8_t *va, uint32_t st, uint32_t uvs, uint32_t uvo,
                           int cx0, int cy0, int cx1, int cy1,
                           int x0, int y0, int x1, int y1,
                           uint8_t Y, uint8_t U, uint8_t V) {
    int bx0 = cx0, by0 = cy0, bx1 = cx1 - 2, by1 = cy1 - 2;
    if (bx0 > bx1 || by0 > by1) return;
    float t0 = 0.0f, t1 = 1.0f;
    float dx = (float)(x1 - x0), dy = (float)(y1 - y0);
    float p[4] = { -dx, dx, -dy, dy };
    float q[4] = { (float)(x0 - bx0), (float)(bx1 - x0), (float)(y0 - by0), (float)(by1 - y0) };
    for (int i = 0; i < 4; i++) {
        if (p[i] == 0.0f) {
            if (q[i] < 0.0f) return;
        } else {
            float r = q[i] / p[i];
            if (p[i] < 0.0f) {
                if (r > t1) return;
                if (r > t0) t0 = r;
            } else {
                if (r < t0) return;
                if (r < t1) t1 = r;
            }
        }
    }
    int ix0 = fast_roundi((float)x0 + t0 * dx);
    int iy0 = fast_roundi((float)y0 + t0 * dy);
    int ix1 = fast_roundi((float)x0 + t1 * dx);
    int iy1 = fast_roundi((float)y0 + t1 * dy);
    int adx = abs(ix1 - ix0), sx = ix0 < ix1 ? 1 : -1;
    int ady = -abs(iy1 - iy0), sy = iy0 < iy1 ? 1 : -1;
    int err = adx + ady;
    int steps = 0;
    for (;;) {
        if (ix0 >= cx0 && ix0 + 1 < cx1 && iy0 >= cy0 && iy0 + 1 < cy1) {
            va[(size_t)iy0 * st + ix0] = Y;
            va[(size_t)iy0 * st + ix0 + 1] = Y;
            va[(size_t)(iy0 + 1) * st + ix0] = Y;
            uint8_t *uv = va + uvo + (size_t)(iy0 >> 1) * uvs + (ix0 & ~1);
            uv[0] = U;
            uv[1] = V;
        }
        if ((ix0 == ix1 && iy0 == iy1) || ++steps > 600) break;
        int e2 = err * 2;
        if (e2 >= ady) { err += ady; ix0 += sx; }
        if (e2 <= adx) { err += adx; iy0 += sy; }
    }
}

static void mat3_mul(const float A[9], const float B[9], float C[9]) {
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 3; c++)
            C[r * 3 + c] = A[r * 3 + 0] * B[0 * 3 + c] +
                           A[r * 3 + 1] * B[1 * 3 + c] +
                           A[r * 3 + 2] * B[2 * 3 + c];
}

static void quat_to_rot3(float qw, float qx, float qy, float qz, float R[9]) {
    float n = sqrtf(qw * qw + qx * qx + qy * qy + qz * qz);
    if (n < 1e-6f) {
        memset(R, 0, 9 * sizeof(float));
        R[0] = R[4] = R[8] = 1.0f;
        return;
    }
    float w = qw / n, x = qx / n, y = qy / n, z = qz / n;
    R[0] = 1.0f - 2.0f * (y * y + z * z); R[1] = 2.0f * (x * y - z * w);        R[2] = 2.0f * (x * z + y * w);
    R[3] = 2.0f * (x * y + z * w);        R[4] = 1.0f - 2.0f * (x * x + z * z); R[5] = 2.0f * (y * z - x * w);
    R[6] = 2.0f * (x * z - y * w);        R[7] = 2.0f * (y * z + x * w);        R[8] = 1.0f - 2.0f * (x * x + y * y);
}

static void draw_stereo_hud_nv12(uint8_t *va, uint32_t w, uint32_t h,
                                 uint32_t st, uint32_t uvs, uint32_t uvo, uint32_t eye) {
    if (!g_ctrl) return;
    uint32_t hud_on  = __atomic_load_n(&g_ctrl->hud_active, __ATOMIC_ACQUIRE);
    uint32_t mmap_on = __atomic_load_n(&g_ctrl->mmap_active, __ATOMIC_ACQUIRE);
    if (!hud_on && !mmap_on) return;

    int aw = (w >= 928u) ? 928 : (int)w;
    int ah = (int)h;

    static const uint8_t PAL[5][3] = {
        { 215, 220,  40 }, /* 0: Quest Cyan */
        { 195,  45, 195 }, /* 1: Warm Amber */
        { 165, 210, 225 }, /* 2: Bright Magenta */
        { 210,  50,  55 }, /* 3: Bright Lime Green */
        { 240, 128, 128 }, /* 4: Crisp White */
    };

    uint8_t pct = 0;
    char txt[60];
    txt[0] = '\0';

    /* 1. Draw all MSH3 world 3D edges (room mesh + 3D center crosshair) first */
    if (hud_on) {
        /* Lock-free seqlock read of live 100 Hz on-device IMU quaternion (<5 ms rotational latency!) */
        float qw = 1.0f, qx = 0.0f, qy = 0.0f, qz = 0.0f;
        for (int tries = 0; tries < 4; tries++) {
            uint32_t s1 = __atomic_load_n(&g_ctrl->imu_seq, __ATOMIC_ACQUIRE);
            if (s1 & 1u) continue;
            qw = g_ctrl->imu_qw; qx = g_ctrl->imu_qx; qy = g_ctrl->imu_qy; qz = g_ctrl->imu_qz;
            uint32_t s2 = __atomic_load_n(&g_ctrl->imu_seq, __ATOMIC_ACQUIRE);
            if (s1 == s2) break;
        }

        /* Read from frozen front buffer (double-buffered -> zero mid-frame breaks or blinking!) */
        uint32_t front = __atomic_load_n(&g_ctrl->hud_front, __ATOMIC_ACQUIRE) & 1u;
        uint16_t ne = g_ctrl->hud_slot[front].n_edges;
        if (ne > STEREO_MAX_EDGES) ne = STEREO_MAX_EDGES;
        float fx = g_ctrl->hud_slot[front].fx, fy = g_ctrl->hud_slot[front].fy;
        float cx = g_ctrl->hud_slot[front].cx, cy = g_ctrl->hud_slot[front].cy;
        float base_off = (eye == 1u) ? g_ctrl->hud_slot[front].baseline_m : 0.0f;
        float tw[3] = { g_ctrl->hud_slot[front].t_wc[0], g_ctrl->hud_slot[front].t_wc[1], g_ctrl->hud_slot[front].t_wc[2] };
        float R_ref[9];
        memcpy(R_ref, g_ctrl->hud_slot[front].R_imu_ref, sizeof R_ref);
        pct = g_ctrl->hud_slot[front].hud_pct;
        memcpy(txt, g_ctrl->hud_slot[front].hud_text, sizeof txt);
        txt[59] = '\0';

        /* Compute live R_wc = P_imu_to_cam * (R_ref * R_imu) * P_imu_to_cam^T, then R_cw = R_wc^T */
        static const float P_ic[9]  = { 0, 1, 0,  0, 0, 1,  1, 0, 0 };
        static const float P_ict[9] = { 0, 0, 1,  1, 0, 0,  0, 1, 0 };
        float R_imu[9], R_wi[9], tmp[9], R_wc[9];
        quat_to_rot3(qw, qx, qy, qz, R_imu);
        mat3_mul(R_ref, R_imu, R_wi);
        mat3_mul(P_ic, R_wi, tmp);
        mat3_mul(tmp, P_ict, R_wc);
        float R00 = R_wc[0], R01 = R_wc[3], R02 = R_wc[6];
        float R10 = R_wc[1], R11 = R_wc[4], R12 = R_wc[7];
        float R20 = R_wc[2], R21 = R_wc[5], R22 = R_wc[8];

        const float Z_NEAR = 0.25f;

        /* If calibrated raw per-eye matrices (CAM2) were provided, project directly into the
         * exact raw Left/Right NV12 camera frames (fixes 19+ px stereo disparity / depth float!). */
        int use_cam2 = (__atomic_load_n(&g_ctrl->cam2_valid, __ATOMIC_ACQUIRE) != 0 && eye < 2u);
        float c_fx = fx, c_fy = fy, c_cx = cx, c_cy = cy;
        float cR[9] = { 1,0,0, 0,1,0, 0,0,1 };
        float ct[3] = { -base_off, 0.0f, 0.0f };
        if (use_cam2) {
            c_fx = g_ctrl->cam2[eye].fx;
            c_fy = g_ctrl->cam2[eye].fy;
            c_cx = g_ctrl->cam2[eye].cx;
            c_cy = g_ctrl->cam2[eye].cy;
            memcpy(cR, g_ctrl->cam2[eye].R, sizeof cR);
            memcpy(ct, g_ctrl->cam2[eye].t, sizeof ct);
        }

        /* On-device 60 Hz 3D->2D projection of all smooth world-locked mesh edges! */
        for (uint16_t i = 0; i < ne; i++) {
            const stereo_edge3d_t e = g_ctrl->hud_slot[front].edges[i];
            float ax = e.ax_mm * 0.001f - tw[0], ay = e.ay_mm * 0.001f - tw[1], az = e.az_mm * 0.001f - tw[2];
            float bx = e.bx_mm * 0.001f - tw[0], by = e.by_mm * 0.001f - tw[1], bz = e.bz_mm * 0.001f - tw[2];

            float arx = R00 * ax + R01 * ay + R02 * az;
            float ary = R10 * ax + R11 * ay + R12 * az;
            float arz = R20 * ax + R21 * ay + R22 * az;

            float brx = R00 * bx + R01 * by + R02 * bz;
            float bry = R10 * bx + R11 * by + R12 * bz;
            float brz = R20 * bx + R21 * by + R22 * bz;

            float acx = cR[0] * arx + cR[1] * ary + cR[2] * arz + ct[0];
            float acy = cR[3] * arx + cR[4] * ary + cR[5] * arz + ct[1];
            float acz = cR[6] * arx + cR[7] * ary + cR[8] * arz + ct[2];

            float bcx = cR[0] * brx + cR[1] * bry + cR[2] * brz + ct[0];
            float bcy = cR[3] * brx + cR[4] * bry + cR[5] * brz + ct[1];
            float bcz = cR[6] * brx + cR[7] * bry + cR[8] * brz + ct[2];

            if (acz < Z_NEAR && bcz < Z_NEAR) continue;
            if (acz < Z_NEAR) {
                float t = (Z_NEAR - acz) / (bcz - acz);
                acx += t * (bcx - acx); acy += t * (bcy - acy); acz = Z_NEAR;
            } else if (bcz < Z_NEAR) {
                float t = (Z_NEAR - bcz) / (acz - bcz);
                bcx += t * (acx - bcx); bcy += t * (acy - bcy); bcz = Z_NEAR;
            }

            int x0 = (int)(c_fx * (acx / acz) + c_cx);
            int y0 = (int)(c_fy * (acy / acz) + c_cy);
            int x1 = (int)(c_fx * (bcx / bcz) + c_cx);
            int y1 = (int)(c_fy * (bcy / bcz) + c_cy);

            if ((x0 < -40 && x1 < -40) || (x0 > aw + 40 && x1 > aw + 40) ||
                (y0 < -40 && y1 < -40) || (y0 > ah + 40 && y1 > ah + 40))
                continue;

            const uint8_t *col = PAL[e.col < 5u ? e.col : 1u];
            nv12_line(va, st, uvs, uvo, aw, ah, x0, y0, x1, y1, col[0], col[1], col[2]);
        }
    }

    /* 2. Draw 2D translucent dark minimap backdrop ON TOP of room mesh,
     * 3. Then draw 60 Hz on-device rotating minimap edges + "You Are Here" arrow ON TOP! */
    if (mmap_on) {
        uint8_t mm = __atomic_load_n(&g_ctrl->mmap_corner, __ATOMIC_ACQUIRE);
        if (mm >= 1u && mm <= 4u) {
            int mx0 = 0, my0 = 0, mx1 = 0, my1 = 0;
            switch (mm) {
            case 1u: mx0 = 20;       my0 = 70;       mx1 = 240;     my1 = 260;     break; /* tl */
            case 2u: mx0 = aw - 240; my0 = 70;       mx1 = aw - 20; my1 = 260;     break; /* tr */
            case 3u: mx0 = 20;       my0 = ah - 210; mx1 = 240;     my1 = ah - 20; break; /* bl */
            case 4u: mx0 = aw - 240; my0 = ah - 210; mx1 = aw - 20; my1 = ah - 20; break; /* br */
            default: break;
            }
            nv12_darken_rect(va, st, aw, ah, mx0, my0, mx1, my1);
            nv12_box(va, st, uvs, uvo, aw, ah, mx0, my0, mx1, my1, 1, 128, 128, 128);

            uint32_t mfront = __atomic_load_n(&g_ctrl->mmap_front, __ATOMIC_ACQUIRE) & 1u;
            uint16_t mne = g_ctrl->mmap_slot[mfront].n_edges;
            if (mne > STEREO_MAX_MMAP_EDGES) mne = STEREO_MAX_MMAP_EDGES;

            float yaw   = (float)((now_us() % 12566370ULL) * 5.0e-7);
            float cyw = fast_cosf(yaw), syw = fast_sinf(yaw);
            const float cp = 0.8869949f, sp = 0.4617792f; /* cos/sin(0.48 rad) */
            float scale = 82.0f;
            float mcx = 0.5f * (float)(mx0 + mx1);
            float mcy = 0.5f * (float)(my0 + my1);
            int cx0 = mx0 + 2, cy0 = my0 + 2, cx1 = mx1 - 2, cy1 = my1 - 2;

            for (uint16_t i = 0; i < mne; i++) {
                const stereo_edge3d_t e = g_ctrl->mmap_slot[mfront].edges[i];
                float ax = e.ax_mm * 0.0001f, ay = e.ay_mm * 0.0001f, az = e.az_mm * 0.0001f;
                float bx = e.bx_mm * 0.0001f, by = e.by_mm * 0.0001f, bz = e.bz_mm * 0.0001f;

                float axr =  ax * cyw + az * syw;
                float azr = -ax * syw + az * cyw;
                float bxr =  bx * cyw + bz * syw;
                float bzr = -bx * syw + bz * cyw;

                int x0 = fast_roundi(mcx + axr * scale);
                int y0 = fast_roundi(mcy + (ay * cp - azr * sp) * scale);
                int x1 = fast_roundi(mcx + bxr * scale);
                int y1 = fast_roundi(mcy + (by * cp - bzr * sp) * scale);

                const uint8_t *col = PAL[e.col < 5u ? e.col : 0u];
                nv12_line_clip(va, st, uvs, uvo, cx0, cy0, cx1, cy1, x0, y0, x1, y1, col[0], col[1], col[2]);
            }

            /* Bright magenta (col = 2) 4-edge "You Are Here" arrow */
            float mpos[4];
            memcpy(mpos, g_ctrl->mmap_pos, sizeof mpos);
            float ux = mpos[0], uy = mpos[1], uz = mpos[2], uyaw = mpos[3];
            float fx = fast_sinf(uyaw), fz = fast_cosf(uyaw);
            float rx = fast_cosf(uyaw), rz = -fast_sinf(uyaw);

            float pts[4][3] = {
                { ux,                           uy, uz                           }, /* 0: tail */
                { ux + 0.16f * fx,              uy, uz + 0.16f * fz              }, /* 1: tip  */
                { ux + 0.08f * fx - 0.08f * rx, uy, uz + 0.08f * fz - 0.08f * rz }, /* 2: left wing */
                { ux + 0.08f * fx + 0.08f * rx, uy, uz + 0.08f * fz + 0.08f * rz }, /* 3: right wing */
            };
            int sx[4], sy[4];
            for (int k = 0; k < 4; k++) {
                float pxr =  pts[k][0] * cyw + pts[k][2] * syw;
                float pzr = -pts[k][0] * syw + pts[k][2] * cyw;
                sx[k] = fast_roundi(mcx + pxr * scale);
                sy[k] = fast_roundi(mcy + (pts[k][1] * cp - pzr * sp) * scale);
            }
            static const int a_edges[4][2] = { {0, 1}, {1, 2}, {1, 3}, {2, 3} };
            const uint8_t *mcol = PAL[2];
            for (int k = 0; k < 4; k++) {
                int a = a_edges[k][0], b = a_edges[k][1];
                nv12_line_clip(va, st, uvs, uvo, cx0, cy0, cx1, cy1,
                               sx[a], sy[a], sx[b], sy[b], mcol[0], mcol[1], mcol[2]);
            }
        }
    }

    /* Clean static top stats bar */
    if (hud_on) {
        int px0 = 140, px1 = aw - 140;
        nv12_rect(va, st, uvs, uvo, aw, ah, px0, 14, px1, 56, 24, 128, 128);
        nv12_box(va, st, uvs, uvo, aw, ah, px0, 14, px1, 56, 1, 180, 128, 128);
        int bx0 = px0 + 10, bx1 = px1 - 10;
        int fw = ((bx1 - bx0) * (pct > 100 ? 100 : pct)) / 100;
        nv12_rect(va, st, uvs, uvo, aw, ah, bx0, 44, bx1, 51, 50, 128, 128);
        if (fw > 0) nv12_rect(va, st, uvs, uvo, aw, ah, bx0, 44, bx0 + fw, 51, 185, 220, 40);
        nv12_text(va, st, uvs, uvo, aw, ah, bx0 + 4, 22, 2, txt);
    }
}

static int write_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    while (n > 0) {
        ssize_t w = send(fd, p, n, MSG_NOSIGNAL);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        p += (size_t)w;
        n -= (size_t)w;
    }
    return 0;
}

static int ensure_sock_tx(void) {
    if (g_sock >= 0) return g_sock;
    char spath[256];
    pthread_mutex_lock(&g_mu);
    snprintf(spath, sizeof spath, "%s", g_sock_path);
    pthread_mutex_unlock(&g_mu);
    if (!spath[0]) return -1;
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;
    struct timeval tv = { .tv_sec = 0, .tv_usec = 200000 };
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    struct sockaddr_un sa;
    memset(&sa, 0, sizeof sa);
    sa.sun_family = AF_UNIX;
    snprintf(sa.sun_path, sizeof sa.sun_path, "%s", spath);
    if (connect(fd, (struct sockaddr *)&sa, sizeof sa) < 0) {
        close(fd);
        return -1;
    }
    g_sock = fd;
    return fd;
}

static void close_sock_tx(void) {
    if (g_sock >= 0) { close(g_sock); g_sock = -1; }
}

static void ensure_got_chained(void);

/* Dedicated sender thread: never blocks DisplaySink's push_frame thread.
 * Also self-heals GOT hooks if another mod (e.g. realview_wide) overwrote them after us. */
static void *tx_thread(void *arg) {
    (void)arg;
    for (;;) {
        q_item_t item;
        pthread_mutex_lock(&g_q_mu);
        while (g_q_count == 0) {
            if (!is_active()) {
                close_sock_tx();
                struct timespec ts;
                clock_gettime(CLOCK_REALTIME, &ts);
                ts.tv_nsec += 250000000L;
                if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
                pthread_cond_timedwait(&g_q_cv, &g_q_mu, &ts);
            } else {
                struct timespec ts;
                clock_gettime(CLOCK_REALTIME, &ts);
                ts.tv_nsec += 250000000L;
                if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
                pthread_cond_timedwait(&g_q_cv, &g_q_mu, &ts);
                if (g_q_count == 0) {
                    pthread_mutex_unlock(&g_q_mu);
                    ensure_got_chained();
                    pthread_mutex_lock(&g_q_mu);
                }
            }
        }
        item = g_q[g_q_head];
        g_q_head = (g_q_head + 1) % Q_CAP;
        g_q_count--;
        pthread_mutex_unlock(&g_q_mu);

        if (is_active() && item.data) {
            int fd = ensure_sock_tx();
            if (fd >= 0) {
                if (write_all(fd, &item.ih, sizeof item.ih) < 0 ||
                    write_all(fd, item.data, item.ih.data_len) < 0)
                    close_sock_tx();
            }
        }
        free(item.data);
    }
    return NULL;
}

static void enqueue_frame(const stereo_ipc_hdr_t *ih, uint8_t *data) {
    pthread_mutex_lock(&g_q_mu);
    if (g_q_count == Q_CAP) {
        /* Drop oldest pair (if oldest two share fb_ts within 5 ms) to preserve L+R sync */
        uint64_t t0 = g_q[g_q_head].ih.fb_ts;
        uint64_t t1 = g_q[(g_q_head + 1) % Q_CAP].ih.fb_ts;
        uint64_t dt = (t0 > t1) ? (t0 - t1) : (t1 - t0);
        int drop = (g_q_count >= 2 && dt <= 5000ULL) ? 2 : 1;
        for (int i = 0; i < drop; i++) {
            free(g_q[g_q_head].data);
            g_q_head = (g_q_head + 1) % Q_CAP;
            g_q_count--;
        }
    }
    int tail = (g_q_head + g_q_count) % Q_CAP;
    g_q[tail].ih = *ih;
    g_q[tail].data = data;
    g_q_count++;
    pthread_cond_signal(&g_q_cv);
    pthread_mutex_unlock(&g_q_mu);
}

static int hook_acquire(void *h, int type, uint8_t *plane) {
    int r = real_acquire(h, type, plane);
    if (r != 0 || type != PLANE_TYPE_VIDEO) return r;
    const uint8_t *sink = plane - SINK_PLANE_AT;
    if (*(void *const *)(sink + SINK_HANDLE_AT) != h) return r;

    pthread_mutex_lock(&g_mu);
    uint32_t eye = 0;
    for (int i = 0; i < N_PLANES; i++)
        if (g_planes[i].used && !g_planes[i].drone) eye++;
    for (int i = 0; i < N_PLANES; i++) {
        if (!g_planes[i].used) {
            g_planes[i].used = true;
            g_planes[i].sink = sink;
            g_planes[i].h = h;
            g_planes[i].plane = *plane;
            g_planes[i].drone = (*(void *const *)(sink + SINK_SMOOTHER_AT) != NULL);
            g_planes[i].eye = eye & 1u;
            g_planes[i].next_us = 0;
            break;
        }
    }
    pthread_mutex_unlock(&g_mu);
    return r;
}

static int hook_release(void *h, uint8_t plane) {
    pthread_mutex_lock(&g_mu);
    for (int i = 0; i < N_PLANES; i++)
        if (g_planes[i].used && g_planes[i].h == h && g_planes[i].plane == plane)
            memset(&g_planes[i], 0, sizeof g_planes[i]);
    pthread_mutex_unlock(&g_mu);
    return real_release(h, plane);
}

static int hook_push(void *h, uint8_t plane, void *frame_ptr) {
    if (!is_active() || !frame_ptr)
        return real_push(h, plane, frame_ptr);

    const uint8_t *fb = (const uint8_t *)frame_ptr;
    uint32_t fmt = rd32(fb + FB_FORMAT);
    uint32_t w   = rd32(fb + FB_W);
    uint32_t h_px = rd32(fb + FB_H);
    uint32_t st  = rd32(fb + FB_STRIDE);
    uint32_t uvs = rd32(fb + FB_UV_STRIDE);
    uint32_t uvo = rd32(fb + FB_UV_OFF);
    uint64_t mh  = rd64(fb + FB_MEM_HANDLE);
    uint64_t fts = rd64(fb + FB_TS);

    if (fmt != FMT_NV12 || w < 64 || h_px < 64 || w > DIM_MAX || h_px > DIM_MAX || st < w || uvo < (uint64_t)st * h_px)
        return real_push(h, plane, frame_ptr);

    pthread_mutex_lock(&g_mu);
    int slot = -1;
    for (int i = 0; i < N_PLANES; i++) {
        if (g_planes[i].used && g_planes[i].h == h && g_planes[i].plane == plane) {
            if (g_planes[i].sink && *(void *const *)(g_planes[i].sink + SINK_SMOOTHER_AT))
                g_planes[i].drone = true;
            if (!g_planes[i].drone) slot = i;
            break;
        }
    }
    /* Auto-register already-open Real View planes when hook was injected mid-session */
    if (slot < 0 && w == 1280u && h_px == 720u) {
        uint32_t eye = 0;
        for (int i = 0; i < N_PLANES; i++)
            if (g_planes[i].used && !g_planes[i].drone) eye++;
        for (int i = 0; i < N_PLANES; i++) {
            if (!g_planes[i].used) {
                g_planes[i].used = true;
                g_planes[i].sink = NULL;
                g_planes[i].h = h;
                g_planes[i].plane = plane;
                g_planes[i].drone = false;
                g_planes[i].eye = eye & 1u;
                g_planes[i].next_us = 0;
                slot = i;
                break;
            }
        }
    }
    if (slot < 0 || !hal_mem_map || !hal_mem_unmap) {
        pthread_mutex_unlock(&g_mu);
        return real_push(h, plane, frame_ptr);
    }

    uint64_t t = now_us();
    uint32_t fps = g_ctrl ? __atomic_load_n(&g_ctrl->fps, __ATOMIC_RELAXED) : 10u;
    if (fps < 1u || fps > 30u) fps = 10u;
    uint64_t period = 1000000ULL / fps;
    uint32_t eye = g_planes[slot].eye;
    uint32_t bit = 1u << (eye & 1u);

    /* Symmetric hardware-shutter sync on fb_ts: whichever eye arrives first starts the pair,
     * and the other eye matches within +/-4 ms of g_cur_fb_ts (0-17 us real skew). */
    bool take = false;
    uint64_t diff = (fts >= g_cur_fb_ts) ? (fts - g_cur_fb_ts) : (g_cur_fb_ts - fts);
    if (g_cur_fb_ts != 0 && diff <= 4000ULL && !(g_cur_mask & bit)) {
        g_cur_mask |= bit;
        take = true;
    } else if (fts >= g_next_fb_ts || (g_next_fb_ts > fts && g_next_fb_ts - fts > 2000000ULL)) {
        g_cur_fb_ts = fts;
        g_cur_mask = bit;
        g_next_fb_ts = (g_next_fb_ts + period > fts + 8000ULL) ? (g_next_fb_ts + period) : (fts + period);
        take = true;
    }
    bool hud_on = g_ctrl && (__atomic_load_n(&g_ctrl->hud_active, __ATOMIC_ACQUIRE) != 0 ||
                             __atomic_load_n(&g_ctrl->mmap_active, __ATOMIC_ACQUIRE) != 0);
    if (!take && !hud_on) {
        pthread_mutex_unlock(&g_mu);
        return real_push(h, plane, frame_ptr);
    }

    uint32_t sc = g_ctrl ? __atomic_load_n(&g_ctrl->scale, __ATOMIC_RELAXED) : 2u;
    uint32_t s = (sc == 1u) ? 1u : 2u;
    uint32_t luma_only = g_ctrl ? (__atomic_load_n(&g_ctrl->luma_only, __ATOMIC_RELAXED) ? 1u : 0u) : 0u;
    pthread_mutex_unlock(&g_mu);

    uint8_t *va = NULL;
    if (hal_mem_map(mh, (void **)&va) == 0 && va) {
        /* 1. Copy CLEAN raw frame first (never contaminate saved 3DGS frames with HUD!) */
        if (take) {
            uint32_t ow = (w / s) & ~1u;
            uint32_t oh = (h_px / s) & ~1u;
            size_t pix_len = luma_only ? ((size_t)ow * oh) : ((size_t)ow * oh * 3u / 2u);
            uint8_t *out = (uint8_t *)malloc(pix_len);
            if (out) {
                uint8_t row[DIM_MAX];
                uint8_t *d = out;
                for (uint32_t y = 0; y < oh; y++, d += ow) {
                    if (s == 1) { memcpy(d, va + (size_t)y * st, ow); continue; }
                    memcpy(row, va + (size_t)y * s * st, w);
                    for (uint32_t x = 0; x < ow; x++) d[x] = row[x * s];
                }
                if (!luma_only) {
                    for (uint32_t y = 0; y < oh / 2; y++, d += ow) {
                        if (s == 1) { memcpy(d, va + uvo + (size_t)y * uvs, ow); continue; }
                        memcpy(row, va + uvo + (size_t)y * s * uvs, w);
                        for (uint32_t x = 0; x < ow; x += 2) memcpy(d + x, row + (size_t)x * s, 2);
                    }
                }
                stereo_ipc_hdr_t ih = {
                    .t_us = t, .fb_ts = fts, .eye = eye, .w = ow, .h = oh,
                    .fmt = luma_only ? STEREO_FMT_Y8 : STEREO_FMT_NV12,
                    .data_len = (uint32_t)pix_len,
                };
                enqueue_frame(&ih, out);
            }
        }
        /* 2. Draw 3D stereo AR HUD directly onto BOTH eyes' NV12 display frame! */
        if (hud_on)
            draw_stereo_hud_nv12(va, w, h_px, st, uvs, uvo, eye);

        hal_mem_unmap(mh);
    }
    return real_push(h, plane, frame_ptr);
}

static struct {
    const char *sym;
    void *fn, **real;
    void **slot;
    void *orig;
    bool done;
} HOOKS[] = {
    { "duss_hal_display_aquire_plane", (void *)hook_acquire, (void **)&real_acquire, NULL, NULL, false },
    { "duss_hal_display_push_frame",   (void *)hook_push,    (void **)&real_push,    NULL, NULL, false },
    { "duss_hal_display_release_plane",(void *)hook_release, (void **)&real_release, NULL, NULL, false },
};
#define N_HOOKS (sizeof HOOKS / sizeof HOOKS[0])

static void install_slot(size_t i, void **slot, void *orig) {
    uintptr_t pg = (uintptr_t)sysconf(_SC_PAGESIZE);
    uintptr_t page = (uintptr_t)slot & ~(pg - 1);
    if (mprotect((void *)page, pg, PROT_READ | PROT_WRITE) == 0) {
        void *cur = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
        Dl_info di;
        bool is_self = (cur == HOOKS[i].fn) ||
                       (cur && dladdr(cur, &di) && di.dli_fname && strstr(di.dli_fname, "stereo_cam.so"));
        *HOOKS[i].real = (cur && !is_self) ? cur : orig;
        __atomic_store_n(slot, HOOKS[i].fn, __ATOMIC_SEQ_CST);
        mprotect((void *)page, pg, PROT_READ);
        HOOKS[i].slot = slot;
        HOOKS[i].orig = orig;
        HOOKS[i].done = true;
    }
}

static void ensure_got_chained(void) {
    pthread_mutex_lock(&g_mu);
    for (size_t i = 0; i < N_HOOKS; i++) {
        if (HOOKS[i].slot && __atomic_load_n(HOOKS[i].slot, __ATOMIC_RELAXED) != HOOKS[i].fn)
            install_slot(i, HOOKS[i].slot, HOOKS[i].orig);
    }
    pthread_mutex_unlock(&g_mu);
}

static bool ends_with(const char *s, const char *end) {
    size_t n = s ? strlen(s) : 0, m = strlen(end);
    return n >= m && !strcmp(s + n - m, end);
}

static int hook_cb(struct dl_phdr_info *info, size_t size, void *data) {
    (void)size; (void)data;
    if (!ends_with(info->dlpi_name, SINK_LIB)) return 0;
    const ElfW(Dyn) *dyn = NULL;
    for (unsigned i = 0; i < info->dlpi_phnum; i++)
        if (info->dlpi_phdr[i].p_type == PT_DYNAMIC)
            dyn = (const ElfW(Dyn) *)(info->dlpi_addr + info->dlpi_phdr[i].p_vaddr);
    const ElfW(Sym) *symtab = NULL;
    const char *strtab = NULL;
    const ElfW(Rela) *jmprel = NULL;
    size_t pltrelsz = 0;
    for (const ElfW(Dyn) *d = dyn; d && d->d_tag != DT_NULL; d++) {
        uintptr_t v = (uintptr_t)d->d_un.d_ptr;
        if (v && v < info->dlpi_addr) v += (uintptr_t)info->dlpi_addr;
        if (d->d_tag == DT_SYMTAB) symtab = (const ElfW(Sym) *)v;
        else if (d->d_tag == DT_STRTAB) strtab = (const char *)v;
        else if (d->d_tag == DT_JMPREL) jmprel = (const ElfW(Rela) *)v;
        else if (d->d_tag == DT_PLTRELSZ) pltrelsz = d->d_un.d_val;
    }
    if (!symtab || !strtab || !jmprel) return 0;
    void *hal = dlopen("libduml_hal.so", RTLD_NOW | RTLD_NOLOAD);
    if (!hal) return 0;
    for (size_t i = 0; i < N_HOOKS; i++) {
        if (HOOKS[i].done) continue;
        void *orig = dlsym(hal, HOOKS[i].sym);
        if (!orig) continue;
        for (size_t o = 0; o < pltrelsz / sizeof *jmprel; o++) {
            if (!strcmp(strtab + symtab[ELF64_R_SYM(jmprel[o].r_info)].st_name, HOOKS[i].sym)) {
                void **slot = (void **)(info->dlpi_addr + jmprel[o].r_offset);
                install_slot(i, slot, orig);
            }
        }
    }
    return 0;
}

/* Called ONCE by bin/stereo_cam via ptrace inject_call() inside dji_media_server.
 * arg format: "<ctrl_shm_path>,<unix_sock_path>" */
__attribute__((visibility("default"))) int stereo_cam_arm(const char *arg);
__attribute__((visibility("default"))) int stereo_cam_arm(const char *arg) {
    if (!arg) return -1;
    char cpath[256] = {0}, spath[256] = {0};
    if (sscanf(arg, "%255[^,],%255s", cpath, spath) != 2)
        return -2;

    pthread_mutex_lock(&g_mu);
    if (!g_ctrl) {
        int cfd = open(cpath, O_RDONLY | O_CLOEXEC);
        if (cfd >= 0) {
            void *p = mmap(NULL, sizeof(stereo_ctrl_t), PROT_READ, MAP_SHARED, cfd, 0);
            close(cfd);
            if (p != MAP_FAILED) g_ctrl = (stereo_ctrl_t *)p;
        }
    }
    if (spath[0]) snprintf(g_sock_path, sizeof g_sock_path, "%s", spath);
    if (!g_armed) {
        void *hal = dlopen("libduml_hal.so", RTLD_NOW | RTLD_NOLOAD);
        if (hal) {
            hal_mem_map   = (mem_map_fn)dlsym(hal, "duss_hal_mem_map");
            hal_mem_unmap = (mem_unmap_fn)dlsym(hal, "duss_hal_mem_unmap");
        }
        dl_iterate_phdr(hook_cb, NULL);
        g_armed = 1;
    }
    if (!g_tx_started) {
        pthread_t th;
        if (pthread_create(&th, NULL, tx_thread, NULL) == 0) {
            pthread_detach(th);
            g_tx_started = 1;
        }
    }
    pthread_mutex_unlock(&g_mu);
    return g_ctrl ? 0 : -3;
}

/* ---- dji_glasses O4 link banner suppression while stereo_cam is streaming ----
 *
 * In 3D Real View, DJI's "Connection failed. Try to link..." toast (kind=8, code=12)
 * and "Connecting to DJI O4 Air Unit" capsule (kind=6, code=16) are rendered by
 * dji_glasses (libew_gls.so) and composited to BOTH eyes by ComposerDSP, so hiding
 * VOP 0's GUI plane alone does not hide them.
 *
 * Interposing the same libew_gls.so PLT hooks used by mods/analog (stock_ui.c) hides
 * only those two O4 link notifications while ctrl.shm active != 0 (leaving low-battery,
 * overheating, and all other alerts untouched), and cleanly restores them on stop.
 * Chains via dlsym(RTLD_NEXT, ...) to coexist with mods/analog and core.display.
 */
#define EW_NOTE_KIND 0x80
#define EW_NOTE_CODE 0x84

static int ew_is_note(const void *n, int kind, int code) {
    return n && *(const int32_t *)((const char *)n + EW_NOTE_KIND) == kind &&
           *(const int32_t *)((const char *)n + EW_NOTE_CODE) == code;
}

static const tg_host *g_host;
static const tg_display_api *g_ui_disp;
static void *volatile g_ui_root;
static volatile int g_ui_hide;
static volatile int g_ui_mode = 1; /* 0 = off, 1 = streaming, 2 = always */
static char g_ui_ctrl_path[256];

static int   (*g_ui_count)(void *);
static void *(*g_ui_at)(void *, int);
static void  (*g_ui_set_visible)(void *, unsigned char);
static void  (*g_ui_capsule_event)(void *, void *);
static void  (*g_ui_toast_event)(void *, void *);
static void *g_vmt_notes;
static void *g_vmt_capsule;
static void *g_vmt_toast;

__attribute__((visibility("default"))) int CoreRoot__DoesNeedUpdate(void *root);
__attribute__((visibility("default"))) int CoreRoot__DoesNeedUpdate(void *root) {
    static int (*real)(void *);
    if (!real) real = (int (*)(void *))dlsym(RTLD_NEXT, "CoreRoot__DoesNeedUpdate");
    __atomic_store_n(&g_ui_root, root, __ATOMIC_RELAXED);
    return real ? real(root) : 0;
}

__attribute__((visibility("default"))) void DuNotificationViewCapsule_UpdateCaption(void *self, void *note);
__attribute__((visibility("default"))) void DuNotificationViewCapsule_UpdateCaption(void *self, void *note) {
    static void (*real)(void *, void *);
    if (!real) real = (void (*)(void *, void *))dlsym(RTLD_NEXT, "DuNotificationViewCapsule_UpdateCaption");
    if (__atomic_load_n(&g_ui_hide, __ATOMIC_ACQUIRE) && g_ui_set_visible && ew_is_note(note, 6, 16)) {
        g_ui_set_visible(self, 0);
        return;
    }
    if (real) real(self, note);
}

__attribute__((visibility("default"))) void DuNotificationViewToast_PopUpWithNotification(void *self, void *note);
__attribute__((visibility("default"))) void DuNotificationViewToast_PopUpWithNotification(void *self, void *note) {
    static void (*real)(void *, void *);
    if (!real) real = (void (*)(void *, void *))dlsym(RTLD_NEXT, "DuNotificationViewToast_PopUpWithNotification");
    if (__atomic_load_n(&g_ui_hide, __ATOMIC_ACQUIRE) && ew_is_note(note, 8, 12))
        note = NULL;
    if (real) real(self, note);
}

static void *ui_child(void *group, void *vmt) {
    if (!group || !vmt || !g_ui_count || !g_ui_at) return NULL;
    for (int i = 0, n = g_ui_count(group); i < n; i++) {
        void *v = g_ui_at(group, i);
        if (v && *(void **)v == vmt) return v;
    }
    return NULL;
}

static void ui_banner_apply(void *arg) {
    (void)arg;
    void *root = __atomic_load_n(&g_ui_root, __ATOMIC_RELAXED);
    if (!root) return;
    void *notes = ui_child(root, g_vmt_notes);
    void *c = ui_child(notes, g_vmt_capsule);
    void *t = ui_child(notes, g_vmt_toast);
    if (c && g_ui_capsule_event) g_ui_capsule_event(c, c);
    if (t && g_ui_toast_event)   g_ui_toast_event(t, t);
    if (g_host) {
        int hide = __atomic_load_n(&g_ui_hide, __ATOMIC_RELAXED);
        TG_LOG(g_host, TG_INFO, "O4 link banners %s (notes=%d cap=%d toast=%d)",
               hide ? "hidden" : "restored", notes != NULL, c != NULL, t != NULL);
    }
}

static void *ui_banner_thread(void *arg) {
    (void)arg;
    while (!dlopen("libew_gls.so", RTLD_NOW | RTLD_NOLOAD))
        usleep(200000);

    *(void **)&g_ui_count         = dlsym(RTLD_DEFAULT, "CoreGroup_CountViews");
    *(void **)&g_ui_at            = dlsym(RTLD_DEFAULT, "CoreGroup_GetViewAtIndex");
    *(void **)&g_ui_set_visible   = dlsym(RTLD_DEFAULT, "CoreGroup__OnSetVisible");
    *(void **)&g_ui_capsule_event = dlsym(RTLD_DEFAULT, "DuNotificationViewCapsule_onEvent");
    *(void **)&g_ui_toast_event   = dlsym(RTLD_DEFAULT, "DuNotificationViewToast_onEvent");
    g_vmt_notes                   = dlsym(RTLD_DEFAULT, "__vmt_DuNotificationViewView");
    g_vmt_capsule                 = dlsym(RTLD_DEFAULT, "__vmt_DuNotificationViewCapsule");
    g_vmt_toast                   = dlsym(RTLD_DEFAULT, "__vmt_DuNotificationViewToast");

    for (int i = 0; i < 50 && !g_ui_disp && g_host; i++) {
        g_ui_disp = (const tg_display_api *)g_host->service_get(TG_SERVICE_DISPLAY, 2);
        if (!g_ui_disp) usleep(200000);
    }

    int syms_ok = g_ui_count && g_ui_at && g_ui_set_visible &&
                  g_ui_capsule_event && g_ui_toast_event &&
                  g_vmt_notes && g_vmt_capsule && g_vmt_toast;
    if (g_host) {
        TG_LOG(g_host, syms_ok && g_ui_disp ? TG_INFO : TG_WARN,
               "ui banner hook armed (ctrl=%s syms=%d disp=%d)",
               g_ui_ctrl_path, syms_ok, g_ui_disp != NULL);
    }

    int was = 0;
    for (;;) {
        usleep(250000);
        int mode = __atomic_load_n(&g_ui_mode, __ATOMIC_ACQUIRE);
        int want = 0;
        if (mode != 0) {
            int fd = open(g_ui_ctrl_path, O_RDONLY | O_CLOEXEC);
            if (fd >= 0) {
                if (mode == 2) {
                    want = 1; /* "always": hide whenever Stereo Cam is enabled */
                } else {
                    uint32_t active = 0;
                    if (pread(fd, &active, sizeof active, 0) == (ssize_t)sizeof active && active != 0)
                        want = 1; /* "streaming": hide while PC client is connected */
                }
                close(fd);
            }
        }
        if (want == was) continue;
        __atomic_store_n(&g_ui_hide, want, __ATOMIC_RELEASE);
        if (g_ui_disp && g_ui_disp->ui_post && __atomic_load_n(&g_ui_root, __ATOMIC_RELAXED)) {
            if (g_ui_disp->ui_post(ui_banner_apply, NULL) == 0)
                was = want;
        }
    }
    return NULL;
}

static void ui_reload_cfg(void) {
    if (!g_host || !g_host->cfg_get) return;
    char v[32] = {0};
    int mode = 1; /* default: streaming */
    if (g_host->cfg_get(NULL, "hide_o4_popup", v, (int)sizeof v) > 0) {
        if (!strcmp(v, "off")) mode = 0;
        else if (!strcmp(v, "always")) mode = 2;
        else mode = 1;
    }
    __atomic_store_n(&g_ui_mode, mode, __ATOMIC_RELEASE);
}

__attribute__((visibility("default"))) void tg_mod_changed(int what) {
    if (what & TG_CHANGED_CONFIG) ui_reload_cfg();
}

/* Preload entry point when loaded into dji_glasses. */
__attribute__((visibility("default"))) int tg_mod_init(const tg_host *host) {
    g_host = host;
    if (!host || !host->path) return 0;
    ui_reload_cfg();
    char run[220];
    int n = host->path(TG_PATH_KIND_RUN, NULL, run, (int)sizeof run);
    if (n <= 0 || n >= (int)sizeof run) {
        TG_LOG(host, TG_WARN, "ui banner hook skipped: TG_PATH_KIND_RUN unavailable (%d)", n);
        return 0;
    }
    snprintf(g_ui_ctrl_path, sizeof g_ui_ctrl_path, "%s/ctrl.shm", run);
    pthread_t th;
    if (pthread_create(&th, NULL, ui_banner_thread, NULL) == 0) {
        pthread_detach(th);
    } else {
        TG_LOG(host, TG_WARN, "ui banner hook skipped: pthread_create failed");
    }
    return 0;
}
