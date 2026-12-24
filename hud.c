/*
 * hud.c — Transparent per-pixel BGRA AR coverage overlay on GFX1 (plane 6).
 *
 * Uses the exact DJI HAL (/dev/ion0 + /dev/dji_display) offsets verified in
 * tinkerglass/mods/pcdisplay/bridge/{dispout.c,hwdec.c}.
 *
 * SPDX-License-Identifier: AGPL-3.0-or-later
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/system_properties.h>
#include <unistd.h>

#include "hud.h"

#define HUD_W          960
#define HUD_H          720
#define HUD_X          ((1920 - HUD_W) / 2)
#define HUD_Y          ((1080 - HUD_H) / 2)
#define HUD_STRIDE     ((HUD_W * 4 + 255) & ~255)
#define HUD_BUFS       4
#define ACQUIRE_MODE   6
#define PLANE_GFX1     6

#define FRM_DESC_SZ    0x330
#define FRM_MEM        0x20
#define FRM_FMT        0x28
#define FRM_W          0x38
#define FRM_H          0x3c
#define FRM_STRIDE     0x40
#define FRM_LUMA_H     0x4c
#define FRM_VALID_A    0x50
#define FRM_PLANES     0xb0
#define PIXFMT_ARGB8   20015u

#define U32(p, o) (*(uint32_t *)((uint8_t *)(p) + (o)))
#define PTR(p, o) (*(void **)((uint8_t *)(p) + (o)))

typedef int (*pop_cb_t)(void *inst, int8_t plane, void *fb, void *user);

typedef struct __attribute__((packed)) {
    uint8_t  enable;
    uint8_t  glb_alpha_en;
    uint8_t  pre_blend;
    uint8_t  _pad0;
    uint32_t glb_alpha_val;
    uint8_t  alg;
    uint8_t  order;
    uint8_t  _pad1[2];
    uint32_t pos;
    int32_t  hoffset;
    int32_t  voffset;
} disp_blend_t;

static struct {
    int loaded;
    int (*initialize)(void *tbl);
    int (*device_open)(const char *name, void *cfg, void **h);
    int (*device_close)(void *h);
    int (*mem_alloc)(void *ion, void **mem, uint32_t size, uint32_t align, uint32_t a5, uint32_t a6);
    int (*mem_free)(void *mem);
    int (*mem_map)(void *mem, void **va);
    int (*mem_unmap)(void *mem);
    int (*mem_sync)(void *mem, int dir);
    int (*display_open)(void *dev, void **disp, uint8_t vop);
    int (*display_close)(void *dev, void **disp);
    int (*aquire_plane)(void *disp, uint8_t mode, int8_t *plane);
    int (*release_plane)(void *disp, int8_t plane);
    int (*register_cb)(void *disp, int8_t plane, pop_cb_t cb, void *user);
    int (*push_frame)(void *disp, int8_t plane, void *fb);
    int (*blending_set)(void *disp, int8_t plane, void *cfg);
} H;

static pthread_mutex_t g_hud_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_open;
static int g_restore_arhome;
static void *g_ion;
static void *g_disp_dev;
static void *g_disp;
static int8_t g_plane = -1;
static struct { void *desc; uint8_t *va; } g_bufs[HUD_BUFS];
static int g_buf_idx;

static int load_hal(void) {
    if (H.loaded) return 0;
    void *h = dlopen("libduml_hal.so", RTLD_NOW | RTLD_GLOBAL);
    if (!h) return -1;
#define L(f, n) do { *(void **)&H.f = dlsym(h, n); if (!H.f) return -1; } while (0)
    L(device_open,   "duss_hal_device_open");
    L(device_close,  "duss_hal_device_close");
    L(mem_alloc,     "duss_hal_mem_alloc");
    L(mem_free,      "duss_hal_mem_free");
    L(mem_map,       "duss_hal_mem_map");
    L(mem_unmap,     "duss_hal_mem_unmap");
    L(display_open,  "duss_hal_display_open");
    L(display_close, "duss_hal_display_close");
    L(aquire_plane,  "duss_hal_display_aquire_plane");
    L(release_plane, "duss_hal_display_release_plane");
    L(register_cb,   "duss_hal_display_register_frame_cycle_callback");
    L(push_frame,    "duss_hal_display_push_frame");
    L(blending_set,  "duss_hal_display_plane_blending_set");
#undef L
    *(void **)&H.initialize = dlsym(h, "duss_hal_initialize");
    *(void **)&H.mem_sync   = dlsym(h, "duss_hal_mem_sync");
    H.loaded = 1;
    return 0;
}

static int wait_arhome(const char *want) {
    char st[PROP_VALUE_MAX] = {0};
    for (int i = 0; i < 40; i++) {
        if (__system_property_get("init.svc.dji_arhome", st) > 0 && !strcmp(st, want))
            return 0;
        usleep(50000);
    }
    return -1;
}

static int stop_arhome(void) {
    char en[PROP_VALUE_MAX] = {0}, st[PROP_VALUE_MAX] = {0};
    if (__system_property_get("dji.arhome_service", en) <= 0 ||
        __system_property_get("init.svc.dji_arhome", st) <= 0)
        return -1;
    if (!strcmp(st, "stopped")) return 0;
    if (strcmp(en, "1") != 0) return -1;
    if (__system_property_set("dji.arhome_service", "0") != 0) return -1;
    g_restore_arhome = 1;
    if (wait_arhome("stopped") < 0) {
        __system_property_set("dji.arhome_service", "1");
        g_restore_arhome = 0;
        return -1;
    }
    return 0;
}

static void restore_arhome(void) {
    if (!g_restore_arhome) return;
    __system_property_set("dji.arhome_service", "1");
    g_restore_arhome = 0;
}

static int on_pop(void *inst, int8_t plane, void *fb, void *user) {
    (void)inst; (void)plane; (void)fb; (void)user;
    return 0;
}

static void close_locked(void) {
    if (g_disp && g_plane >= 0) {
        H.release_plane(g_disp, g_plane);
        g_plane = -1;
    }
    if (g_disp_dev && g_disp) {
        H.display_close(g_disp_dev, &g_disp);
        g_disp = NULL;
    }
    if (g_disp_dev) {
        H.device_close(g_disp_dev);
        g_disp_dev = NULL;
    }
    for (int i = 0; i < HUD_BUFS; i++) {
        if (g_bufs[i].desc) {
            void *m = PTR(g_bufs[i].desc, FRM_MEM);
            if (m) {
                if (g_bufs[i].va) H.mem_unmap(m);
                H.mem_free(m);
            }
            free(g_bufs[i].desc);
            g_bufs[i].desc = NULL;
            g_bufs[i].va = NULL;
        }
    }
    if (g_ion) {
        H.device_close(g_ion);
        g_ion = NULL;
    }
    g_open = 0;
    restore_arhome();
}

static int open_locked(void) {
    if (g_open) return 0;
    if (load_hal() < 0) return -1;
    if (stop_arhome() < 0) return -1;

    uint32_t zero = 0;
    if (H.device_open("/dev/ion0", &zero, &g_ion) != 0 || !g_ion) {
        close_locked();
        return -1;
    }
    if (H.device_open("/dev/dji_display", &zero, &g_disp_dev) != 0 || !g_disp_dev) {
        close_locked();
        return -1;
    }
    if (H.display_open(g_disp_dev, &g_disp, 0) != 0 || !g_disp) {
        close_locked();
        return -1;
    }
    int8_t pl = PLANE_GFX1;
    if (H.aquire_plane(g_disp, ACQUIRE_MODE, &pl) != 0 || pl != PLANE_GFX1) {
        if (pl >= 0) H.release_plane(g_disp, pl);
        close_locked();
        return -1;
    }
    g_plane = pl;

    disp_blend_t b;
    memset(&b, 0, sizeof b);
    b.enable = 1;
    b.glb_alpha_en = 0; /* Per-pixel alpha from BGRA! */
    b.glb_alpha_val = 255;
    b.alg = 0;
    b.order = 1;        /* Over VIDEO0 (0), under DJI GUI GFX0 (2) */
    b.pos = 0;
    b.hoffset = HUD_X;
    b.voffset = HUD_Y;
    if (H.blending_set(g_disp, g_plane, &b) != 0) {
        close_locked();
        return -1;
    }
    (void)H.register_cb(g_disp, g_plane, on_pop, NULL);

    uint32_t bsize = (uint32_t)(HUD_STRIDE * HUD_H);
    for (int i = 0; i < HUD_BUFS; i++) {
        void *f = calloc(1, FRM_DESC_SZ);
        if (!f) { close_locked(); return -1; }
        g_bufs[i].desc = f;
        if (H.mem_alloc(g_ion, (void **)((uint8_t *)f + FRM_MEM), bsize, 0x80, 0, 0) != 0) {
            close_locked();
            return -1;
        }
        void *va = NULL;
        if (H.mem_map(PTR(f, FRM_MEM), &va) != 0 || !va) {
            close_locked();
            return -1;
        }
        g_bufs[i].va = (uint8_t *)va;
        U32(f, FRM_FMT)     = PIXFMT_ARGB8;
        U32(f, FRM_W)       = HUD_W;
        U32(f, FRM_H)       = HUD_H;
        U32(f, FRM_STRIDE)  = HUD_STRIDE;
        U32(f, FRM_LUMA_H)  = HUD_H;
        U32(f, FRM_VALID_A) = bsize;
        U32(f, FRM_PLANES)  = 1;
    }
    g_open = 1;
    return 0;
}

static void fill_rect(uint8_t *va, int x0, int y0, int x1, int y1, uint32_t bgra) {
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > HUD_W) x1 = HUD_W;
    if (y1 > HUD_H) y1 = HUD_H;
    for (int y = y0; y < y1; y++) {
        uint32_t *row = (uint32_t *)(va + (size_t)y * HUD_STRIDE);
        for (int x = x0; x < x1; x++) row[x] = bgra;
    }
}

static void draw_box_outline(uint8_t *va, int x0, int y0, int x1, int y1, int thick, uint32_t bgra) {
    fill_rect(va, x0, y0, x1, y0 + thick, bgra);
    fill_rect(va, x0, y1 - thick, x1, y1, bgra);
    fill_rect(va, x0, y0, x0 + thick, y1, bgra);
    fill_rect(va, x1 - thick, y0, x1, y1, bgra);
}

int stereo_hud_draw(uint16_t gw, uint16_t gh, uint8_t pct, const uint8_t *cells) {
    if (!gw || !gh || !cells) return -1;
    pthread_mutex_lock(&g_hud_mu);
    if (!g_open && open_locked() < 0) {
        pthread_mutex_unlock(&g_hud_mu);
        return -1;
    }

    int idx = g_buf_idx;
    g_buf_idx = (g_buf_idx + 1) % HUD_BUFS;
    uint8_t *va = g_bufs[idx].va;
    void *desc = g_bufs[idx].desc;

    /* 100% transparent background */
    memset(va, 0, (size_t)HUD_STRIDE * HUD_H);

    /* Render red (needs angles) & yellow (partial) wireframe cells; well-scanned stays clear! */
    const uint32_t RED_EDGE   = 0xAA3038F8u; /* BGRA: bright translucent red */
    const uint32_t RED_FILL   = 0x262020E0u; /* subtle red tint inside cell */
    const uint32_t YEL_EDGE   = 0x6620C8F0u; /* subtle yellow outline */

    for (uint16_t r = 0; r < gh; r++) {
        int y0 = (r * HUD_H) / gh;
        int y1 = ((r + 1) * HUD_H) / gh;
        for (uint16_t c = 0; c < gw; c++) {
            uint8_t v = cells[(size_t)r * gw + c];
            if (v == 0) continue;
            int x0 = (c * HUD_W) / gw;
            int x1 = ((c + 1) * HUD_W) / gw;
            if (v == 1) {
                fill_rect(va, x0 + 2, y0 + 2, x1 - 2, y1 - 2, RED_FILL);
                draw_box_outline(va, x0 + 1, y0 + 1, x1 - 1, y1 - 1, 2, RED_EDGE);
            } else if (v == 2) {
                draw_box_outline(va, x0 + 2, y0 + 2, x1 - 2, y1 - 2, 1, YEL_EDGE);
            }
        }
    }

    /* Sleek top coverage progress bar */
    int bx0 = 180, bx1 = HUD_W - 180, by0 = 12, by1 = 22;
    fill_rect(va, bx0, by0, bx1, by1, 0x88181818u);
    int fill_w = ((bx1 - bx0) * (pct > 100 ? 100 : pct)) / 100;
    if (fill_w > 0) fill_rect(va, bx0, by0, bx0 + fill_w, by1, 0xCC40D850u);
    draw_box_outline(va, bx0 - 1, by0 - 1, bx1 + 1, by1 + 1, 1, 0xCCDDDDDDu);

    if (H.mem_sync) H.mem_sync(PTR(desc, FRM_MEM), 0);
    int rc = H.push_frame(g_disp, g_plane, desc);
    pthread_mutex_unlock(&g_hud_mu);
    return rc;
}

void stereo_hud_close(void) {
    pthread_mutex_lock(&g_hud_mu);
    if (g_open || g_restore_arhome) close_locked();
    pthread_mutex_unlock(&g_hud_mu);
}
