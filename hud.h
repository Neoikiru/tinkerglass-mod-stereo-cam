/*
 * hud.h — In-goggles GFX1 (plane 6) transparent BGRA AR coverage overlay.
 *
 * Lazily opens GFX1 only when a HUDS packet arrives, pauses dji_arhome cleanly
 * (identical to pcdisplay), and restores dji_arhome on disconnect / exit.
 *
 * SPDX-License-Identifier: AGPL-3.0-or-later
 */
#ifndef STEREO_HUD_H
#define STEREO_HUD_H

#include <stdint.h>

/* Draw a gw x gh coverage grid (0=clear, 1=red needs-angles, 2=yellow partial)
 * and top progress bar (pct 0..100) onto GFX1. Lazily opens GFX1 on first call. */
int stereo_hud_draw(uint16_t gw, uint16_t gh, uint8_t pct, const uint8_t *cells);

/* Release GFX1 and restore dji_arhome if we paused it. Safe to call when unused. */
void stereo_hud_close(void);

#endif /* STEREO_HUD_H */
