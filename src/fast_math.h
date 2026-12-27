/*
 * fast_math.h — Self-contained, libm-free math helpers for stereo_cam preload .so.
 *
 * dji_media_server does not link libm into the dlopen namespace used by the
 * ptrace-injected hook, so all trig/rounding in hook.c must be pure C with
 * zero libm symbol references.
 *
 * SPDX-License-Identifier: AGPL-3.0-or-later
 */
#ifndef STEREO_FAST_MATH_H
#define STEREO_FAST_MATH_H

static inline float fast_sinf(float x) {
    const float PI = 3.14159265f, TWO_PI = 6.28318531f;
    while (x >  PI) x -= TWO_PI;
    while (x < -PI) x += TWO_PI;
    float y = (1.27323954f * x) - (0.405284735f * x * (x < 0.0f ? -x : x));
    return 0.225f * (y * (y < 0.0f ? -y : y) - y) + y;
}

static inline float fast_cosf(float x) {
    return fast_sinf(x + 1.57079633f);
}

static inline int fast_roundi(float x) {
    return (int)(x + (x >= 0.0f ? 0.5f : -0.5f));
}

#endif /* STEREO_FAST_MATH_H */
