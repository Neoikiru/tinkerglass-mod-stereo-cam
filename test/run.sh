#!/usr/bin/env bash
# stereo_cam host test suite + zero-libm-symbols safety guard.
# Offline only — requires no goggles, adb, or network access.
set -euo pipefail

MOD_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TMPDIR_WORK="$(mktemp -d)"
trap 'rm -rf "$TMPDIR_WORK"' EXIT

echo "=== 1/3: mod.json & source invariants ==="
python3 - "$MOD_DIR" <<'PY'
import json
import os
import re
import sys

mod_dir = sys.argv[1]
manifest_path = os.path.join(mod_dir, "mod.json")
with open(manifest_path, "r", encoding="utf-8") as f:
    m = json.load(f)

assert m.get("schema") == 3, f"expected schema == 3, got {m.get('schema')!r}"
assert m.get("id") == "stereo_cam", f"expected id == 'stereo_cam', got {m.get('id')!r}"
ver = m.get("version", "")
assert re.fullmatch(r"\d+\.\d+\.\d+", ver), f"invalid semver version: {ver!r}"

# If any mod version string macro exists in src/, assert it matches mod.json version
src_dir = os.path.join(mod_dir, "src")
for fname in sorted(os.listdir(src_dir)):
    if not fname.endswith((".c", ".h")):
        continue
    text = open(os.path.join(src_dir, fname), "r", encoding="utf-8").read()
    for macro, val in re.findall(r'#define\s+(?:STEREO_CAM_VERSION|MOD_VERSION)\s+"([^"]+)"', text):
        assert val == ver, f"{fname}: {macro}={val!r} != mod.json version {ver!r}"

# Check STEREO_DEFAULT_PORT matches mod.json config.port.default
wire_h = open(os.path.join(src_dir, "stereo_wire.h"), "r", encoding="utf-8").read()
pm = re.search(r"#define\s+STEREO_DEFAULT_PORT\s+(\d+)u?", wire_h)
assert pm, "STEREO_DEFAULT_PORT not found in src/stereo_wire.h"
cfg = m.get("config", {})
assert str(cfg["port"]["default"]) == pm.group(1), (
    f"mod.json config.port.default={cfg['port']['default']!r} != STEREO_DEFAULT_PORT={pm.group(1)!r}"
)

# All runtime settings (every config key except startup-only 'port') must have live: true
non_runtime = {"port"}
runtime_keys = [k for k in cfg if k not in non_runtime]
assert runtime_keys, "no runtime config keys found"
for k in runtime_keys:
    assert cfg[k].get("live") is True, f"runtime setting config.{k!r} missing 'live': true"

# All build source files exist
build = m.get("build", {})
sources = list(build.get("preload", {}).get("src", []))
for b in build.get("bins", {}).values():
    sources.extend(b.get("src", []))
for rel in sources:
    p = os.path.join(mod_dir, rel)
    assert os.path.isfile(p), f"missing build source file: {rel}"

print(f"  [PASS] mod.json schema=3 id=stereo_cam version={ver} ({len(runtime_keys)} live runtime settings, {len(sources)} sources)")
PY

echo "=== 2/3: Host unit tests (ASan + UBSan) ==="
gcc -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
    -I"$MOD_DIR/src" \
    "$MOD_DIR/test/test_host.c" -lm \
    -o "$TMPDIR_WORK/test_host"
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 "$TMPDIR_WORK/test_host"

echo "=== 3/3: Zero-libm-symbols guard (dji_media_server preload hook) ==="
SDK_DIR="${TG_SDK_DIR:-$MOD_DIR/../../device/sdk}"
if [ ! -f "$SDK_DIR/tg.h" ]; then
    echo "  [SKIP] Tinkerglass SDK header not found at $SDK_DIR/tg.h (set TG_SDK_DIR to enable hook.o check)"
    echo "=== ALL stereo_cam TESTS PASSED ==="
    exit 0
fi

NDK=""
if [ -n "${ANDROID_NDK_HOME:-}" ] && [ -d "$ANDROID_NDK_HOME" ]; then
    NDK="$ANDROID_NDK_HOME"
elif [ -d "$HOME/Android/Sdk/ndk" ]; then
    NDK="$(ls -d "$HOME/Android/Sdk/ndk"/* 2>/dev/null | sort -V | tail -n 1 || true)"
fi

HOOK_OBJ="$TMPDIR_WORK/hook.o"
if [ -n "$NDK" ] && [ -x "$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/clang" ]; then
    NDK_BIN="$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin"
    "$NDK_BIN/clang" --target=aarch64-linux-android28 -O2 -fPIC -U_FORTIFY_SOURCE \
        -I"$SDK_DIR" -c "$MOD_DIR/src/hook.c" -o "$HOOK_OBJ"
    UNDEF_SYMS="$("$NDK_BIN/llvm-nm" -u "$HOOK_OBJ")"
    COMPILER_DESC="NDK clang aarch64-linux-android28 ($(basename "$NDK"))"
else
    gcc -O2 -fPIC -U_FORTIFY_SOURCE \
        -I"$SDK_DIR" -c "$MOD_DIR/src/hook.c" -o "$HOOK_OBJ"
    UNDEF_SYMS="$(nm -u "$HOOK_OBJ")"
    COMPILER_DESC="host gcc (NDK not found)"
fi

FORBIDDEN_RE='^[[:space:]]*U[[:space:]]+(sinf?|cosf?|sincosf?|tanf?|atan2f?|lroundf?|roundf?|floorf?|ceilf?|powf?|expf?|logf?|sqrtf?)(@.*)?$'
BAD_SYMS="$(printf '%s\n' "$UNDEF_SYMS" | grep -E "$FORBIDDEN_RE" || true)"
if [ -n "$BAD_SYMS" ]; then
    echo "FAIL: Forbidden libm undefined symbols in src/hook.c ($COMPILER_DESC):" >&2
    printf '%s\n' "$BAD_SYMS" >&2
    exit 1
fi

N_UNDEF="$(printf '%s\n' "$UNDEF_SYMS" | grep -c '[^[:space:]]' || true)"
echo "  [PASS] zero libm symbols in hook.o via $COMPILER_DESC ($N_UNDEF total undefined libc/dl/pthread symbols)"
echo "=== ALL stereo_cam TESTS PASSED ==="
