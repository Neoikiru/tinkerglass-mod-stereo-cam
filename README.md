# stereo_cam — Stereo 3D Scanner, 100 Hz IMU & 60 Hz Binocular AR HUD for DJI Goggles 3

[![Platform](https://img.shields.io/badge/Platform-DJI%20Goggles%203%20(zv902)-1f6feb?style=flat-square)](https://github.com/tinkerglass-org/tinkerglass)
[![Firmware](https://img.shields.io/badge/Firmware-01.00.1600-blue?style=flat-square)](#)
[![Tinkerglass SDK](https://img.shields.io/badge/Tinkerglass%20SDK-%5E1.1.0-6f42c1?style=flat-square)](#)
[![License](https://img.shields.io/badge/License-AGPL--3.0-green?style=flat-square)](LICENSE)
[![Version](https://img.shields.io/badge/Version-v1.0.0-brightgreen?style=flat-square)](#)

> [!WARNING]
> **Unofficial Community Mod — Use at Your Own Risk.**
> This is an independent community [Tinkerglass](https://github.com/tinkerglass-org/tinkerglass) mod targeting **DJI Goggles 3 (`zv902`) on firmware `01.00.1600` only**. It has been developed and tested **RAM-only** via `tg dev push` (zero persistent flash writes). No DJI proprietary code, libraries, or firmware binaries are included or redistributed. Modifying your headset is solely your responsibility.

`stereo_cam` turns DJI Goggles 3's dual front Real View cameras and onboard IMU into a hardware-shutter-synced stereo-inertial sensor and a `<5 ms` 60 Hz binocular 3D AR headset—streaming synchronized L+R frames (`1280×720` or `640×360`, 2-core ARM NEON JPEG / NV12 / Y8) + 100 Hz `core.hub` IMU over TCP `:47900`, and rendering a calibrated stereoscopic 3D wireframe HUD and rotating room minimap directly onto both eyes' display buffers.

---

## Architecture

```mermaid
flowchart LR
    MS["dji_media_server (hook.c)<br/>GOT hooks + fb_ts shutter sync"]
    IMU["core.hub IMU<br/>100 Hz quaternions"]
    BIN["bin/stereo_cam<br/>2-core NEON JPEG + TCP :47900"]
    PC["PC (stereo_live.py)<br/>RTX FP16 RAFT + GPU Surface Nets"]
    CTRL["ctrl.shm + MSH3 / MMAP / CAM2<br/>100 Hz IMU late-latching"]
    HUD["60 Hz Dual-Eye NV12 HUD<br/>Binocular 3D Wireframe + Minimap"]

    MS -->|"Synced L+R NV12 pairs"| BIN
    IMU -->|"100 Hz IMUS"| BIN
    BIN -->|"TCP FRAM + IMUS"| PC
    PC -->|"TCP CAM2 / MSH3 / MMAP / MPOS"| BIN
    BIN -->|"Lock-free shm"| CTRL
    IMU -->|"Zero-copy quat"| CTRL
    CTRL --> HUD
```

- **`bin/stereo_cam` (`main.c`, `inject.c`, `nv12_jpeg.h`)**: TCP server (default `:47900`), 100 Hz `core.hub` IMU subscriber, dual-eye parallel ARM NEON JPEG encoder workers, and one-shot `ptrace` hook injector into `dji_media_server`. Reloads live settings from `$TG_CONFIG_FILE` on every client session.
- **`stereo_cam.so` (`hook.c`)**:
  - **In `dji_media_server`**: Self-healing GOT hooks on `libOmxLiveDispSink.so` (`duss_hal_display_*`) with symmetric `fb_ts` shutter sync (`0–50 µs` L/R skew), non-blocking `tx_thread` (8-slot drop-oldest pair queue), and lock-free double-buffered 60 Hz binocular NV12 3D AR HUD + rotating minimap renderer driven by 100 Hz IMU via `$TG_RUN_DIR/ctrl.shm`. Zero overhead when idle; zero `libm` dependency; compatible with `realview_wide` in any order.
  - **In `dji_glasses`**: Lightweight `LD_PRELOAD` hook (`tg_mod_init`) that suppresses DJI's O4 `"Connection failed"` toast/capsule according to `hide_o4_popup` without hiding battery or thermal alerts.
- **`pc/` Companion Suite**: Self-contained PC scripts (`stereo_live.py`, `stereo_recv.py`, `stereo_calibrate.py`, `stereo_sfm.py`, `colmap_to_blender.py`, `cleanroom_v2/`) for real-time RTX AR room scanning, stereo calibration, metric COLMAP/Brush 3D Gaussian Splatting, and Blender `.glb` export.

---

## Feature Highlights

- **Hardware-Shutter-Synced Stereo**: Pairs left/right frames via display-sink `fb_ts` timestamps (`0–50 µs` skew) with a lock-free drop-oldest queue—never stalls Real View passthrough.
- **2-Core ARM NEON JPEG Compression**: ~20× Wi-Fi bandwidth reduction over raw NV12, sustaining smooth untethered 5 GHz Wi-Fi streaming at `640×360 @ 20 fps` or USB streaming at `1280×720`.
- **100 Hz `core.hub` IMU Telemetry**: Microsecond-timestamped quaternions streamed in-band (`IMUS`) and shared with the on-device HUD for `<5 ms` rotational late-latching.
- **60 Hz Calibrated Binocular 3D AR HUD**: Renders true stereoscopic world wireframes (`MSH3`), calibrated per-eye projection (`CAM2`), a corner-dockable rotating 3D room minimap (`MMAP`/`MPOS`), and a 3D stereo center rangefinder crosshair directly into both eyes' NV12 buffers.
- **Live On-Goggles Settings**: Adjust resolution, FPS, JPEG/Y8 mode, minimap corner, crosshair, and O4 popup suppression live from the goggles' Tinkerglass menu or `tg web`.
- **End-to-End 3D Reconstruction**: Built-in PC pipeline (`pc/`) for RTX real-time GPU TSDF Surface Nets (`42+ FPS` on RTX 4060), metric `pycolmap` SfM, dual-eye Brush 3D Gaussian Splatting, and metric Blender `.glb` export.

---

## Settings (`mod.json`)

| Key | Type | Default | Live | Description |
| --- | --- | --- | --- | --- |
| `scale` | `enum` | `1280x720` | Yes | `1280x720` (`scale=1`, USB / calibration) or `640x360` (`scale=2`, untethered 5 GHz Wi-Fi). |
| `fps` | `enum` | `20` | Yes | Stereo frame rate cap per eye (`5`, `10`, `15`, `20`, `30`). |
| `jpeg` | `bool` | `true` | Yes | Compress color NV12 frames with fast NEON JPEG (~20× less Wi-Fi bandwidth). |
| `luma_only` | `bool` | `false` | Yes | Send Y-plane only (Y8 grayscale; 33% less raw bandwidth; ideal for SLAM/calibration). |
| `minimap` | `enum` | `br` | Yes | Corner for the floating rotating 3D room minimap (`br`, `bl`, `tr`, `tl`, `off`). |
| `crosshair` | `bool` | `true` | Yes | Show 3D stereo center crosshair and live distance/error readout. |
| `hide_o4_popup` | `enum` | `streaming` | Yes | Hide DJI's O4 `"Connection failed"` banner (`streaming`, `always`, `off`). |
| `port` | `string` | `47900` | Restart | TCP server port (editable via `tg web` or `tg config stereo_cam port=...`). |

---

## Quickstart

### 1. Build & Push RAM-Only (Zero Persistent Flash Writes)

Place this repository under `tinkerglass/mods-external/stereo_cam`, connect your DJI Goggles 3 over USB, and push RAM-only:

```bash
cd tinkerglass
./bin/tg.js adb
./bin/tg.js dev check --dir mods-external/stereo_cam --target g3 --strict
./bin/tg.js dev build
./bin/tg.js dev push network realview_wide stereo_cam --adb --preview
# Re-run with --confirm=<hash> from the preview output
```

On the goggles: open **3D Real View** (with PiP off) and toggle **Stereo Cam** on from the Tinkerglass menu.

### 2. One-Time Stereo Calibration

```bash
cd pc
pip install -r requirements.txt

# 1. Generate a fullscreen anti-glare checkerboard and display it on a flat monitor
python3 stereo_calibrate.py --board calib/checkerboard.html

# 2. Forward TCP over USB and record ~20 s at native 1280x720 Y8
adb forward tcp:47900 tcp:47900
python3 stereo_recv.py 127.0.0.1 --scale 1 --fps 5 --luma-only --duration 20 --out captures/calib

# 3. Solve stereo intrinsics/extrinsics (--wide when using realview_wide)
python3 stereo_calibrate.py captures/calib --square-mm 19.1 --wide --out calib/stereo_calib_wide.json
```

### 3. Live AR Room Scanning + In-Goggles 3D HUD

```bash
# Untethered over 5 GHz Wi-Fi (uses on-goggles Stereo Cam config; CLI flags override)
python3 stereo_live.py <goggles-ip> \
  --calib calib/stereo_calib_wide.json \
  --goggles-hud \
  --save captures/room_ar
# Browser live HUD: http://127.0.0.1:8090/
```

### 4. Dual-Eye COLMAP + Brush 3D Gaussian Splatting

```bash
# Export metric, gravity-leveled dual-eye COLMAP dataset
python3 stereo_sfm.py captures/room_ar \
  --calib calib/stereo_calib_wide.json --neural --both-eyes --skip-tsdf \
  --export-colmap scans/colmap_room_ar

# Train and view with Brush (Vulkan 3DGS)
brush_app scans/colmap_room_ar \
  --total-steps 20000 --export-every 20000 \
  --export-path scans --export-name room_ar_splat.ply
brush_app scans/room_ar_splat.ply
```

### 5. Metric Blender `.glb` Mesh Export

```bash
python3 stereo_sfm.py captures/room_ar \
  --calib calib/stereo_calib_wide.json --neural \
  --export-blender scans/room_ar.glb
```

See [`pc/README.md`](pc/README.md) for full PC dependency installation (PyTorch CUDA, `pycolmap`, `open3d`) and CLI options.

---

<details>
<summary><strong>Wire Protocol Reference (<code>stereo_wire.h</code>, v1)</strong></summary>

All TCP packets use big-endian framing: `[u32be total_len][4-byte ASCII tag][body]` (`total_len = 4 + len(body)`).

### PC → Goggles

| Tag | Payload | Description |
| --- | --- | --- |
| `HELO` | `u32be version(1), scale(0=cfg\|1\|2), fps(0=cfg\|1..30), flags(bit0=luma_only, bit1=jpeg, bit2=cfg_mode)` | Starts a streaming session. When `cfg_mode` is set, on-goggles `mod.json` settings take effect. |
| `CAM2` | `2 × (fx, fy, cx, cy, R[9], t[3])` (`128 B`, little-endian `f32`) | Calibrated per-eye projection matrices for true stereoscopic 3D HUD alignment. |
| `MSH3` | Header (pose ref, edge count, progress %, status text) + 3D world wireframe edges | Updates the live binocular 3D AR wireframe mesh and HUD telemetry overlay. |
| `MMAP` | Corner (`0..4` = `br`/`bl`/`tr`/`tl`/`off`) + normalized 3D room wireframe edges | Updates the floating rotating 3D room minimap geometry. |
| `MPOS` | `ux, uy, uz, uyaw` (`16 B`, `f32`) | Updates the user's live position and heading arrow inside the 3D minimap. |
| `QUIT` | *(empty)* | Cleanly terminates the streaming session. |

### Goggles → PC

| Tag | Payload | Description |
| --- | --- | --- |
| `INFO` | `u32be version(1), scale, fps, flags(bit0=luma_only, bit1=jpeg, bits8..10=minimap, bit11=crosshair)` | Echoes the active session configuration resolved from `HELO` + `mod.json`. |
| `IMUS` | `u64be t_us, mcu_t_us, u32be seq, f32be qw, qx, qy, qz` | 100 Hz `core.hub` IMU orientation sample. |
| `FRAM` | `u64be t_us, fb_ts, u8 eye(0=L\|1=R), u16be w, h, u8 fmt(1=Y8\|2=NV12\|3=JPEG), pixels` | Hardware-shutter-synchronized left or right eye frame. |
| `DONE` | UTF-8 string | Reason for server-initiated disconnect. |

</details>

---

## Tested vs. Not Tested & Known Limitations

### Verified Live on DJI Goggles 3 (`zv902`, fw `01.00.1600`)
- Clean RAM-only install (`tg dev push`) from stock alongside `network` and `realview_wide`.
- Full-res `1280x720` (`scale=1`, `928x720` wide) and `640x360` (`scale=2`) color NEON JPEG streaming up to `20 fps` over 5 GHz Wi-Fi and USB (`adb forward`), plus `100 Hz` IMU (`0–50 us` L/R shutter sync).
- 60 Hz binocular 3D Surface Nets AR HUD, `CAM2` calibrated raw-eye depth, GPU Z-buffer occlusion, live `Hz` + global `% ALL` telemetry.
- 60 Hz on-device rotating progressive minimap across all 4 corners (`tl`, `tr`, `bl`, `br`) with plain-2D dark backdrop & magenta position arrow, plus live `crosshair` on/off toggle and distance/error rangefinder (settings apply on reconnect).
- Live `hide_o4_popup` toggle (`streaming` / `always` / `off`) without UI reload, and clean Real View exit while streaming.
- Full offline pipeline: stereo calibration (`0.271 px` stereo RMS), metric COLMAP export, Brush 3DGS, and 1:1 metric Z-up Blender `.glb` export.

### Not Yet Tested
- Permanent flash install (`tg install`) — all live testing was performed RAM-only (`tg dev push`).
- Other goggles models (e.g., Goggles N3) or firmware versions other than `01.00.1600`.
- Simultaneous coexistence with `analog`, `pcdisplay`, or on-device SD card recording during capture.
- Custom TCP port edited via `tg web` / `tg config` (only default `47900` tested live).

### Known Limitations
- **Passive stereo texture requirement:** Completely featureless blank walls, flat ceilings, or pitch-black interiors lack visual/stereo cues and will not mesh densely (inherent to passive stereo cameras without an IR dot projector).

---

## License

`stereo_cam` is licensed under **AGPL-3.0-or-later** (see `mod.json`).
