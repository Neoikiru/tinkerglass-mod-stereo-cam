# Stereo Cam — PC Companion Suite (`v1.0.0`)

Real-time GPU stereo-inertial 3D room scanning, wireless in-goggles 3D AR HUD, stereo calibration, and offline metric SfM / 3DGS / TSDF mesh reconstruction for the **DJI Goggles 3** `stereo_cam` Tinkerglass mod.

## Contents

| File | Purpose |
|---|---|
| `stereo_live.py` | Real-time GPU AR scanner + wireless in-goggles 3D wireframe HUD (`CAM2`, `MSH3`, `MMAP`, `MPOS`) + browser MJPEG HUD + optional simultaneous dataset recording. |
| `stereo_recv.py` | Lightweight TCP receiver & dataset recorder (zero external dependencies; records `cam0/`, `cam1/`, `frames.csv`, `imu.csv`). |
| `stereo_calibrate.py` | Fullscreen anti-glare checkerboard generator + OpenCV stereo calibration (`stereo_calib.json` + epipolar verification image). |
| `stereo_sfm.py` | Offline global loop-closure SfM (`pycolmap`), Laplacian sharpness filtering, exposure matching, metric stereo scale lock, IMU gravity leveling, Open3D TSDF mesh (`.ply` + `.html`), Blender Z-up 1:1 metric `.glb`/`.obj` export, and metric COLMAP export for 3D Gaussian Splatting. |
| `colmap_to_blender.py` | Standalone converter that turns an already-exported metric COLMAP folder (`images/` + `sparse/0/`) into a cleaned, decimated, Z-up 1:1 metric Blender `.glb`/`.obj` mesh without re-running COLMAP. |
| `cleanroom_v2/` | Core real-time engine: CUDA-graphed FP16 RAFT-Large stereo depth, Known-Rotation 3-DoF Stereo-Inertial VIO + 4-DoF ORB loop closure, GPU TSDF Constrained Elastic Surface Nets, and progressive global minimap. |

---

## Installation

Python 3.10–3.12 and an NVIDIA CUDA GPU (e.g. RTX 3060 / 4060 or better) are recommended for real-time AR scanning (`stereo_live.py`). `stereo_recv.py` requires only the Python standard library.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** For CUDA acceleration, install the `torch` and `torchvision` wheels matching your CUDA toolkit from [pytorch.org](https://pytorch.org/get-started/locally/) if the default PyPI wheel does not include CUDA support on your platform.

---

## 1. Stereo Calibration (One-Time Setup)

1. Generate an anti-glare checkerboard HTML page and open it fullscreen (`F11`) on a flat monitor (set brightness to ~45% to minimize glare):
   ```bash
   python3 stereo_calibrate.py --board checkerboard.html
   ```
2. Measure the physical width of all 10 squares on your screen in millimeters and divide by 10 to get `--square-mm`.
3. On the goggles, enable **Stereo Cam** and open **3D Real View** (PiP off). Connect over USB (`adb forward tcp:47900 tcp:47900`) or Wi-Fi and record ~20 seconds at native `1280x720` while tilting and moving the goggles across the board (0.3 m – 1.2 m):
   ```bash
   python3 stereo_recv.py 127.0.0.1 --scale 1 --fps 5 --luma-only --duration 20 --out captures/calib
   ```
4. Compute the stereo calibration JSON (pass `--wide` if using `realview_wide` 928x720 active crop):
   ```bash
   python3 stereo_calibrate.py captures/calib --square-mm 22.0 --wide --out calib/stereo_calib_wide.json
   ```
   Inspect `calib/stereo_calib_wide_rectified.png` to verify horizontal epipolar alignment across both eyes.

---

## 2. Live AR Room Scanning (`stereo_live.py`)

With **Stereo Cam** enabled on the goggles and **3D Real View** open:

```bash
# Wireless (replace <goggles-ip> with your goggles Wi-Fi IP)
python3 stereo_live.py <goggles-ip> \
    --calib calib/stereo_calib_wide.json \
    --goggles-hud \
    --save captures/room_ar
```

For USB tethered operation, run `adb forward tcp:47900 tcp:47900` first and use `127.0.0.1` as the host.

- Open the browser HUD at `http://127.0.0.1:8090/`.
- Stream resolution, FPS, JPEG/Y8 mode, 3D minimap corner, and center rangefinder crosshair default to your on-goggles **Stereo Cam** config and can be overridden via CLI:
  - `--minimap {off,tl,tr,bl,br}` — override floating 3D minimap corner
  - `--crosshair` / `--no-crosshair` — force-enable or disable the 3D center rangefinder crosshair (disabling frees all 2,560 MSH3 edges for the live room mesh)
  - `--scale {1,2}`, `--fps <N>`, `--jpeg`, `--luma-only`, `--raw` — override stream parameters
  - `--voxel <meters>` — TSDF Surface Nets voxel size (default `0.085`)
  - `--save <dir>` — simultaneously record raw stereo + 100 Hz IMU data for offline reconstruction

---

## 3. Offline Reconstruction, Blender 1:1 Metric Mesh & 3D Gaussian Splatting (`stereo_sfm.py`)

Reconstruct a high-detail colored TSDF mesh (`.ply` + interactive `.html` Three.js viewer) and an optional **Blender-ready 1:1 metric Z-up `.glb` / `.obj`** (floating clusters `< 0.5%` removed, Taubin-smoothed, decimated to `--blender-tris`, `1 unit = 1.000 m`, floor at `Z ≈ 0`) from any capture recorded by `stereo_recv.py` or `stereo_live.py --save`:

```bash
# Colored TSDF mesh + interactive HTML viewer + Blender-ready 1:1 metric .glb
python3 stereo_sfm.py captures/room_ar \
    --calib calib/stereo_calib_wide.json \
    --neural \
    --sharp-keep 0.75 \
    --match-exposure \
    --export-blender room_blender.glb \
    --blender-tris 200000 \
    --out room_mesh
```

Key quality & export flags:
- `--sharp-keep <0.05..1.0>` (default `0.75`): after IMU angular-velocity filtering, computes Laplacian variance per frame and keeps the sharpest 75% within each 20-frame chunk so blurry frames are dropped without leaving coverage holes.
- `--match-exposure`: gently normalizes global image luminance toward the dataset median (gain clamped to `0.75..1.35`) to reduce auto-exposure haze/floaters in 3DGS without clipping highlights.
- `--export-blender <path.glb|.obj>` & `--blender-tris <N>` (default `200000`): exports a cleaned, Taubin-smoothed, decimated, Z-up metric mesh (`[x, z, -y]`, floor at `Z ≈ 0`).

To export a **metric, gravity-leveled COLMAP dataset** (`images/` + `sparse/0/`) ready for 3D Gaussian Splatting trainers (e.g., Brush, gsplat, Nerfstudio):

```bash
python3 stereo_sfm.py captures/room_ar \
    --calib calib/stereo_calib_wide.json \
    --neural \
    --both-eyes \
    --sharp-keep 0.75 \
    --match-exposure \
    --sequential \
    --skip-tsdf \
    --export-colmap exports/room_colmap
```

When training 3D Gaussian Splatting with **Nerfstudio `splatfacto`**, enable per-image bilateral appearance grids to further suppress remaining auto-exposure variations across viewpoints:

```bash
ns-train splatfacto \
    --data exports/room_colmap \
    --pipeline.model.use-bilateral-grid True
```

To convert an **already-exported** metric COLMAP folder (from `--export-colmap --both-eyes`) straight into a Blender `.glb` / `.obj` without re-running COLMAP:

```bash
python3 colmap_to_blender.py exports/room_colmap \
    --out exports/room_blender.glb \
    --neural \
    --match-exposure \
    --blender-tris 200000
```

---

## 4. Offline Evaluation (`cleanroom_v2/sim_eval.py`)

Replay a recorded capture offline to benchmark end-to-end latency, mesh cleanliness, and trajectory accuracy:

```bash
python3 cleanroom_v2/sim_eval.py --datasets fail_demo --minimap br
```
