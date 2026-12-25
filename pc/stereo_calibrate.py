#!/usr/bin/env python3
"""
stereo_calibrate.py — Checkerboard generator & OpenCV stereo calibration tool
for DJI Goggles 3 stereo_cam captures (stereo_recv.py).

Usage:
  1. Generate a fullscreen anti-glare checkerboard HTML (open in browser, F11):
       ./stereo_calibrate.py --board checkerboard.html

  2. Measure the physical width of 10 squares on your screen in mm (or use a
     printed board) and divide by 10 -> SQUARE_MM.

  3. Record ~15-20s at native 1280x720 while tilting/rotating the goggles at
     different angles and distances (0.3m - 1.2m):
       ./stereo_recv.py 127.0.0.1 --scale 1 --fps 5 --luma-only --duration 20 --out captures/calib

  4. Run stereo calibration:
       ./stereo_calibrate.py captures/calib --square-mm 22.0 --out stereo_calib.json
"""

import argparse
import csv
import json
import math
import os
import sys

# 9x6 inner corners = 10x7 squares (asymmetric so orientation is unambiguous)
DEFAULT_COLS = 9
DEFAULT_ROWS = 6


def generate_board_html(path: str, cols: int, rows: int, sq_px: int) -> None:
    nx, ny = cols + 1, rows + 1
    cells = []
    for r in range(ny):
        for c in range(nx):
            color = "#101010" if (r + c) % 2 == 0 else "#cfcfcf"
            cells.append(f'<div style="background:{color};width:{sq_px}px;height:{sq_px}px;"></div>')

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Goggles 3 Stereo Calibration Board ({cols}x{rows} inner corners)</title>
<style>
  html, body {{
    margin: 0; padding: 0; width: 100%; height: 100%;
    background: #cfcfcf; display: flex; flex-direction: column;
    align-items: center; justify-content: center; overflow: hidden;
    font-family: monospace; color: #222;
  }}
  .board {{
    display: grid;
    grid-template-columns: repeat({nx}, {sq_px}px);
    grid-template-rows: repeat({ny}, {sq_px}px);
    border: {sq_px // 2}px solid #cfcfcf;
  }}
  .info {{
    position: fixed; bottom: 12px; left: 16px; font-size: 13px;
    background: rgba(255,255,255,0.75); padding: 6px 10px; border-radius: 4px;
  }}
</style>
</head>
<body>
  <div class="board">
    {"".join(cells)}
  </div>
  <div class="info">
    {cols}x{rows} inner corners ({nx}x{ny} squares, {sq_px}px/sq, anti-glare #cfcfcf) —
    Press F11 for fullscreen. Measure total width of {nx} squares in mm, divide by {nx} for --square-mm.
    Press H to hide this bar.
  </div>
  <script>
    window.addEventListener('keydown', e => {{
      if (e.key === 'h' || e.key === 'H') {{
        const el = document.querySelector('.info');
        el.style.display = el.style.display === 'none' ? 'block' : 'none';
      }}
    }});
  </script>
</body>
</html>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Wrote {cols}x{rows} inner-corner ({nx}x{ny} squares, {sq_px}px/sq) board -> {path}")
    print("Tip: Open in browser, press F11 (fullscreen), set screen brightness to ~45% to avoid glare,")
    print(f"     measure the total width of all {nx} squares in mm, and pass --square-mm <width/{nx}>.")


def pair_frames(capture_dir: str, max_skew_us: int):
    csv_path = os.path.join(capture_dir, "frames.csv")
    if not os.path.exists(csv_path):
        sys.exit(f"error: {csv_path} not found")

    left, right = [], []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            rec = (int(row["fb_ts"]), int(row["t_us"]), os.path.join(capture_dir, row["file"]))
            if row["eye"] == "0":
                left.append(rec)
            elif row["eye"] == "1":
                right.append(rec)

    left.sort(key=lambda x: x[0])
    right.sort(key=lambda x: x[0])

    pairs = []
    j = 0
    for l_fb, l_t, l_file in left:
        while j + 1 < len(right) and abs(right[j + 1][0] - l_fb) <= abs(right[j][0] - l_fb):
            j += 1
        if j < len(right):
            skew = abs(right[j][0] - l_fb)
            if skew <= max_skew_us:
                pairs.append((l_file, right[j][2], skew))
    return pairs


def run_calibration(args) -> None:
    try:
        import cv2
        import numpy as np
    except ImportError:
        sys.exit(
            "error: OpenCV and NumPy are required for calibration.\n"
            "Install on Arch Linux:  sudo pacman -S python-opencv python-numpy\n"
            "Or in a venv:           python3 -m venv .venv && .venv/bin/pip install opencv-python numpy"
        )

    pairs = pair_frames(args.capture_dir, args.max_skew_us)
    if not pairs:
        sys.exit(f"error: no synced L/R pairs found within {args.max_skew_us} us in {args.capture_dir}")

    print(f"Found {len(pairs)} synced L/R pairs (max skew {max(p[2] for p in pairs)} us). Detecting {args.cols}x{args.rows} corners...")

    pattern = (args.cols, args.rows)
    objp = np.zeros((args.cols * args.rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * float(args.square_mm)

    objpoints = []
    imgpoints_l = []
    imgpoints_r = []
    used_pairs = []
    img_size = None

    sb_flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_NORMALIZE_IMAGE
    for idx, (lf, rf, skew) in enumerate(pairs):
        if args.step > 1 and (idx % args.step) != 0:
            continue
        img_l = cv2.imread(lf, cv2.IMREAD_GRAYSCALE)
        img_r = cv2.imread(rf, cv2.IMREAD_GRAYSCALE)
        if img_l is None or img_r is None:
            continue
        if args.wide:
            cw = (img_l.shape[1] * 928) // 1280
            img_l = img_l[:, :cw]
            img_r = img_r[:, :cw]
        if img_size is None:
            img_size = (img_l.shape[1], img_l.shape[0])

        ok_l, corners_l = cv2.findChessboardCornersSB(img_l, pattern, flags=sb_flags)
        if not ok_l:
            continue
        ok_r, corners_r = cv2.findChessboardCornersSB(img_r, pattern, flags=sb_flags)
        if not ok_r:
            continue

        objpoints.append(objp)
        imgpoints_l.append(corners_l)
        imgpoints_r.append(corners_r)
        used_pairs.append((lf, rf, skew))

    print(f"Detected chessboard in BOTH eyes on {len(objpoints)}/{len(pairs)} pairs (image size {img_size}).")
    if len(objpoints) < 10:
        sys.exit("error: need at least 10 valid stereo pairs with the full board visible in both eyes.")

    # 1. Individual camera calibration
    rms_l, K_l, D_l, _, _ = cv2.calibrateCamera(objpoints, imgpoints_l, img_size, None, None)
    rms_r, K_r, D_r, _, _ = cv2.calibrateCamera(objpoints, imgpoints_r, img_size, None, None)
    print(f"Mono RMS reprojection error:  Left = {rms_l:.3f} px | Right = {rms_r:.3f} px")

    # 2. Stereo calibration
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    rms_s, K_l, D_l, K_r, D_r, R, T, E, F = cv2.stereoCalibrate(
        objpoints, imgpoints_l, imgpoints_r,
        K_l, D_l, K_r, D_r, img_size,
        criteria=criteria,
        flags=cv2.CALIB_FIX_INTRINSIC,
    )
    baseline_mm = float(np.linalg.norm(T))
    hfov_l = 2.0 * math.degrees(math.atan2(img_size[0] / 2.0, float(K_l[0, 0])))
    vfov_l = 2.0 * math.degrees(math.atan2(img_size[1] / 2.0, float(K_l[1, 1])))
    print(f"Stereo RMS reprojection error: {rms_s:.3f} px")
    print(f"Calibrated baseline |T|:       {baseline_mm:.2f} mm  (T = [{T[0,0]:.2f}, {T[1,0]:.2f}, {T[2,0]:.2f}] mm)")
    print(f"Left intrinsics:               fx={K_l[0,0]:.1f} fy={K_l[1,1]:.1f} cx={K_l[0,2]:.1f} cy={K_l[1,2]:.1f} (FOV ~{hfov_l:.1f}x{vfov_l:.1f} deg)")

    # 3. Stereo rectification
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K_l, D_l, K_r, D_r, img_size, R, T, alpha=0.0
    )

    calib = {
        "image_size": list(img_size),
        "square_mm": float(args.square_mm),
        "pattern": [args.cols, args.rows],
        "pairs_used": len(objpoints),
        "rms_left_px": float(rms_l),
        "rms_right_px": float(rms_r),
        "rms_stereo_px": float(rms_s),
        "baseline_mm": baseline_mm,
        "K_left": K_l.tolist(),
        "D_left": D_l.tolist(),
        "K_right": K_r.tolist(),
        "D_right": D_r.tolist(),
        "R": R.tolist(),
        "T_mm": T.tolist(),
        "R1": R1.tolist(),
        "R2": R2.tolist(),
        "P1": P1.tolist(),
        "P2": P2.tolist(),
        "Q": Q.tolist(),
        "roi_left": list(roi1),
        "roi_right": list(roi2),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(calib, f, indent=2)
    print(f"Saved calibration -> {args.out}")

    # 4. Save visual epipolar rectification check image
    map1_l, map2_l = cv2.initUndistortRectifyMap(K_l, D_l, R1, P1, img_size, cv2.CV_32FC1)
    map1_r, map2_r = cv2.initUndistortRectifyMap(K_r, D_r, R2, P2, img_size, cv2.CV_32FC1)
    sample_l = cv2.imread(used_pairs[len(used_pairs) // 2][0], cv2.IMREAD_GRAYSCALE)
    sample_r = cv2.imread(used_pairs[len(used_pairs) // 2][1], cv2.IMREAD_GRAYSCALE)
    if args.wide:
        cw = (sample_l.shape[1] * 928) // 1280
        sample_l = sample_l[:, :cw]
        sample_r = sample_r[:, :cw]
    rect_l = cv2.remap(sample_l, map1_l, map2_l, cv2.INTER_LINEAR)
    rect_r = cv2.remap(sample_r, map1_r, map2_r, cv2.INTER_LINEAR)
    vis = cv2.cvtColor(np.hstack([rect_l, rect_r]), cv2.COLOR_GRAY2BGR)
    for y in range(40, img_size[1], 40):
        cv2.line(vis, (0, y), (vis.shape[1], y), (0, 255, 0), 1)
    check_path = os.path.splitext(args.out)[0] + "_rectified.png"
    cv2.imwrite(check_path, vis)
    print(f"Saved epipolar check image -> {check_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="DJI Goggles 3 stereo checkerboard generator & calibrator")
    ap.add_argument("capture_dir", nargs="?", help="Capture directory from stereo_recv.py")
    ap.add_argument("--board", help="Generate fullscreen anti-glare checkerboard HTML to this path and exit")
    ap.add_argument("--sq-px", type=int, default=90, help="Square size in CSS pixels for --board (default: 90)")
    ap.add_argument("--cols", type=int, default=DEFAULT_COLS, help="Inner corners horizontally (default: 9)")
    ap.add_argument("--rows", type=int, default=DEFAULT_ROWS, help="Inner corners vertically (default: 6)")
    ap.add_argument("--square-mm", type=float, default=20.0, help="Measured physical square size in mm")
    ap.add_argument("--max-skew-us", type=int, default=5000, help="Max L/R fb_ts skew in us (default: 5000)")
    ap.add_argument("--step", type=int, default=1, help="Use every Nth synced pair (default: 1)")
    ap.add_argument("--wide", action="store_true", help="Crop active 928x720 (realview_wide) region, discarding right padding")
    ap.add_argument("--out", default="stereo_calib.json", help="Output JSON calibration path")
    args = ap.parse_args()

    if args.board:
        generate_board_html(args.board, args.cols, args.rows, args.sq_px)
        return
    if not args.capture_dir:
        ap.error("provide either capture_dir or --board <path.html>")
    run_calibration(args)


if __name__ == "__main__":
    main()
