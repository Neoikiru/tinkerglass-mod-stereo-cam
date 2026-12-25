#!/usr/bin/env python3
"""
colmap_to_blender.py — Convert an already-exported metric COLMAP folder into a clean
1:1 metric Blender-ready Z-up mesh (.glb or .obj) without re-running COLMAP.

Works directly on metric, gravity-leveled COLMAP datasets exported by `stereo_sfm.py --export-colmap --both-eyes`
(containing `images/kf_XXXX.jpg`, `images/kf_XXXX_r.jpg`, and `sparse/0/`).

Usage:
  python3 colmap_to_blender.py scans/colmap_room_v1_hq --out scans/room_v1_blender.glb --neural
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np
import open3d as o3d
import pycolmap

from stereo_sfm import NeuralStereoEstimator, export_blender_mesh


def infer_baseline_m(imgs_by_name: dict, calib_path: str = None, baseline_mm: float = None) -> float:
    if baseline_mm is not None and baseline_mm > 0:
        return baseline_mm / 1000.0
    if calib_path and os.path.exists(calib_path):
        with open(calib_path) as f:
            c = json.load(f)
        return float(np.linalg.norm(np.array(c["T_mm"], dtype=np.float64))) / 1000.0
    baselines = []
    for name, img_l in imgs_by_name.items():
        if name.endswith("_r.jpg") or name.endswith("_r.png"):
            continue
        stem, ext = os.path.splitext(name)
        r_name = f"{stem}_r{ext}"
        if r_name in imgs_by_name:
            t_l = np.array(img_l.cam_from_world().translation, dtype=np.float64)
            t_r = np.array(imgs_by_name[r_name].cam_from_world().translation, dtype=np.float64)
            b = float(np.linalg.norm(t_l - t_r))
            if 0.01 < b < 0.5:
                baselines.append(b)
    if baselines:
        return float(np.median(baselines))
    raise RuntimeError(
        "Could not infer stereo baseline from COLMAP L/R poses. Pass --calib <stereo_calib.json> or --baseline-mm <mm>."
    )


def main():
    ap = argparse.ArgumentParser(
        description="Convert a metric gravity-leveled COLMAP dataset into a 1:1 metric Z-up Blender .glb / .obj mesh"
    )
    ap.add_argument("colmap_dir", help="COLMAP dataset directory containing images/ and sparse/0/")
    ap.add_argument("--out", "-o", required=True, help="Output Blender mesh path (.glb or .obj)")
    ap.add_argument("--calib", help="Optional stereo_calib.json (baseline is auto-inferred from L/R poses if omitted)")
    ap.add_argument("--baseline-mm", type=float, help="Optional stereo baseline in mm override")
    ap.add_argument("--neural", action="store_true", help="Use GPU FP16 RAFT-Large neural stereo depth (recommended)")
    ap.add_argument("--epi-max", type=float, default=2.0, help="Max vertical epipolar error in px for --neural (default: 2.0)")
    ap.add_argument("--z-min", type=float, default=0.35, help="Min stereo depth in meters (default: 0.35)")
    ap.add_argument("--z-max", type=float, default=4.5, help="Max stereo depth in meters (default: 4.5)")
    ap.add_argument("--voxel", type=float, default=0.015, help="TSDF voxel size in meters (default: 0.015)")
    ap.add_argument("--stride", type=int, default=1, help="Integrate every Nth stereo pair (default: 1)")
    ap.add_argument("--blender-tris", type=int, default=200000, help="Target triangle count after decimation (default: 200000)")
    ap.add_argument("--match-exposure", action="store_true", help="Normalize image luma toward dataset median (clamped 0.75..1.35)")
    args = ap.parse_args()

    sparse_dir = os.path.join(args.colmap_dir, "sparse", "0")
    img_dir = os.path.join(args.colmap_dir, "images")
    if not os.path.isdir(sparse_dir) or not os.path.isdir(img_dir):
        sys.exit(f"error: expected {sparse_dir} and {img_dir}")

    recon = pycolmap.Reconstruction(sparse_dir)
    if not recon.cameras or not recon.images:
        sys.exit(f"error: empty COLMAP reconstruction in {sparse_dir}")

    cam = next(iter(recon.cameras.values()))
    w, h = int(cam.width), int(cam.height)
    params = np.asarray(cam.params, dtype=np.float64)
    if len(params) >= 4:
        fx, fy, cx, cy = float(params[0]), float(params[1]), float(params[2]), float(params[3])
    elif len(params) == 3:
        fx = fy = float(params[0])
        cx, cy = float(params[1]), float(params[2])
    else:
        sys.exit(f"error: unsupported COLMAP camera model {cam.model} ({params})")

    imgs_by_name = {im.name: im for im in recon.images.values() if im.has_pose}
    baseline_m = infer_baseline_m(imgs_by_name, args.calib, args.baseline_mm)

    # Pair rectified left/right images already stored in images/
    stereo_pairs = []
    for name in sorted(imgs_by_name.keys()):
        if name.endswith("_r.jpg") or name.endswith("_r.png"):
            continue
        stem, ext = os.path.splitext(name)
        r_name = f"{stem}_r{ext}"
        l_path = os.path.join(img_dir, name)
        r_path = os.path.join(img_dir, r_name)
        if os.path.exists(l_path) and os.path.exists(r_path):
            stereo_pairs.append((name, l_path, r_path, imgs_by_name[name]))

    if not stereo_pairs:
        sys.exit(
            f"error: no rectified stereo pairs (*_r.jpg) found in {img_dir}. "
            "Export COLMAP with `stereo_sfm.py --export-colmap ... --both-eyes`."
        )

    if args.stride > 1:
        stereo_pairs = stereo_pairs[:: args.stride]

    print(
        f"[1/3] Loaded COLMAP {args.colmap_dir}: {len(stereo_pairs)} stereo pairs "
        f"({w}x{h}, fx={fx:.1f}, baseline={baseline_m*1000:.2f} mm)"
    )

    # Optional exposure normalization median luma calculation
    target_luma = None
    if args.match_exposure:
        sample_step = max(1, len(stereo_pairs) // 60)
        lumas = []
        for _, lp, _, _ in stereo_pairs[::sample_step]:
            g = cv2.imread(lp, cv2.IMREAD_GRAYSCALE)
            if g is not None:
                lumas.append(float(g.mean()))
        if lumas:
            target_luma = float(np.median(lumas))
            print(f"      Exposure matching enabled: target median luma={target_luma:.1f}")

    # Stereo depth estimator
    neural = None
    sgbm = None
    num_disp = 16 * (12 if w >= 1000 else 8)
    if args.neural:
        neural = NeuralStereoEstimator(iters=10)
        print(f"[2/3] Integrating TSDF using GPU neural stereo (RAFT-Large FP16 on {neural.device}, epi_max={args.epi_max} px)...")
    else:
        block = 7
        sgbm = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=num_disp,
            blockSize=block,
            P1=8 * block * block,
            P2=32 * block * block,
            disp12MaxDiff=1,
            uniquenessRatio=15,
            speckleWindowSize=150,
            speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
        )
        print("[2/3] Integrating TSDF using OpenCV SGBM stereo depth...")

    # Compute TSDF volume bounds from camera centers
    cam_centers = []
    for _, _, _, im in stereo_pairs:
        cfw = im.cam_from_world()
        R_cw = np.array(cfw.rotation.matrix(), dtype=np.float64)
        t_cw = np.array(cfw.translation, dtype=np.float64)
        cam_centers.append(-R_cw.T @ t_cw)
    cam_centers = np.array(cam_centers, dtype=np.float64)
    center = 0.5 * (cam_centers.min(axis=0) + cam_centers.max(axis=0))
    span = float(np.max(cam_centers.max(axis=0) - cam_centers.min(axis=0)))
    vol_len = max(8.0, span + 4.5)
    vol_res = min(512, max(128, int(round(vol_len / args.voxel))))
    origin = center - np.array([vol_len * 0.5] * 3, dtype=np.float64)
    print(f"      TSDF volume: {vol_len:.1f} m cube, {vol_res}^3 ({vol_len/vol_res*1000:.1f} mm voxels)")

    volume = o3d.pipelines.integration.UniformTSDFVolume(
        length=vol_len,
        resolution=vol_res,
        sdf_trunc=max(0.06, args.voxel * 4.0),
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        origin=origin,
    )
    intr = o3d.camera.PinholeCameraIntrinsic(w, h, fx, fy, cx, cy)
    xs = np.arange(w, dtype=np.float32)[None, :]
    fx_b = float(fx * baseline_m)

    for i, (name, l_path, r_path, im) in enumerate(stereo_pairs):
        bgr_l = cv2.imread(l_path, cv2.IMREAD_COLOR)
        bgr_r = cv2.imread(r_path, cv2.IMREAD_COLOR)
        if bgr_l is None or bgr_r is None:
            continue
        rgb_l = cv2.cvtColor(bgr_l, cv2.COLOR_BGR2RGB)
        rgb_r = cv2.cvtColor(bgr_r, cv2.COLOR_BGR2RGB)

        if neural is not None:
            disp, epi_err = neural.compute_disparity(rgb_l, rgb_r)
            valid = (disp > 1.5) & (epi_err <= args.epi_max) & (xs > disp + 4.0)
            z = np.zeros_like(disp, dtype=np.float32)
            z[valid] = fx_b / disp[valid]
            valid &= np.isfinite(z) & (z >= args.z_min) & (z <= args.z_max)
        else:
            gray_l = cv2.cvtColor(bgr_l, cv2.COLOR_BGR2GRAY)
            gray_r = cv2.cvtColor(bgr_r, cv2.COLOR_BGR2GRAY)
            disp_raw = sgbm.compute(gray_l, gray_r).astype(np.float32) / 16.0
            disp = cv2.medianBlur(disp_raw, 5)
            valid = (disp_raw > 2.0) & (disp > 2.0)
            valid[:, :num_disp] = False
            z = np.zeros_like(disp, dtype=np.float32)
            z[valid] = fx_b / disp[valid]
            valid &= np.isfinite(z) & (z >= args.z_min) & (z <= args.z_max)

        depth_m = np.where(valid, z, 0.0).astype(np.float32)

        if target_luma is not None:
            luma = float(cv2.cvtColor(rgb_l, cv2.COLOR_RGB2GRAY).mean())
            gain = float(np.clip(target_luma / max(1.0, luma), 0.75, 1.35))
            rgb_l = np.clip(rgb_l.astype(np.float32) * gain, 0.0, 255.0).astype(np.uint8)

        cfw = im.cam_from_world()
        T_cw = np.eye(4, dtype=np.float64)
        T_cw[:3, :3] = np.array(cfw.rotation.matrix(), dtype=np.float64)
        T_cw[:3, 3] = np.array(cfw.translation, dtype=np.float64)

        o3d_rgb = o3d.geometry.Image(np.ascontiguousarray(rgb_l))
        o3d_dep = o3d.geometry.Image(np.ascontiguousarray((depth_m * 1000.0).clip(0, 65535).astype(np.uint16)))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d_rgb, o3d_dep, depth_scale=1000.0, depth_trunc=args.z_max, convert_rgb_to_intensity=False
        )
        volume.integrate(rgbd, intr, T_cw)

        if (i + 1) % 50 == 0 or (i + 1) == len(stereo_pairs):
            print(f"      Integrated {i + 1}/{len(stereo_pairs)} stereo keyframes...", flush=True)

    print("[3/3] Extracting TSDF mesh & exporting Blender Z-up 1:1 metric mesh...")
    mesh = volume.extract_triangle_mesh()
    export_blender_mesh(mesh, args.out, target_tris=args.blender_tris)


if __name__ == "__main__":
    main()
