"""Clean-room independent simulator & evaluator for DJI Goggles 3 AR SLAM + Mesh.

Replays recorded captures (room_wide_10fps, room_720p_guided, fail_demo), simulates
exact goggles CAM2 stereo reprojection onto BOTH Left and Right raw eyes, evaluates
metric trajectory accuracy vs COLMAP GT, fail_demo vertical return error, and
quantitative mesh cleanliness / connectivity / straightness / churn metrics.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import struct
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pycolmap

from calib import StereoCalib, load_stereo_calib
from engine import (
    CleanRoomEngine,
    MINIMAP_CORNER_MAP,
    render_minimap_2d_overlay,
)


ROOT = Path(__file__).resolve().parent.parent
CALIB_PATH = ROOT / "calib" / "stereo_calib_wide.json"
RENDERS_DIR = Path(__file__).resolve().parent / "renders"


# ---------------------------------------------------------------------------
# Dataset Loader (synced cam0 + cam1 + 100 Hz IMU)
# ---------------------------------------------------------------------------

def load_capture_pairs(capture_dir: Path) -> List[Dict]:
    """Load synced (left, right, imu_quat) frame pairs from frames.csv and imu.csv."""
    imu_t = []
    imu_q = []
    with open(capture_dir / "imu.csv", "r") as f:
        for row in csv.DictReader(f):
            imu_t.append(int(row["t_us"]))
            imu_q.append((
                float(row["qw"]), float(row["qx"]),
                float(row["qy"]), float(row["qz"]),
            ))
    imu_t = np.asarray(imu_t, dtype=np.int64)

    cam0 = []
    cam1 = []
    with open(capture_dir / "frames.csv", "r") as f:
        for row in csv.DictReader(f):
            eye = int(row["eye"])
            entry = (int(row["t_us"]), int(row["w"]), int(row["h"]), row["file"])
            if eye == 0:
                cam0.append(entry)
            else:
                cam1.append(entry)

    # Pair each cam0 frame with closest cam1 frame in timestamp
    t1_arr = np.array([x[0] for x in cam1], dtype=np.int64)
    pairs = []
    for idx, (t0, w0, h0, f0) in enumerate(cam0):
        j = int(np.argmin(np.abs(t1_arr - t0)))
        if abs(int(t1_arr[j]) - t0) > 40_000:  # > 40 ms mismatch
            continue
        # Nearest IMU sample
        k = int(np.searchsorted(imu_t, t0))
        k = min(max(k, 0), len(imu_t) - 1)
        if k > 0 and abs(int(imu_t[k - 1]) - t0) < abs(int(imu_t[k]) - t0):
            k -= 1
        pairs.append({
            "idx": idx,
            "t_us": t0,
            "w": w0,
            "h": h0,
            "left_path": capture_dir / f0,
            "right_path": capture_dir / cam1[j][3],
            "quat": imu_q[k],
        })
    return pairs


def read_color_from_nv12_or_pgm(pgm_path: Path, w: int, h: int, target_w: int = 464, target_h: int = 360) -> np.ndarray:
    """Decode NV12 to BGR for crisp HUD preview rendering, falling back to grayscale."""
    nv12_path = pgm_path.with_suffix(".nv12")
    if nv12_path.exists():
        raw = np.fromfile(nv12_path, dtype=np.uint8)
        expected = w * h * 3 // 2
        if raw.size == expected:
            yuv = raw.reshape((h * 3 // 2, w))
            bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV12)
            if h == target_h * 2:
                bgr = cv2.resize(bgr[:, :target_w * 2], (target_w, target_h), interpolation=cv2.INTER_AREA)
            else:
                bgr = bgr[:target_h, :target_w]
            return bgr
    gray = cv2.imread(str(pgm_path), cv2.IMREAD_GRAYSCALE)
    if gray.shape[0] == target_h * 2:
        gray = cv2.resize(gray[:, :target_w * 2], (target_w, target_h), interpolation=cv2.INTER_AREA)
    else:
        gray = gray[:target_h, :target_w]
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


# ---------------------------------------------------------------------------
# Trajectory Evaluation vs Metric COLMAP GT (Fixed Scale = 1.0)
# ---------------------------------------------------------------------------

def align_se3_fixed_scale(est: np.ndarray, gt: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rigid SE(3) Umeyama alignment (scale = 1.0!) of est (N,3) onto gt (N,3)."""
    mu_e = est.mean(axis=0)
    mu_g = gt.mean(axis=0)
    E = est - mu_e
    G = gt - mu_g
    H = E.T @ G
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = mu_g - R @ mu_e
    aligned = (est @ R.T) + t[None, :]
    return aligned, R, t


def eval_colmap_ate(est_poses: Dict[int, np.ndarray], colmap_dir: Path) -> Dict[str, float]:
    """Evaluate metric ATE against COLMAP sparse reconstruction (kf_XXXX.jpg)."""
    rec = pycolmap.Reconstruction(str(colmap_dir))
    by_name = {im.name: im for im in rec.images.values()}

    est_pts = []
    gt_pts = []
    for idx, t_est in sorted(est_poses.items()):
        name = f"kf_{idx:04d}.jpg"
        if name in by_name:
            est_pts.append(t_est)
            gt_pts.append(np.asarray(by_name[name].projection_center(), dtype=np.float64))

    if len(est_pts) < 10:
        return {"n_matched": len(est_pts)}

    est_arr = np.asarray(est_pts, dtype=np.float64)
    gt_arr = np.asarray(gt_pts, dtype=np.float64)
    aligned, _, _ = align_se3_fixed_scale(est_arr, gt_arr)
    errs = np.linalg.norm(aligned - gt_arr, axis=1)
    path_len = float(np.sum(np.linalg.norm(np.diff(gt_arr, axis=0), axis=1)))
    return {
        "n_matched": int(len(est_pts)),
        "path_len_m": round(path_len, 3),
        "ate_rmse_m": round(float(np.sqrt(np.mean(errs ** 2))), 4),
        "ate_med_m": round(float(np.median(errs)), 4),
        "ate_max_m": round(float(np.max(errs)), 4),
        "drift_pct": round(100.0 * float(np.sqrt(np.mean(errs ** 2))) / max(path_len, 1e-3), 2),
    }


# ---------------------------------------------------------------------------
# Quantitative Mesh Cleanliness, Connectivity, Anti-Zigzag & Churn Metrics
# ---------------------------------------------------------------------------

def evaluate_mesh_quality(
    edges_a: np.ndarray,
    edges_b: np.ndarray,
    prev_edge_set: Optional[set] = None,
) -> Tuple[Dict[str, float], set]:
    """Measure structural visual cleanliness of MSH3 3D edges."""
    E = len(edges_a)
    if E == 0:
        return {
            "n_edges": 0,
            "dangling_ratio": 0.0,
            "mean_degree": 0.0,
            "largest_cc_pct": 0.0,
            "micro_islands": 0,
            "straightness_deg": 180.0,
            "edge_iou": 1.0,
        }, set()

    # Quantize vertices to 1 mm (matching MSH3 int16 mm wire format!)
    qa = np.round(edges_a * 1000.0).astype(np.int32)
    qb = np.round(edges_b * 1000.0).astype(np.int32)

    v_map: Dict[Tuple[int, int, int], int] = {}
    v_pos: List[np.ndarray] = []
    adj: Dict[int, List[int]] = defaultdict(list)
    cur_edge_set = set()

    for i in range(E):
        ka = (int(qa[i, 0]), int(qa[i, 1]), int(qa[i, 2]))
        kb = (int(qb[i, 0]), int(qb[i, 1]), int(qb[i, 2]))
        if ka == kb:
            continue
        if ka not in v_map:
            v_map[ka] = len(v_pos)
            v_pos.append(edges_a[i])
        if kb not in v_map:
            v_map[kb] = len(v_pos)
            v_pos.append(edges_b[i])
        ua, ub = v_map[ka], v_map[kb]
        adj[ua].append(ub)
        adj[ub].append(ua)
        # Coarser 2 cm quantization for temporal stability IoU
        ca = (ka[0] // 20, ka[1] // 20, ka[2] // 20)
        cb = (kb[0] // 20, kb[1] // 20, kb[2] // 20)
        cur_edge_set.add((ca, cb) if ca < cb else (cb, ca))

    V = len(v_pos)
    if V == 0:
        return {"n_edges": E, "dangling_ratio": 0.0, "mean_degree": 0.0, "largest_cc_pct": 0.0,
                "micro_islands": 0, "straightness_deg": 180.0, "edge_iou": 1.0}, cur_edge_set

    degs = np.array([len(adj[u]) for u in range(V)], dtype=np.int32)
    dangling_ratio = float(np.mean(degs == 1))
    mean_deg = float(np.mean(degs))

    # Connected components
    visited = np.zeros(V, dtype=bool)
    comp_sizes = []
    for u in range(V):
        if not visited[u]:
            stack = [u]
            visited[u] = True
            sz = 0
            while stack:
                cur = stack.pop()
                sz += 1
                for nb in adj[cur]:
                    if not visited[nb]:
                        visited[nb] = True
                        stack.append(nb)
            comp_sizes.append(sz)
    largest_cc_pct = 100.0 * max(comp_sizes) / V
    micro_islands = sum(1 for s in comp_sizes if s < 6)

    # Anti-zigzag / straightness: for degree-4 interior quad vertices, find the two
    # most-opposite edge pairs (ideal flat/smooth grid = 180 deg, crooked zigzag ~ 110-140 deg)
    v_arr = np.asarray(v_pos, dtype=np.float64)
    opp_angles = []
    for u in range(V):
        nbs = adj[u]
        if len(nbs) == 4:
            vecs = v_arr[nbs] - v_arr[u]
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            if np.any(norms < 1e-5):
                continue
            vecs /= norms
            # Best opposite pairing among 3 possible pairings of 4 neighbors
            pairings = [((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2))]
            best_min_ang = 0.0
            for (a, b), (c, d) in pairings:
                ang1 = math.degrees(math.acos(np.clip(float(np.dot(vecs[a], vecs[b])), -1.0, 1.0)))
                ang2 = math.degrees(math.acos(np.clip(float(np.dot(vecs[c], vecs[d])), -1.0, 1.0)))
                best_min_ang = max(best_min_ang, min(ang1, ang2))
            opp_angles.append(best_min_ang)
    straightness = float(np.median(opp_angles)) if opp_angles else 180.0

    # Temporal IoU vs previous mesh
    if prev_edge_set is not None and (len(prev_edge_set) + len(cur_edge_set)) > 0:
        inter = len(cur_edge_set & prev_edge_set)
        union = len(cur_edge_set | prev_edge_set)
        edge_iou = float(inter) / max(union, 1)
    else:
        edge_iou = 1.0

    return {
        "n_edges": E,
        "dangling_ratio": dangling_ratio,
        "mean_degree": mean_deg,
        "largest_cc_pct": largest_cc_pct,
        "micro_islands": micro_islands,
        "straightness_deg": straightness,
        "edge_iou": edge_iou,
    }, cur_edge_set


# ---------------------------------------------------------------------------
# Exact Goggles CAM2 Stereo Overlay Renderer (Left + Right Raw Eyes)
# ---------------------------------------------------------------------------

_EDGE_PALETTE_BGR = (
    (255, 215, 50),   # 0: Quest Cyan
    (40, 165, 255),   # 1: Warm Amber
    (255, 50, 255),   # 2: Bright Magenta ("You Are Here" arrow)
    (60, 255, 80),    # 3: Bright Lime Green (locked crosshair)
    (245, 245, 245),  # 4: Crisp White
)


def render_cam2_overlay(
    calib: StereoCalib,
    bgr_eye: np.ndarray,
    edges_a: np.ndarray,
    edges_b: np.ndarray,
    edges_col: np.ndarray,
    R_wc: np.ndarray,
    t_wc: np.ndarray,
    eye: int,
    hud_text: str = "",
    minimap: str = "off",
    mmap_pkt: Optional[bytes] = None,
    mpos_pkt: Optional[bytes] = None,
    elapsed_s: float = 0.0,
) -> np.ndarray:
    """Render 3D world edges onto raw eye (0=L, 1=R) + plain-2D minimap ON TOP."""
    out = bgr_eye.copy()
    H, W = out.shape[:2]

    if len(edges_a) > 0:
        ua, va, za = calib.project_world_to_raw_eye(edges_a, R_wc, t_wc, eye)
        ub, vb, zb = calib.project_world_to_raw_eye(edges_b, R_wc, t_wc, eye)
        n_edges = len(edges_a)
        ch_start = max(0, n_edges - 4)
        for i in range(n_edges):
            if za[i] <= 0.22 or zb[i] <= 0.22:
                continue
            x0, y0 = int(round(ua[i])), int(round(va[i]))
            x1, y1 = int(round(ub[i])), int(round(vb[i]))
            if (x0 < -W and x1 < -W) or (x0 > 2 * W and x1 > 2 * W):
                continue
            if (y0 < -H and y1 < -H) or (y0 > 2 * H and y1 > 2 * H):
                continue
            c_idx = int(edges_col[i])
            color = _EDGE_PALETTE_BGR[c_idx] if 0 <= c_idx < len(_EDGE_PALETTE_BGR) else _EDGE_PALETTE_BGR[0]
            thick = 2 if (c_idx in (2, 3) or i >= ch_start) else 1
            cv2.line(out, (x0, y0), (x1, y1), color, thick, cv2.LINE_AA)

    # Plain-2D shaded 220x190 minimap + rotating room + bright magenta arrow ON TOP of room mesh
    mm_corner = MINIMAP_CORNER_MAP.get(minimap, 0)
    if mm_corner != 0:
        render_minimap_2d_overlay(out, mmap_pkt, mpos_pkt, elapsed_s=elapsed_s, corner_override=mm_corner)

    if hud_text:
        cv2.rectangle(out, (8, 6), (W - 8, 28), (15, 15, 15), -1)
        cv2.rectangle(out, (8, 6), (W - 8, 28), (180, 180, 180), 1)
        cv2.putText(out, hud_text, (14, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# Full Dataset Replay & Benchmark
# ---------------------------------------------------------------------------

def run_dataset(
    name: str,
    capture_dir: Path,
    colmap_dir: Optional[Path],
    render_frames: List[int],
    calib: StereoCalib,
    voxel_size: float = 0.085,
    minimap: str = "br",
) -> Dict:
    pairs = load_capture_pairs(capture_dir)
    engine = CleanRoomEngine(calib, voxel_size=voxel_size, mesh_every=2, device="cuda", minimap=minimap)

    est_poses: Dict[int, np.ndarray] = {}
    traj_list = []
    timings = {"rect": [], "depth": [], "track": [], "tsdf": [], "mesh": [], "total": []}
    mesh_stats = []
    prev_edge_set = None
    status_counts: Dict[str, int] = defaultdict(int)
    max_edges_all = 0
    global_cov_trace: List[Tuple[int, int, int]] = []
    center_trace: List[Tuple[int, Optional[float], Optional[float]]] = []

    mm_corner_idx = MINIMAP_CORNER_MAP.get(minimap, 0)
    t0_us = pairs[0]["t_us"] if pairs else 0
    last_mmap_t_s = -1e9
    mmap_sent_once = False
    last_mmap_pkt: Optional[bytes] = None
    last_mpos_pkt: Optional[bytes] = None
    mmap_edge_counts: List[int] = []
    mmap_progressive: Dict[str, int] = {}
    mpos_bytes_seen: set[int] = set()
    probe_frames = {50, 120, 237, 310} | set(render_frames)

    print(f"\n=== Running CleanRoom v2 on {name} ({len(pairs)} pairs) ===")
    for p in pairs:
        idx = p["idx"]
        raw_l = cv2.imread(str(p["left_path"]), cv2.IMREAD_GRAYSCALE)
        raw_r = cv2.imread(str(p["right_path"]), cv2.IMREAD_GRAYSCALE)
        if raw_l is None or raw_r is None:
            continue

        force_mesh = idx in render_frames
        out = engine.process_frame(raw_l, raw_r, p["quat"], force_mesh=force_mesh)

        elapsed_s = max(0.0, (p["t_us"] - t0_us) * 1e-6)
        if mm_corner_idx != 0:
            need_mmap = (not mmap_sent_once) or ((elapsed_s - last_mmap_t_s) >= 1.0) or (idx in probe_frames)
            if need_mmap:
                pkt = engine.build_mmap_packet(mm_corner_idx)
                if pkt is not None:
                    ne_mm = struct.unpack(">H", pkt[:2])[0]
                    if mmap_sent_once or ne_mm >= 15:
                        last_mmap_pkt = pkt
                        last_mmap_t_s = elapsed_s
                        mmap_sent_once = True
                        mmap_edge_counts.append(int(ne_mm))
                    if idx in probe_frames:
                        mmap_progressive[f"f{idx:04d}"] = int(ne_mm)
            last_mpos_pkt = engine.build_mpos_packet(out.t_wc, out.R_wc)
            mpos_bytes_seen.add(len(last_mpos_pkt))

        est_poses[idx] = out.t_wc.copy()
        traj_list.append((idx, out.t_wc.copy()))
        status_counts[out.status] += 1

        timings["rect"].append(out.ms_rect)
        timings["depth"].append(out.ms_depth)
        timings["track"].append(out.ms_track)
        timings["tsdf"].append(out.ms_tsdf)
        timings["mesh"].append(out.ms_mesh)
        timings["total"].append(out.ms_total)
        if len(out.edges_a) > max_edges_all:
            max_edges_all = len(out.edges_a)
        global_cov_trace.append((idx, out.global_cov_pct, out.global_surface_voxels))
        center_trace.append((idx, out.center_dist_m, out.center_err_m))

        if idx % 10 == 0 or force_mesh:
            mq, prev_edge_set = evaluate_mesh_quality(out.edges_a, out.edges_b, prev_edge_set)
            if mq["n_edges"] > 0:
                mesh_stats.append(mq)

        if idx in render_frames:
            bgr_l = read_color_from_nv12_or_pgm(p["left_path"], p["w"], p["h"])
            bgr_r = read_color_from_nv12_or_pgm(p["right_path"], p["w"], p["h"])
            hud = f"{name} f{idx:04d} | E={len(out.edges_a)} | {out.status} inl={out.n_inliers} | {out.ms_total:.1f}ms"
            ov_l = render_cam2_overlay(
                calib, bgr_l, out.edges_a, out.edges_b, out.edges_col, out.R_wc, out.t_wc, 0,
                hud, minimap=minimap, mmap_pkt=last_mmap_pkt, mpos_pkt=last_mpos_pkt, elapsed_s=elapsed_s,
            )
            ov_r = render_cam2_overlay(
                calib, bgr_r, out.edges_a, out.edges_b, out.edges_col, out.R_wc, out.t_wc, 1,
                "RIGHT EYE (CAM2)", minimap=minimap, mmap_pkt=last_mmap_pkt, mpos_pkt=last_mpos_pkt, elapsed_s=elapsed_s,
            )
            # Save left-eye full-res (upscaled 2x for crisp inspection) + stereo side-by-side
            ov_l_2x = cv2.resize(ov_l, (ov_l.shape[1] * 2, ov_l.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
            cv2.imwrite(str(RENDERS_DIR / f"{name}_f{idx:04d}_left.png"), ov_l_2x)
            stereo_sbs = np.hstack([ov_l, ov_r])
            cv2.imwrite(str(RENDERS_DIR / f"{name}_f{idx:04d}_stereo.png"), stereo_sbs)

    res: Dict = {
        "dataset": name,
        "n_frames": len(traj_list),
        "status_counts": dict(status_counts),
        "max_edges_all_frames": int(max_edges_all),
        "timing_ms": {k: round(float(np.mean(v)), 2) for k, v in timings.items()},
        "timing_p95_total_ms": round(float(np.percentile(timings["total"], 95)), 2),
    }

    if mm_corner_idx != 0:
        res["mmap_mpos"] = {
            "n_mmap_updates": len(mmap_edge_counts),
            "min_mmap_edges_after_ready": int(min(mmap_edge_counts)) if mmap_edge_counts else 0,
            "max_mmap_edges": int(max(mmap_edge_counts)) if mmap_edge_counts else 0,
            "mpos_packet_bytes": sorted(mpos_bytes_seen),
            "progressive_edges": mmap_progressive,
            "final_global_cells": len(engine.global_map._cells),
            "final_cell_m": round(float(engine.global_map.last_cell_m), 3),
            "final_r_room_m": round(float(engine.global_map.r_room), 3),
        }

    if global_cov_trace:
        n_gc = len(global_cov_trace)
        g_start = global_cov_trace[min(5, n_gc - 1)]
        g_mid = global_cov_trace[n_gc // 2]
        g_end = global_cov_trace[-1]
        res["global_tsdf_progress"] = {
            "start": {"frame": g_start[0], "cov_pct": g_start[1], "surface_voxels": g_start[2]},
            "mid": {"frame": g_mid[0], "cov_pct": g_mid[1], "surface_voxels": g_mid[2]},
            "end": {"frame": g_end[0], "cov_pct": g_end[1], "surface_voxels": g_end[2]},
        }

    if center_trace:
        valid_c = [(i, d, e) for (i, d, e) in center_trace if d is not None and e is not None]
        sample_frames = {i: (round(d, 3) if d is not None else None, round(e, 3) if e is not None else None)
                         for (i, d, e) in center_trace if i in (10, 60, 120, 180, 237)}
        res["center_rangefinder"] = {
            "valid_pct": round(100.0 * len(valid_c) / max(1, len(center_trace)), 1),
            "median_dist_m": round(float(np.median([d for _, d, _ in valid_c])), 3) if valid_c else None,
            "median_err_m": round(float(np.median([e for _, _, e in valid_c])), 3) if valid_c else None,
            "samples": sample_frames,
        }

    if mesh_stats:
        res["mesh_quality"] = {
            "mean_edges": round(float(np.mean([m["n_edges"] for m in mesh_stats])), 1),
            "max_edges": int(np.max([m["n_edges"] for m in mesh_stats])),
            "dangling_stick_pct": round(100.0 * float(np.mean([m["dangling_ratio"] for m in mesh_stats])), 2),
            "mean_degree": round(float(np.mean([m["mean_degree"] for m in mesh_stats])), 2),
            "largest_cc_pct": round(float(np.mean([m["largest_cc_pct"] for m in mesh_stats])), 1),
            "mean_micro_islands": round(float(np.mean([m["micro_islands"] for m in mesh_stats])), 2),
            "median_straightness_deg": round(float(np.median([m["straightness_deg"] for m in mesh_stats])), 1),
            "mean_temporal_iou": round(float(np.mean([m["edge_iou"] for m in mesh_stats])), 3),
        }

    if colmap_dir is not None and colmap_dir.exists():
        res["colmap_ate"] = eval_colmap_ate(est_poses, colmap_dir)

    # Special fail_demo return-to-bed & wardrobe vertical stability metrics
    if name == "fail_demo" and len(traj_list) > 250:
        t_arr = np.array([t for _, t in traj_list])
        idx_arr = np.array([i for i, _ in traj_list])
        start_t = t_arr[:15].mean(axis=0)
        end_t = t_arr[-20:].mean(axis=0)
        wardrobe_mask = (idx_arr >= 105) & (idx_arr <= 150)
        wardrobe_y = t_arr[wardrobe_mask, 1]
        res["fail_demo_metrics"] = {
            "return_3d_err_m": round(float(np.linalg.norm(end_t - start_t)), 4),
            "return_vert_dy_m": round(float(abs(end_t[1] - start_t[1])), 4),
            "return_horiz_dxz_m": round(float(np.hypot(end_t[0] - start_t[0], end_t[2] - start_t[2])), 4),
            "max_excursion_m": round(float(np.max(np.linalg.norm(t_arr - start_t[None, :], axis=1))), 3),
            "wardrobe_y_range_m": [round(float(wardrobe_y.min()), 3), round(float(wardrobe_y.max()), 3)],
            "end_t_m": [round(float(x), 3) for x in end_t],
        }

    print(json.dumps(res, indent=2))
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["fail_demo", "room_wide_10fps", "room_720p_guided"])
    parser.add_argument("--voxel-size", type=float, default=0.085)
    parser.add_argument("--minimap", choices=["off", "tl", "tr", "bl", "br"], default="br")
    parser.add_argument("--render-frames", nargs="+", type=int, default=None)
    args = parser.parse_args()

    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    calib = load_stereo_calib(CALIB_PATH, scale=2)

    configs = {
        "fail_demo": (ROOT / "captures/fail_demo", None, [120, 237, 310]),
        "room_wide_10fps": (ROOT / "captures/room_wide_10fps", ROOT / "scans/colmap_room_wide_stereo/sparse/0", [140]),
        "room_720p_guided": (ROOT / "captures/room_720p_guided", ROOT / "scans/colmap_room_720p/sparse/0", [664]),
    }

    summary = {}
    for ds in args.datasets:
        cap_dir, gt_dir, rframes = configs[ds]
        if args.render_frames is not None:
            rframes = args.render_frames
        summary[ds] = run_dataset(
            ds, cap_dir, gt_dir, rframes, calib, voxel_size=args.voxel_size, minimap=args.minimap
        )

    with open(ROOT / "cleanroom_v2" / "benchmark_results.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
