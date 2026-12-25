"""Clean-room v2.1 Stereo-Inertial SLAM + GPU TSDF Constrained Elastic Surface Nets engine.

Upgrades over v2.0:
- Vectorized 2-point RANSAC + vectorized depth sampling (~3 ms tracking!)
- Immediate ORB frame-to-keyframe 3-DoF recovery on KLT weakness (eliminates LOST on 4 fps captures!)
- Continuous 4-DoF (t, yaw) Gauss-Newton loop closure refinement
- Front-facing + smooth-crossing quad filtering (eliminates boundary cliff caps & doubles visible coverage)
- Fast frustum-local Union-Find + temporal hysteresis (~2 ms meshing, < 27 ms total/frame!)
"""
from __future__ import annotations

import math
import struct
import time
import types
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models.optical_flow.raft as _raft_mod
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
from torchvision.models.optical_flow._utils import grid_sample as _raft_grid_sample

try:
    from .calib import (
        StereoCalib,
        imu_to_R_wc,
        make_gravity_aligned_ref,
        quat_to_R,
        rot_z_imu,
    )
except ImportError:
    from calib import (
        StereoCalib,
        imu_to_R_wc,
        make_gravity_aligned_ref,
        quat_to_R,
        rot_z_imu,
    )


# ---------------------------------------------------------------------------
# 1. Dense Stereo Depth via FP16 RAFT-Large + Strict Epipolar/Dark/Photo Gate
# ---------------------------------------------------------------------------

class RaftStereoDepth:
    def __init__(
        self,
        calib: StereoCalib,
        device: str = "cuda",
        num_iters: int = 4,
        infer_size: Optional[Tuple[int, int]] = None,
    ):
        self.calib = calib
        self.device = torch.device(device)
        self.num_iters = num_iters
        H, W = calib.height, calib.width
        self.infer_h, self.infer_w = infer_size if infer_size is not None else (H, W)
        self.fB = float(calib.fx * calib.baseline_m)  # ~31.67 m*px at scale=2

        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            # Patch RAFT's make_coords_grid to create directly on GPU (enables CUDAGraph + removes CPU->GPU sync)
            def _gpu_make_coords_grid(batch_size: int, h: int, w: int, device: str = "cpu"):
                yy, xx = torch.meshgrid(
                    torch.arange(h, device=self.device, dtype=torch.float32),
                    torch.arange(w, device=self.device, dtype=torch.float32),
                    indexing="ij",
                )
                return torch.stack([xx, yy], dim=0).unsqueeze(0).expand(batch_size, -1, -1, -1).contiguous()
            _raft_mod.make_coords_grid = _gpu_make_coords_grid

        # Precompute static full-res coordinate grids on GPU
        self._xs = torch.arange(W, device=self.device, dtype=torch.float32).view(1, W).expand(H, W)
        self._ys = torch.arange(H, device=self.device, dtype=torch.float32).view(H, 1).expand(H, W)
        self._inv_w_half = 1.0 / ((W - 1) * 0.5)
        self._inv_h_half = 1.0 / ((H - 1) * 0.5)

        weights = Raft_Large_Weights.DEFAULT
        self.model = raft_large(weights=weights, progress=False).to(self.device).eval()

        if self.device.type == "cuda":
            # Precompute CorrBlock delta directly on GPU (eliminates per-iter CPU->GPU copy + enables CUDAGraph!)
            r = self.model.corr_block.radius
            side = 2 * r + 1
            di = torch.linspace(-r, r, side, device=self.device)
            dj = torch.linspace(-r, r, side, device=self.device)
            delta_gpu = torch.stack(torch.meshgrid(di, dj, indexing="ij"), dim=-1).view(1, side, side, 2).contiguous()

            def _gpu_index_pyramid(cb_self, centroids_coords):
                bs, _, ch, cw = centroids_coords.shape
                cc = centroids_coords.permute(0, 2, 3, 1).reshape(bs * ch * cw, 1, 1, 2)
                indexed_pyramid = []
                for corr_volume in cb_self.corr_pyramid:
                    sampling_coords = cc + delta_gpu
                    indexed_corr_volume = _raft_grid_sample(
                        corr_volume, sampling_coords, align_corners=True, mode="bilinear"
                    ).view(bs, ch, cw, -1)
                    indexed_pyramid.append(indexed_corr_volume)
                    cc = cc * 0.5
                return torch.cat(indexed_pyramid, dim=-1).permute(0, 3, 1, 2).contiguous()

            self.model.corr_block.index_pyramid = types.MethodType(_gpu_index_pyramid, self.model.corr_block)

            # Capture full end-to-end depth + 6-gate pipeline into a single CUDA Graph (~35 ms cold capture!)
            self._static_l = torch.zeros((H, W), device=self.device, dtype=torch.uint8)
            self._static_r = torch.zeros((H, W), device=self.device, dtype=torch.uint8)
            self._pin_l = torch.empty((H, W), dtype=torch.uint8, pin_memory=True)
            self._pin_r = torch.empty((H, W), dtype=torch.uint8, pin_memory=True)
            self._pin_depth = torch.empty((H, W), dtype=torch.float32, pin_memory=True)
            self._default_min_z = 0.35
            self._default_max_z = 4.5

            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(3):
                    self._forward_pipeline(self._static_l, self._static_r, self._default_min_z, self._default_max_z)
            torch.cuda.current_stream().wait_stream(s)

            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph), torch.no_grad():
                self._static_depth, self._static_valid, self._static_epi = self._forward_pipeline(
                    self._static_l, self._static_r, self._default_min_z, self._default_max_z
                )
            torch.cuda.synchronize()
            self.last_epi_gpu: Optional[torch.Tensor] = self._static_epi
        else:
            self._graph = None
            self.last_epi_gpu = None

    @torch.no_grad()
    def _forward_pipeline(
        self,
        u8_l: torch.Tensor,
        u8_r: torch.Tensor,
        min_z: float,
        max_z: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        H, W = u8_l.shape
        t_l = u8_l.float()
        t_r = u8_r.float()
        tl_4d = t_l.unsqueeze(0).unsqueeze(0)
        tr_4d = t_r.unsqueeze(0).unsqueeze(0)

        if (H != self.infer_h) or (W != self.infer_w):
            tl_inf = F.interpolate(tl_4d, size=(self.infer_h, self.infer_w), mode="bilinear", align_corners=False)
            tr_inf = F.interpolate(tr_4d, size=(self.infer_h, self.infer_w), mode="bilinear", align_corners=False)
        else:
            tl_inf = tl_4d
            tr_inf = tr_4d

        in_l = ((tl_inf * (1.0 / 127.5)) - 1.0).expand(1, 3, self.infer_h, self.infer_w).contiguous()
        in_r = ((tr_inf * (1.0 / 127.5)) - 1.0).expand(1, 3, self.infer_h, self.infer_w).contiguous()

        with torch.amp.autocast("cuda", dtype=torch.float16):
            flows = self.model(in_l, in_r, num_flow_updates=self.num_iters)
            flow_inf = flows[-1].float()

        if (H != self.infer_h) or (W != self.infer_w):
            flow = F.interpolate(flow_inf, size=(H, W), mode="bilinear", align_corners=False)[0]
            dx = flow[0] * (float(W) / float(self.infer_w))
            dy = flow[1] * (float(H) / float(self.infer_h))
        else:
            flow = flow_inf[0]
            dx = flow[0]
            dy = flow[1]
        disp = -dx

        # 1. Epipolar vertical consistency
        epi_err = dy.abs()
        valid = epi_err < 1.5

        # 2. Metric depth bounds
        min_disp = self.fB / max_z
        max_disp = self.fB / min_z
        valid = valid & (disp > min_disp) & (disp < max_disp)

        # 3. Right-image bounds check
        xr = self._xs + dx
        yr = self._ys + dy
        valid = valid & (xr >= 2.0) & (xr <= W - 3.0) & (yr >= 2.0) & (yr <= H - 3.0)

        # 4. Photometric consistency (batched 3-channel avg_pool2d for mu_l, mu_l2, mu_r!)
        gx = xr * self._inv_w_half - 1.0
        gy = yr * self._inv_h_half - 1.0
        grid = torch.stack((gx, gy), dim=-1).unsqueeze(0)
        warped_r = F.grid_sample(
            tr_4d,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )[0, 0]

        stack3 = torch.stack((t_l, t_l * t_l, warped_r), dim=0).unsqueeze(0)
        mu3 = F.avg_pool2d(stack3, kernel_size=5, stride=1, padding=2)[0]
        mu_l, mu_l2, mu_r = mu3[0], mu3[1], mu3[2]
        std_l = torch.sqrt(torch.clamp(mu_l2 - mu_l * mu_l, min=0.0))

        photo_err = ((t_l - mu_l) - (warped_r - mu_r)).abs()
        photo_err_5 = F.avg_pool2d(photo_err.unsqueeze(0).unsqueeze(0), 5, 1, 2)[0, 0]
        raw_abs_err = (mu_l - mu_r).abs()
        valid = valid & (photo_err_5 < 14.0) & (raw_abs_err < 26.0)

        # 5. Dark open-wardrobe / pitch-black interior gate
        dark_void = (mu_l < 21.0) | ((mu_l < 30.0) & (std_l < 4.5))
        valid = valid & (~dark_void)

        # 6. Disparity discontinuity / flying-pixel rejection
        d_pad = F.pad(disp.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate")[0, 0]
        gx_d = (d_pad[1:-1, 2:] - d_pad[1:-1, :-2]).abs()
        gy_d = (d_pad[2:, 1:-1] - d_pad[:-2, 1:-1]).abs()
        grad_d = torch.maximum(gx_d, gy_d)
        jump = (grad_d > 2.8).float().unsqueeze(0).unsqueeze(0)
        jump_dil = F.max_pool2d(jump, kernel_size=3, stride=1, padding=1)[0, 0] > 0.5
        valid = valid & (~jump_dil)

        valid[:4, :] = False
        valid[-4:, :] = False
        valid[:, :6] = False
        valid[:, -6:] = False

        depth = torch.where(valid, self.fB / torch.clamp(disp, min=1e-3), torch.zeros_like(disp))
        return depth, valid, epi_err

    @torch.no_grad()
    def compute_depth(
        self,
        rect_l: np.ndarray,
        rect_r: np.ndarray,
        min_z: float = 0.35,
        max_z: float = 4.5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute gated metric depth (H, W) float32 and valid mask (H, W) bool on GPU."""
        if self._graph is not None and min_z == self._default_min_z and max_z == self._default_max_z:
            self._pin_l.copy_(torch.from_numpy(rect_l))
            self._pin_r.copy_(torch.from_numpy(rect_r))
            self._static_l.copy_(self._pin_l, non_blocking=True)
            self._static_r.copy_(self._pin_r, non_blocking=True)
            self._graph.replay()
            self.last_epi_gpu = self._static_epi
            return self._static_depth, self._static_valid

        u8_l = torch.from_numpy(rect_l).to(self.device)
        u8_r = torch.from_numpy(rect_r).to(self.device)
        depth, valid, epi = self._forward_pipeline(u8_l, u8_r, min_z, max_z)
        self.last_epi_gpu = epi
        return depth, valid

    def depth_to_numpy(self, depth_gpu: torch.Tensor) -> np.ndarray:
        """Fast pinned-memory D2H transfer returning a fresh numpy float32 array."""
        if self._graph is not None:
            self._pin_depth.copy_(depth_gpu, non_blocking=False)
            return self._pin_depth.numpy().copy()
        return depth_gpu.cpu().numpy()


# ---------------------------------------------------------------------------
# 2. Known-Rotation 3-DoF Stereo-Inertial VIO + ORB Recovery + 4-DoF Loop Closure
# ---------------------------------------------------------------------------

@dataclass
class Keyframe:
    kf_id: int
    frame_idx: int
    R_wc: np.ndarray        # (3, 3)
    t_wc: np.ndarray        # (3,)
    kp_uv: np.ndarray       # (M, 2)
    desc: np.ndarray        # (M, 32) uint8 ORB
    pts_w: np.ndarray       # (M, 3) 3D world points


class KnownRotationVIO:
    """Fast stereo-inertial tracker exploiting 100 Hz gravity-aligned IMU orientation:
    - Vectorized rotation-compensated FB-KLT + 2-point RANSAC + Huber GN 3-DoF solver
    - Zero-Velocity / Pure-Rotation Gate (ZUPT)
    - Immediate ORB frame-to-recent-keyframes recovery (handles 4 fps large baselines!)
    - Continuous 4-DoF (x, y, z, yaw) keyframe loop closure
    """

    def __init__(self, calib: StereoCalib):
        self.calib = calib
        self.fx = calib.fx
        self.fy = calib.fy
        self.cx = calib.cx
        self.cy = calib.cy
        self.K = calib.K_rect.astype(np.float64)
        self.K_inv = np.linalg.inv(self.K)

        self.R_imu_ref: Optional[np.ndarray] = None
        self.R_wc = np.eye(3, dtype=np.float64)
        self.t_wc = np.zeros(3, dtype=np.float64)
        self.vel = np.zeros(3, dtype=np.float64)

        self.prev_gray: Optional[np.ndarray] = None
        self.prev_depth: Optional[np.ndarray] = None
        self.prev_R_wc: Optional[np.ndarray] = None
        self.prev_t_wc: Optional[np.ndarray] = None

        self.lm_uv = np.zeros((0, 2), dtype=np.float32)
        self.lm_pw = np.zeros((0, 3), dtype=np.float64)
        self.lm_age = np.zeros((0,), dtype=np.int32)

        self.orb = cv2.ORB_create(nfeatures=450, scaleFactor=1.2, nlevels=4, fastThreshold=7)
        # Warm up OpenCV ORB/TBB backend with textured noise once at init to eliminate ~630 ms frame-0 spike
        self.orb.detectAndCompute(np.random.default_rng(0).integers(0, 256, (128, 128), dtype=np.uint8), None)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        self._orb_cache_frame = -1
        self._orb_cache_uv: Optional[np.ndarray] = None
        self._orb_cache_desc: Optional[np.ndarray] = None
        self.keyframes: List[Keyframe] = []
        self.last_kf_t = np.zeros(3, dtype=np.float64)
        self.last_kf_R = np.eye(3, dtype=np.float64)
        self.last_kf_frame = -100
        self.last_lc_frame = -100

        self.frame_idx = 0
        self.last_n_inliers = 0
        self.last_status = "INIT"

    def _sample_depth_valid(
        self,
        uv: np.ndarray,
        depth_np: np.ndarray,
        gray: np.ndarray,
        min_z: float = 0.40,
        max_z: float = 4.0,
        min_cnt: int = 5,
        max_span_ratio: float = 0.08,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized 3x3 median depth sampling at 2D points, rejecting dark/noisy patches."""
        H, W = depth_np.shape
        n = len(uv)
        z_out = np.zeros(n, dtype=np.float64)
        ok = np.zeros(n, dtype=bool)
        if n == 0:
            return z_out, ok

        ui = np.round(uv[:, 0]).astype(np.int32)
        vi = np.round(uv[:, 1]).astype(np.int32)
        inb = (ui >= 2) & (ui < W - 2) & (vi >= 2) & (vi < H - 2)
        if not np.any(inb):
            return z_out, ok

        idxs = np.where(inb)[0]
        u = ui[idxs]
        v = vi[idxs]
        bright = gray[v, u] >= 20
        if not np.any(bright):
            return z_out, ok

        idxs = idxs[bright]
        u = u[bright]
        v = v[bright]

        # Vectorized 3x3 neighborhood gather: (M, 9)
        offs = (-1, 0, 1)
        patches = np.stack(
            [depth_np[v + dv, u + du] for dv in offs for du in offs],
            axis=1,
        )  # (M, 9)
        pos = patches > 0.0
        cnt = np.sum(pos, axis=1)
        has_enough = cnt >= min_cnt
        if not np.any(has_enough):
            return z_out, ok

        idxs = idxs[has_enough]
        patches = patches[has_enough]
        pos = pos[has_enough]
        cnt = cnt[has_enough]

        # Fast sort-based median/min/max (10x faster than np.nanmedian on (M, 9)!)
        p_inf = np.where(pos, patches, np.inf)
        p_sorted = np.sort(p_inf, axis=1)
        rows = np.arange(len(idxs))
        mid = cnt // 2
        # Exact median for both odd and even counts
        med = np.where((cnt & 1) == 1, p_sorted[rows, mid], 0.5 * (p_sorted[rows, mid - 1] + p_sorted[rows, mid]))
        span = p_sorted[rows, cnt - 1] - p_sorted[:, 0]
        good = (med >= min_z) & (med <= max_z) & (span < max_span_ratio * med)

        z_out[idxs[good]] = med[good]
        ok[idxs[good]] = True
        return z_out, ok

    def _get_orb(self, gray: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Per-frame cached ORB extraction so LC / recovery / keyframe never recompute ORB."""
        if self._orb_cache_frame == self.frame_idx:
            return self._orb_cache_uv, self._orb_cache_desc
        kps, desc = self.orb.detectAndCompute(gray, None)
        if desc is None or len(kps) == 0:
            uv = None
            desc = None
        else:
            uv = np.array([kp.pt for kp in kps], dtype=np.float64)
        self._orb_cache_frame = self.frame_idx
        self._orb_cache_uv = uv
        self._orb_cache_desc = desc
        return uv, desc

    def _backproject(self, uv: np.ndarray, z: np.ndarray, R_wc: np.ndarray, t_wc: np.ndarray) -> np.ndarray:
        x = (uv[:, 0] - self.cx) / self.fx
        y = (uv[:, 1] - self.cy) / self.fy
        p_cam = np.stack([x * z, y * z, z], axis=1)
        return p_cam @ R_wc.T + t_wc[None, :]

    def _replenish_landmarks(self, gray: np.ndarray, depth_np: np.ndarray, R_wc: np.ndarray, t_wc: np.ndarray):
        H, W = gray.shape
        target = 190
        if len(self.lm_uv) >= 180:
            return

        mask = np.full((H, W), 255, dtype=np.uint8)
        mask[:10, :] = 0
        mask[-10:, :] = 0
        mask[:, :10] = 0
        mask[:, -10:] = 0
        for pt in self.lm_uv:
            cv2.circle(mask, (int(round(pt[0])), int(round(pt[1]))), 13, 0, -1)

        mask[gray < 20] = 0
        mask[depth_np <= 0.40] = 0

        need = max(45, target - len(self.lm_uv))
        corners = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=need * 2,
            qualityLevel=0.012,
            minDistance=13,
            mask=mask,
            blockSize=3,
        )
        if corners is None or len(corners) == 0:
            return

        uv_new = corners.reshape(-1, 2).astype(np.float32)
        z_new, ok = self._sample_depth_valid(uv_new, depth_np, gray, min_z=0.40, max_z=4.0)
        if not np.any(ok):
            return
        uv_new = uv_new[ok][:need]
        z_new = z_new[ok][:need]
        pw_new = self._backproject(uv_new, z_new, R_wc, t_wc)

        self.lm_uv = np.vstack([self.lm_uv, uv_new]) if len(self.lm_uv) else uv_new
        self.lm_pw = np.vstack([self.lm_pw, pw_new]) if len(self.lm_pw) else pw_new
        self.lm_age = np.concatenate([self.lm_age, np.ones(len(uv_new), dtype=np.int32)])

    def _solve_3dof_ransac_irls(
        self,
        pw: np.ndarray,
        uv: np.ndarray,
        R_wc: np.ndarray,
        t_prior: np.ndarray,
        z_obs: np.ndarray,
        z_ok: np.ndarray,
        reproj_thresh_px: float = 2.8,
        max_step_m: float = 0.70,
        use_prior: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Fully vectorized 2-point RANSAC + Huber Gauss-Newton 3-DoF translation solver."""
        N = len(pw)
        if N < 4:
            return t_prior.copy(), np.zeros(N, dtype=bool)

        Q = pw @ R_wc  # (N, 3)
        rx = (uv[:, 0] - self.cx) / self.fx
        ry = (uv[:, 1] - self.cy) / self.fy
        c_prior = R_wc.T @ t_prior

        # Vectorized 2-point minimal RANSAC: T trials solved in ONE batched np.linalg.solve!
        rng = np.random.default_rng(self.frame_idx + 1337)
        T = min(64, N * (N - 1) // 2)
        i0 = rng.integers(0, N, size=T)
        i1 = (i0 + rng.integers(1, N, size=T)) % N

        # Build (T, 4, 3) A and (T, 4) rhs
        A = np.zeros((T, 4, 3), dtype=np.float64)
        A[:, 0, 0] = 1.0
        A[:, 0, 2] = -rx[i0]
        A[:, 1, 1] = 1.0
        A[:, 1, 2] = -ry[i0]
        A[:, 2, 0] = 1.0
        A[:, 2, 2] = -rx[i1]
        A[:, 3, 1] = 1.0
        A[:, 3, 2] = -ry[i1]

        rhs = np.stack([
            Q[i0, 0] - rx[i0] * Q[i0, 2],
            Q[i0, 1] - ry[i0] * Q[i0, 2],
            Q[i1, 0] - rx[i1] * Q[i1, 2],
            Q[i1, 1] - ry[i1] * Q[i1, 2],
        ], axis=1)  # (T, 4)

        ATA = np.einsum("tji,tjk->tik", A, A) + 1e-8 * np.eye(3)[None, :, :]
        ATb = np.einsum("tji,tj->ti", A, rhs)
        c_cands = np.linalg.solve(ATA, ATb[..., None])[..., 0]  # (T, 3)

        # Keep candidates within max_step_m of prior + include c_prior itself
        step_ok = np.linalg.norm(c_cands - c_prior[None, :], axis=1) <= max_step_m
        c_cands = np.vstack([c_prior[None, :], c_cands[step_ok]])  # (M, 3)

        # Vectorized MSAC scoring across all (M, N) pairs at once!
        pc = Q[None, :, :] - c_cands[:, None, :]  # (M, N, 3)
        z = pc[:, :, 2]
        valid_z = z > 0.15
        inv_z = np.where(valid_z, 1.0 / np.maximum(z, 0.15), 0.0)
        du = self.fx * (pc[:, :, 0] * inv_z - rx[None, :])
        dv = self.fy * (pc[:, :, 1] * inv_z - ry[None, :])
        err2 = du * du + dv * dv
        thresh2 = reproj_thresh_px * reproj_thresh_px
        inl_mat = valid_z & (err2 < thresh2)
        scores = np.sum(np.where(inl_mat, thresh2 - err2, 0.0), axis=1)

        best_k = int(np.argmax(scores))
        best_c = c_cands[best_k].copy()
        best_inl = inl_mat[best_k]

        if int(np.sum(best_inl)) < 6:
            return t_prior.copy(), best_inl

        # Gauss-Newton Huber IRLS refinement
        c = best_c
        Q_i = Q[best_inl]
        rx_i = rx[best_inl]
        ry_i = ry[best_inl]
        zo_i = z_obs[best_inl]
        zok_i = z_ok[best_inl]
        huber_px = 2.0

        if use_prior:
            W_prior_w = np.diag([1.0 / (0.35 ** 2), 1.0 / (0.16 ** 2), 1.0 / (0.35 ** 2)])
            W_prior_c = R_wc.T @ W_prior_w @ R_wc
        else:
            W_prior_c = np.zeros((3, 3), dtype=np.float64)

        for _ in range(5):
            pc_i = Q_i - c[None, :]
            zi = np.maximum(pc_i[:, 2], 0.15)
            inv_zi = 1.0 / zi
            u_hat = pc_i[:, 0] * inv_zi
            v_hat = pc_i[:, 1] * inv_zi
            ru = self.fx * (u_hat - rx_i)
            rv = self.fy * (v_hat - ry_i)
            r_norm = np.sqrt(ru * ru + rv * rv)
            w_px = np.where(r_norm <= huber_px, 1.0, huber_px / np.maximum(r_norm, 1e-6)) / (1.5 * 1.5)

            Ju = np.stack([-self.fx * inv_zi, np.zeros_like(zi), self.fx * u_hat * inv_zi], axis=1)
            Jv = np.stack([np.zeros_like(zi), -self.fy * inv_zi, self.fy * v_hat * inv_zi], axis=1)

            H_mat = (Ju.T * w_px) @ Ju + (Jv.T * w_px) @ Jv
            g_vec = (Ju.T * w_px) @ ru + (Jv.T * w_px) @ rv

            if np.any(zok_i):
                zm = zi[zok_i]
                zom = zo_i[zok_i]
                rz = zm - zom
                sigma_z = 0.035 * (zom * zom) + 0.02
                r_zn = np.abs(rz) / sigma_z
                w_z = np.where(r_zn <= 2.0, 1.0, 2.0 / np.maximum(r_zn, 1e-6)) / (sigma_z * sigma_z)
                H_mat[2, 2] += float(np.sum(w_z))
                g_vec[2] += float(np.sum(-w_z * rz))

            H_mat += W_prior_c
            g_vec += W_prior_c @ (c - c_prior)

            try:
                dc = -np.linalg.solve(H_mat + 1e-6 * np.eye(3), g_vec)
            except np.linalg.LinAlgError:
                break
            c += dc
            if np.linalg.norm(dc) < 1e-5:
                break

        pc_f = Q - c[None, :]
        zf = pc_f[:, 2]
        valid_zf = zf > 0.15
        inv_zf = np.where(valid_zf, 1.0 / np.maximum(zf, 0.15), 0.0)
        du_f = self.fx * (pc_f[:, 0] * inv_zf - rx)
        dv_f = self.fy * (pc_f[:, 1] * inv_zf - ry)
        final_inl = valid_zf & ((du_f * du_f + dv_f * dv_f) < thresh2)
        return R_wc @ c, final_inl

    def _orb_match_keyframes(
        self,
        gray: np.ndarray,
        R_imu: np.ndarray,
        t_prior: np.ndarray,
        R_wc_curr: np.ndarray,
        candidate_kfs: List[Keyframe],
        search_yaw: bool = False,
        max_step_m: float = 0.85,
        min_inliers: int = 16,
    ) -> Tuple[Optional[np.ndarray], float, int]:
        """Match current frame ORB against candidate keyframes for 3-DoF recovery or 4-DoF loop closure."""
        if not candidate_kfs:
            return None, 0.0, 0
        uv_cur, desc = self._get_orb(gray)
        if desc is None or uv_cur is None or len(uv_cur) < 20:
            return None, 0.0, 0

        best_t = None
        best_dyaw = 0.0
        best_ninl = 0

        for kf in candidate_kfs:
            if kf.desc is None or len(kf.desc) < 15:
                continue
            matches = self.bf.knnMatch(desc, kf.desc, k=2)
            good_q = []
            good_t = []
            for mp in matches:
                if len(mp) == 2 and mp[0].distance < 0.78 * mp[1].distance:
                    good_q.append(mp[0].queryIdx)
                    good_t.append(mp[0].trainIdx)
            if len(good_q) < min_inliers:
                continue

            pw = kf.pts_w[good_t]
            uv = uv_cur[good_q]
            dummy_z = np.zeros(len(pw), dtype=np.float64)
            dummy_ok = np.zeros(len(pw), dtype=bool)

            yaw_grid = (-12.0, -8.0, -4.0, 0.0, 4.0, 8.0, 12.0) if search_yaw else (0.0,)
            best_loc_inl = 0
            best_loc_dy = 0.0
            best_loc_t = None
            best_loc_inl_mask = None

            for dy_deg in yaw_grid:
                dy = math.radians(dy_deg)
                R_try = imu_to_R_wc(R_imu, rot_z_imu(dy) @ self.R_imu_ref) if search_yaw else R_wc_curr
                t_try, inl = self._solve_3dof_ransac_irls(
                    pw, uv, R_try, t_prior, dummy_z, dummy_ok,
                    reproj_thresh_px=2.8, max_step_m=max_step_m, use_prior=False,
                )
                ni = int(np.sum(inl))
                if ni > best_loc_inl and np.linalg.norm(t_try - t_prior) < max_step_m:
                    best_loc_inl = ni
                    best_loc_dy = dy
                    best_loc_t = t_try
                    best_loc_inl_mask = inl

            # Fine yaw refinement around best coarse yaw
            if search_yaw and best_loc_inl >= min_inliers:
                base_deg = math.degrees(best_loc_dy)
                for dy_deg in (base_deg - 2.0, base_deg - 1.0, base_deg - 0.5, base_deg + 0.5, base_deg + 1.0, base_deg + 2.0):
                    dy = math.radians(dy_deg)
                    R_try = imu_to_R_wc(R_imu, rot_z_imu(dy) @ self.R_imu_ref)
                    t_try, inl = self._solve_3dof_ransac_irls(
                        pw, uv, R_try, best_loc_t, dummy_z, dummy_ok,
                        reproj_thresh_px=2.5, max_step_m=0.35, use_prior=False,
                    )
                    ni = int(np.sum(inl))
                    if ni > best_loc_inl:
                        best_loc_inl = ni
                        best_loc_dy = dy
                        best_loc_t = t_try
                        best_loc_inl_mask = inl

            # Spatial spread gate for loop closure (reject repeating-pattern patches)
            if search_yaw and best_loc_inl >= min_inliers and best_loc_inl_mask is not None:
                pw_inl = pw[best_loc_inl_mask]
                spread_axes = np.sort(np.std(pw_inl, axis=0))
                if spread_axes[-1] < 0.16 or spread_axes[-2] < 0.07:
                    continue

            if best_loc_inl > best_ninl and best_loc_t is not None:
                best_ninl = best_loc_inl
                best_dyaw = best_loc_dy
                best_t = best_loc_t

        if best_ninl >= min_inliers and best_t is not None:
            return best_t, best_dyaw, best_ninl
        return None, 0.0, best_ninl

    def _try_loop_closure(
        self,
        gray: np.ndarray,
        depth_np: np.ndarray,
        R_imu: np.ndarray,
        t_curr: np.ndarray,
        R_wc_curr: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], Optional[float]]:
        """Continuous 4-DoF (tx, ty, tz, dyaw) 2-point RANSAC + Huber GN + 2D-reprojection loop closure."""
        if len(self.keyframes) < 6 or (self.frame_idx - self.last_lc_frame) < 5:
            return None, None

        cur_fwd = R_wc_curr[:, 2]
        cands = []
        for kf in self.keyframes[:-5]:
            if (self.frame_idx - kf.frame_idx) < 16:
                continue
            dist = float(np.linalg.norm(kf.t_wc - t_curr))
            cos_ang = float(np.dot(kf.R_wc[:, 2], cur_fwd))
            if dist < 3.0 and cos_ang > 0.25:
                # Prefer earlier (lower-drift) keyframes so revisits anchor to the original world frame
                score = dist + 0.50 * (1.0 - cos_ang) + 0.0015 * kf.frame_idx
                cands.append((score, kf))
        if not cands:
            return None, None
        cands.sort(key=lambda x: x[0])

        uv_all, desc = self._get_orb(gray)
        if desc is None or uv_all is None or len(uv_all) < 20:
            return None, None
        z_all, ok_z = self._sample_depth_valid(
            uv_all, depth_np, gray, min_z=0.40, max_z=4.2, min_cnt=3, max_span_ratio=0.18
        )
        if int(np.sum(ok_z)) < 16:
            return None, None

        uv_cur = uv_all[ok_z]
        desc_cur = desc[ok_z]
        z_cur = z_all[ok_z]
        p_cam_cur = np.stack([
            (uv_cur[:, 0] - self.cx) / self.fx * z_cur,
            (uv_cur[:, 1] - self.cy) / self.fy * z_cur,
            z_cur,
        ], axis=1)
        P_rot_cur = p_cam_cur @ R_wc_curr.T

        rng = np.random.default_rng(self.frame_idx + 7919)
        best_res = None
        best_rank = -1e9

        for _, kf in cands[:6]:
            if kf.desc is None or len(kf.desc) < 15:
                continue
            matches = self.bf.knnMatch(desc_cur, kf.desc, k=2)
            qi, ti = [], []
            seen_t = set()
            for mp in matches:
                if len(mp) == 2 and mp[0].distance < 0.76 * mp[1].distance:
                    t_idx = mp[0].trainIdx
                    if t_idx not in seen_t:
                        seen_t.add(t_idx)
                        qi.append(mp[0].queryIdx)
                        ti.append(t_idx)
            if len(qi) < 14:
                continue

            P_r = P_rot_cur[qi]
            P_w = kf.pts_w[ti]
            uv_q = uv_cur[qi]
            M = len(qi)

            # Vectorized 2-point continuous 4-DoF (t, dyaw) RANSAC (handles up to +/- 16 deg)
            n_trials = min(96, M * (M - 1) // 2)
            ia_arr = rng.integers(0, M, size=n_trials)
            ib_arr = (ia_arr + rng.integers(1, M, size=n_trials)) % M

            vr = P_r[ib_arr] - P_r[ia_arr]
            vw = P_w[ib_arr] - P_w[ia_arr]
            nr = np.hypot(vr[:, 0], vr[:, 2])
            nw = np.hypot(vw[:, 0], vw[:, 2])
            pair_ok = (nr >= 0.15) & (nw >= 0.15) & (np.abs(nr - nw) <= 0.11) & (np.abs(vr[:, 1] - vw[:, 1]) <= 0.10)
            if not np.any(pair_ok):
                continue

            ia_v = ia_arr[pair_ok]
            vr_v = vr[pair_ok]
            vw_v = vw[pair_ok]
            dyaw_v = (np.arctan2(vw_v[:, 0], vw_v[:, 2]) - np.arctan2(vr_v[:, 0], vr_v[:, 2]) + math.pi) % (2.0 * math.pi) - math.pi
            yaw_ok = np.abs(dyaw_v) <= math.radians(16.0)
            if not np.any(yaw_ok):
                continue

            ia_v = ia_v[yaw_ok]
            dyaw_v = dyaw_v[yaw_ok]
            cy_v = np.cos(dyaw_v)
            sy_v = np.sin(dyaw_v)
            # Rotate P_r (M, 3) by each candidate Ry (K, 3, 3): Pr_y has shape (K, M, 3)
            pr_x = P_r[None, :, 0]
            pr_y = P_r[None, :, 1]
            pr_z = P_r[None, :, 2]
            rot_x = cy_v[:, None] * pr_x + sy_v[:, None] * pr_z
            rot_z = -sy_v[:, None] * pr_x + cy_v[:, None] * pr_z
            k_idx = np.arange(len(ia_v))
            t_cand = np.stack([
                P_w[ia_v, 0] - rot_x[k_idx, ia_v],
                P_w[ia_v, 1] - P_r[ia_v, 1],
                P_w[ia_v, 2] - rot_z[k_idx, ia_v],
            ], axis=1)  # (K, 3)

            t_ok = np.linalg.norm(t_cand - t_curr[None, :], axis=1) <= 1.15
            if not np.any(t_ok):
                continue

            rot_x = rot_x[t_ok]
            rot_z = rot_z[t_ok]
            t_cand = t_cand[t_ok]
            dyaw_v = dyaw_v[t_ok]

            dx_e = (rot_x + t_cand[:, 0:1]) - P_w[None, :, 0]
            dy_e = (pr_y + t_cand[:, 1:2]) - P_w[None, :, 1]
            dz_e = (rot_z + t_cand[:, 2:3]) - P_w[None, :, 2]
            inl_mat = (dx_e * dx_e + dy_e * dy_e + dz_e * dz_e) < (0.08 * 0.08)
            cnts = np.sum(inl_mat, axis=1)
            bk = int(np.argmax(cnts))
            best_cnt = int(cnts[bk])
            if best_cnt < 11:
                continue
            best_inl = inl_mat[bk]
            best_yaw = float(dyaw_v[bk])
            best_t = t_cand[bk]

            P_ri = P_r[best_inl]
            P_wi = P_w[best_inl]
            uv_i = uv_q[best_inl]
            spread_axes = np.sort(np.std(P_wi, axis=0))
            if spread_axes[-1] < 0.16 or spread_axes[-2] < 0.07:
                continue

            # 4-DoF Huber Gauss-Newton refinement
            t_cur = best_t.copy()
            yaw_cur = best_yaw
            for _ in range(4):
                cy, sy = math.cos(yaw_cur), math.sin(yaw_cur)
                Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
                Pr_y = P_ri @ Ry.T
                res = P_wi - (Pr_y + t_cur[None, :])
                err = np.linalg.norm(res, axis=1)
                w_h = np.where(err < 0.035, 1.0, 0.035 / (err + 1e-9))
                H = np.zeros((4, 4), dtype=np.float64)
                g = np.zeros(4, dtype=np.float64)
                sw = float(np.sum(w_h))
                H[0, 0] = H[1, 1] = H[2, 2] = sw
                g[:3] = np.sum(w_h[:, None] * res, axis=0)
                jx = Pr_y[:, 2]
                jz = -Pr_y[:, 0]
                H[0, 3] = H[3, 0] = float(np.sum(w_h * jx))
                H[2, 3] = H[3, 2] = float(np.sum(w_h * jz))
                H[3, 3] = float(np.sum(w_h * (jx * jx + jz * jz))) + 1e-3
                g[3] = float(np.sum(w_h * (jx * res[:, 0] + jz * res[:, 2])))
                try:
                    dx = np.linalg.solve(H + np.eye(4) * 1e-4, g)
                except np.linalg.LinAlgError:
                    break
                t_cur += dx[:3]
                yaw_cur += float(dx[3])
                if np.linalg.norm(dx[:3]) < 2e-4 and abs(dx[3]) < 1e-4:
                    break

            cy, sy = math.cos(yaw_cur), math.sin(yaw_cur)
            Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
            med_3d = float(np.median(np.linalg.norm((P_ri @ Ry.T + t_cur[None, :]) - P_wi, axis=1)))

            R_lc = Ry @ R_wc_curr
            Pc_proj = (P_wi - t_cur[None, :]) @ R_lc
            good_z = Pc_proj[:, 2] > 0.25
            if int(np.sum(good_z)) < 12:
                continue
            u_pr = self.fx * Pc_proj[good_z, 0] / Pc_proj[good_z, 2] + self.cx
            v_pr = self.fy * Pc_proj[good_z, 1] / Pc_proj[good_z, 2] + self.cy
            reproj_err = np.hypot(u_pr - uv_i[good_z, 0], v_pr - uv_i[good_z, 1])
            n_2d_ok = int(np.sum(reproj_err < 3.0))
            med_2d = float(np.median(reproj_err))

            if (
                med_3d < 0.065
                and n_2d_ok >= 11
                and med_2d < 2.2
                and np.linalg.norm(t_cur - t_curr) < 1.20
                and abs(yaw_cur) < math.radians(16.0)
            ):
                rank = n_2d_ok - 0.015 * kf.frame_idx
                if rank > best_rank:
                    best_rank = rank
                    best_res = (t_cur, yaw_cur)

        if best_res is not None:
            self.last_lc_frame = self.frame_idx
            return best_res
        return None, None

    def _maybe_add_keyframe(self, gray: np.ndarray, depth_np: np.ndarray, R_wc: np.ndarray, t_wc: np.ndarray):
        dist = float(np.linalg.norm(t_wc - self.last_kf_t))
        cos_ang = float(np.clip((np.trace(self.last_kf_R.T @ R_wc) - 1.0) * 0.5, -1.0, 1.0))
        ang_deg = math.degrees(math.acos(cos_ang))
        if len(self.keyframes) > 0 and dist < 0.20 and ang_deg < 16.0 and (self.frame_idx - self.last_kf_frame) < 20:
            return

        uv, desc = self._get_orb(gray)
        if desc is None or uv is None or len(uv) < 20:
            return
        z, ok = self._sample_depth_valid(
            uv, depth_np, gray, min_z=0.42, max_z=4.0, min_cnt=3, max_span_ratio=0.18
        )
        if int(np.sum(ok)) < 18:
            return

        pw = self._backproject(uv[ok], z[ok], R_wc, t_wc)
        self.keyframes.append(Keyframe(
            kf_id=len(self.keyframes),
            frame_idx=self.frame_idx,
            R_wc=R_wc.copy(),
            t_wc=t_wc.copy(),
            kp_uv=uv[ok],
            desc=desc[ok],
            pts_w=pw,
        ))
        self.last_kf_t = t_wc.copy()
        self.last_kf_R = R_wc.copy()
        self.last_kf_frame = self.frame_idx

    def update(
        self,
        rect_l: np.ndarray,
        depth_np: np.ndarray,
        quat_wxyz: Tuple[float, float, float, float],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        R_imu = quat_to_R(*quat_wxyz)

        if self.R_imu_ref is None:
            self.R_imu_ref = make_gravity_aligned_ref(R_imu)
            self.R_wc = imu_to_R_wc(R_imu, self.R_imu_ref)
            self.t_wc = np.zeros(3, dtype=np.float64)
            self._replenish_landmarks(rect_l, depth_np, self.R_wc, self.t_wc)
            self._maybe_add_keyframe(rect_l, depth_np, self.R_wc, self.t_wc)
            self.prev_gray = rect_l
            self.prev_depth = depth_np
            self.prev_R_wc = self.R_wc.copy()
            self.prev_t_wc = self.t_wc.copy()
            self.last_status = "INIT"
            self.frame_idx += 1
            return self.R_wc, self.t_wc, self.R_imu_ref

        R_wc = imu_to_R_wc(R_imu, self.R_imu_ref)
        dR = self.prev_R_wc.T @ R_wc

        t_pred = self.t_wc + 0.50 * self.vel
        t_new = self.t_wc.copy()
        tracked_ok = False

        if len(self.lm_uv) >= 8:
            H_rot = self.K @ dR.T @ self.K_inv
            uv_h = np.hstack([self.lm_uv.astype(np.float64), np.ones((len(self.lm_uv), 1))])
            pred_h = uv_h @ H_rot.T
            uv_rot_all = (pred_h[:, :2] / np.maximum(pred_h[:, 2:3], 1e-4)).astype(np.float32)

            # Predict initial flow using BOTH IMU rotation AND translational velocity (crucial for 4 fps!)
            pc_pred = (self.lm_pw - t_pred[None, :]) @ R_wc
            z_p = pc_pred[:, 2]
            uv_proj = np.stack([
                self.fx * pc_pred[:, 0] / np.maximum(z_p, 0.15) + self.cx,
                self.fy * pc_pred[:, 1] / np.maximum(z_p, 0.15) + self.cy,
            ], axis=1).astype(np.float32)
            uv_pred = np.where((z_p > 0.25)[:, None], uv_proj, uv_rot_all)

            p1, st1, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, rect_l, self.lm_uv, uv_pred.copy(),
                winSize=(19, 19), maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.02),
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            )
            # Backward FB check starts at self.lm_uv (within <1 px for inliers) -> fast small window!
            p0_back, st2, _ = cv2.calcOpticalFlowPyrLK(
                rect_l, self.prev_gray, p1, self.lm_uv.copy(),
                winSize=(13, 13), maxLevel=2,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
                flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            )

            H_img, W_img = rect_l.shape
            fb_err = np.linalg.norm(p0_back - self.lm_uv, axis=1)
            inb = (
                (st1.ravel() == 1) & (st2.ravel() == 1) & (fb_err < 2.0) &
                (p1[:, 0] >= 4) & (p1[:, 0] < W_img - 4) &
                (p1[:, 1] >= 4) & (p1[:, 1] < H_img - 4)
            )

            if int(np.sum(inb)) >= 8:
                uv_trk = p1[inb]
                uv_rot = uv_rot_all[inb]
                pw_trk = self.lm_pw[inb]
                age_trk = self.lm_age[inb] + 1

                rot_res = np.linalg.norm(uv_trk - uv_rot, axis=1)
                med_res = float(np.median(rot_res))
                p75_res = float(np.percentile(rot_res, 75))

                if len(uv_trk) >= 18 and med_res < 0.42 and p75_res < 0.85:
                    t_new = self.t_wc.copy()
                    self.vel *= 0.2
                    self.lm_uv = uv_trk
                    self.lm_pw = pw_trk
                    self.lm_age = age_trk
                    self.last_n_inliers = len(uv_trk)
                    self.last_status = "ZUPT"
                    tracked_ok = True
                else:
                    z_cur, z_ok = self._sample_depth_valid(uv_trk, depth_np, rect_l, min_z=0.40, max_z=3.4)
                    t_est, inl = self._solve_3dof_ransac_irls(
                        pw_trk, uv_trk, R_wc, t_pred, z_cur, z_ok,
                        reproj_thresh_px=2.8, max_step_m=0.65, use_prior=True,
                    )
                    n_inl = int(np.sum(inl))
                    self.last_n_inliers = n_inl

                    if n_inl >= 10:
                        step = t_est - self.t_wc
                        step_norm = float(np.linalg.norm(step))
                        if step_norm > 0.50:
                            step = step * (0.50 / step_norm)
                        if n_inl < 18:
                            step[1] *= 0.45
                        t_new = self.t_wc + step
                        self.vel = 0.6 * step + 0.4 * self.vel
                        self.last_status = "TRACK"
                        tracked_ok = True

                        uv_k = uv_trk[inl]
                        pw_k = pw_trk[inl]
                        age_k = age_trk[inl]
                        z_k = z_cur[inl]
                        zok_k = z_ok[inl]
                        if np.any(zok_k):
                            pw_obs = self._backproject(uv_k[zok_k], z_k[zok_k], R_wc, t_new)
                            pw_k[zok_k] = 0.85 * pw_k[zok_k] + 0.15 * pw_obs

                        self.lm_uv = uv_k
                        self.lm_pw = pw_k
                        self.lm_age = age_k

        # Immediate ORB prev-frame + recent-keyframe recovery if KLT failed (handles 4 fps & fast turns!)
        if not tracked_ok:
            cand_rec: List[Keyframe] = []
            if self.prev_gray is not None and self.prev_depth is not None and self.prev_R_wc is not None and self.prev_t_wc is not None:
                pkps, pdesc = self.orb.detectAndCompute(self.prev_gray, None)
                if pdesc is not None and len(pkps) >= 16:
                    puv = np.array([kp.pt for kp in pkps], dtype=np.float64)
                    pz, pok = self._sample_depth_valid(
                        puv, self.prev_depth, self.prev_gray, min_z=0.40, max_z=4.2, min_cnt=3, max_span_ratio=0.18
                    )
                    if int(np.sum(pok)) >= 12:
                        ppw = self._backproject(puv[pok], pz[pok], self.prev_R_wc, self.prev_t_wc)
                        cand_rec.append(Keyframe(
                            kf_id=-1,
                            frame_idx=self.frame_idx - 1,
                            R_wc=self.prev_R_wc,
                            t_wc=self.prev_t_wc,
                            kp_uv=puv[pok],
                            desc=pdesc[pok],
                            pts_w=ppw,
                        ))
            cand_rec.extend(self.keyframes[-4:][::-1])
            t_rec, _, n_rec = self._orb_match_keyframes(
                rect_l, R_imu, t_pred, R_wc,
                candidate_kfs=cand_rec,
                search_yaw=False,
                max_step_m=0.85,
                min_inliers=8,
            )
            if t_rec is not None:
                step = t_rec - self.t_wc
                sn = float(np.linalg.norm(step))
                if sn > 0.55:
                    step *= 0.55 / sn
                if n_rec < 12:
                    step[1] *= 0.45
                t_new = self.t_wc + step
                self.vel = 0.55 * step + 0.45 * self.vel
                self.last_n_inliers = n_rec
                self.last_status = "RECOV"
                self.lm_uv = np.zeros((0, 2), dtype=np.float32)
                self.lm_pw = np.zeros((0, 3), dtype=np.float64)
                self.lm_age = np.zeros((0,), dtype=np.int32)
            else:
                # Gentle walking inertia across brief dark/low-texture stretches
                coast = 0.55 * self.vel
                cn = float(np.linalg.norm(coast))
                if cn > 0.10:
                    coast *= 0.10 / cn
                t_new = self.t_wc + coast
                self.vel *= 0.65
                self.last_n_inliers = 0
                self.last_status = "HOLD"
                self.lm_uv = np.zeros((0, 2), dtype=np.float32)
                self.lm_pw = np.zeros((0, 3), dtype=np.float64)
                self.lm_age = np.zeros((0,), dtype=np.int32)

        # Periodic 4-DoF Keyframe Loop Closure / Re-localization (also fires immediately after HOLD/RECOV!)
        if (self.frame_idx % 4 == 0 or self.last_status in ("RECOV", "HOLD")) and self.last_status in ("TRACK", "RECOV", "HOLD"):
            t_lc, dyaw_lc = self._try_loop_closure(rect_l, depth_np, R_imu, t_new, R_wc)
            if t_lc is not None and dyaw_lc is not None:
                shift_m = float(np.linalg.norm(t_lc - t_new))
                t_new = 0.65 * t_lc + 0.35 * t_new
                self.R_imu_ref = rot_z_imu(0.55 * dyaw_lc) @ self.R_imu_ref
                R_wc = imu_to_R_wc(R_imu, self.R_imu_ref)
                self.last_status = "LOOP"
                if shift_m > 0.04 or abs(dyaw_lc) > 0.015:
                    self.vel *= 0.35
                    self.lm_uv = np.zeros((0, 2), dtype=np.float32)
                    self.lm_pw = np.zeros((0, 3), dtype=np.float64)
                    self.lm_age = np.zeros((0,), dtype=np.int32)

        self.R_wc = R_wc
        self.t_wc = t_new

        self._replenish_landmarks(rect_l, depth_np, self.R_wc, self.t_wc)
        if self.last_status in ("TRACK", "ZUPT", "RECOV", "LOOP"):
            self._maybe_add_keyframe(rect_l, depth_np, self.R_wc, self.t_wc)

        self.prev_gray = rect_l
        self.prev_depth = depth_np
        self.prev_R_wc = self.R_wc.copy()
        self.prev_t_wc = self.t_wc.copy()
        self.frame_idx += 1
        return self.R_wc, self.t_wc, self.R_imu_ref


# ---------------------------------------------------------------------------
# 3. GPU TSDF + Constrained Elastic Surface Nets (100% All-Quad AR Wireframe)
# ---------------------------------------------------------------------------

_CUBE_EDGES = np.array([
    [0, 1], [2, 3], [4, 5], [6, 7],
    [0, 2], [1, 3], [4, 6], [5, 7],
    [0, 4], [1, 5], [2, 6], [3, 7],
], dtype=np.int64)

_CORNER_OFFSETS = np.array([
    [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
    [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
], dtype=np.float32)


class SurfaceNetsTSDF:
    """GPU-accelerated gravity-aligned TSDF + Constrained Elastic Surface Nets.
    Extracts a single unified, front-facing, 100% all-quad wireframe mesh."""

    def __init__(
        self,
        calib: StereoCalib,
        voxel_size: float = 0.092,
        grid_shape: Tuple[int, int, int] = (128, 64, 128),
        trunc_m: float = 0.24,
        device: str = "cuda",
    ):
        self.calib = calib
        self.vs = float(voxel_size)
        self.nx, self.ny, self.nz = grid_shape
        self.trunc = float(trunc_m)
        self.device = torch.device(device)

        self.origin = torch.tensor(
            [-0.5 * self.nx * self.vs, -0.5 * self.ny * self.vs, -0.5 * self.nz * self.vs],
            device=self.device,
            dtype=torch.float32,
        )
        self._origin_xyz = (
            -0.5 * self.nx * self.vs,
            -0.5 * self.ny * self.vs,
            -0.5 * self.nz * self.vs,
        )

        self.tsdf = torch.ones((self.nx, self.ny, self.nz), device=self.device, dtype=torch.float32)
        self.weight = torch.zeros((self.nx, self.ny, self.nz), device=self.device, dtype=torch.float32)
        self.view_mask = torch.zeros((self.nx, self.ny, self.nz), device=self.device, dtype=torch.int32)

        # Upgrade A: GPU mature-vertex EMA + deadband lock & O(1) quad temporal hysteresis
        self.vert_ema = torch.zeros((self.nx - 1, self.ny - 1, self.nz - 1, 3), device=self.device, dtype=torch.float32)
        self.vert_hits = torch.zeros((self.nx - 1, self.ny - 1, self.nz - 1), device=self.device, dtype=torch.int16)
        self.prev_quad_ttl = torch.zeros((3, self.nx, self.ny, self.nz), device=self.device, dtype=torch.uint8)

        self._corner_off_t = torch.from_numpy(_CORNER_OFFSETS).to(self.device)
        self._edges_a = torch.from_numpy(_CUBE_EDGES[:, 0]).to(self.device)
        self._edges_b = torch.from_numpy(_CUBE_EDGES[:, 1]).to(self.device)

        # Observed voxel bounding box for fast ROI-cropped mesh extraction
        self._obs_min = [self.nx, self.ny, self.nz]
        self._obs_max = [0, 0, 0]

    @torch.no_grad()
    def integrate(
        self,
        depth_gpu: torch.Tensor,
        R_wc: np.ndarray,
        t_wc: np.ndarray,
        max_depth: float = 4.2,
    ):
        H, W = depth_gpu.shape
        R_wc_t = torch.from_numpy(R_wc.astype(np.float32)).to(self.device)
        t_wc_t = torch.from_numpy(t_wc.astype(np.float32)).to(self.device)

        corners_cam = torch.tensor([
            [0.0, 0.0, 0.0],
            [(-self.calib.cx) / self.calib.fx * max_depth, (-self.calib.cy) / self.calib.fy * max_depth, max_depth],
            [(W - self.calib.cx) / self.calib.fx * max_depth, (-self.calib.cy) / self.calib.fy * max_depth, max_depth],
            [(-self.calib.cx) / self.calib.fx * max_depth, (H - self.calib.cy) / self.calib.fy * max_depth, max_depth],
            [(W - self.calib.cx) / self.calib.fx * max_depth, (H - self.calib.cy) / self.calib.fy * max_depth, max_depth],
        ], device=self.device, dtype=torch.float32)
        corners_w = corners_cam @ R_wc_t.T + t_wc_t.unsqueeze(0)
        lo = torch.floor((corners_w.min(dim=0).values - self.origin) / self.vs).to(torch.int64) - 1
        hi = torch.ceil((corners_w.max(dim=0).values - self.origin) / self.vs).to(torch.int64) + 2

        ix0 = int(max(0, min(self.nx - 1, lo[0].item())))
        iy0 = int(max(0, min(self.ny - 1, lo[1].item())))
        iz0 = int(max(0, min(self.nz - 1, lo[2].item())))
        ix1 = int(max(ix0 + 1, min(self.nx, hi[0].item())))
        iy1 = int(max(iy0 + 1, min(self.ny, hi[1].item())))
        iz1 = int(max(iz0 + 1, min(self.nz, hi[2].item())))

        xs = torch.arange(ix0, ix1, device=self.device, dtype=torch.float32) * self.vs + self.origin[0]
        ys = torch.arange(iy0, iy1, device=self.device, dtype=torch.float32) * self.vs + self.origin[1]
        zs = torch.arange(iz0, iz1, device=self.device, dtype=torch.float32) * self.vs + self.origin[2]

        gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
        dx = gx - t_wc_t[0]
        dy = gy - t_wc_t[1]
        dz = gz - t_wc_t[2]

        cx = dx * R_wc_t[0, 0] + dy * R_wc_t[1, 0] + dz * R_wc_t[2, 0]
        cy = dx * R_wc_t[0, 1] + dy * R_wc_t[1, 1] + dz * R_wc_t[2, 1]
        cz = dx * R_wc_t[0, 2] + dy * R_wc_t[1, 2] + dz * R_wc_t[2, 2]

        in_z = (cz > 0.32) & (cz < max_depth)
        inv_z = 1.0 / torch.clamp(cz, min=1e-3)
        u = torch.round(self.calib.fx * cx * inv_z + self.calib.cx).to(torch.int64)
        v = torch.round(self.calib.fy * cy * inv_z + self.calib.cy).to(torch.int64)

        in_img = in_z & (u >= 2) & (u < W - 2) & (v >= 2) & (v < H - 2)
        if not torch.any(in_img):
            return

        u_c = torch.clamp(u, 0, W - 1)
        v_c = torch.clamp(v, 0, H - 1)
        d_obs = depth_gpu[v_c, u_c]

        valid_d = in_img & (d_obs > 0.32)
        sdf = d_obs - cz

        in_band = valid_d & (sdf >= -self.trunc) & (sdf <= self.trunc)
        in_free = valid_d & (sdf > self.trunc)

        tsdf_sub = self.tsdf[ix0:ix1, iy0:iy1, iz0:iz1]
        w_sub = self.weight[ix0:ix1, iy0:iy1, iz0:iz1]
        vm_sub = self.view_mask[ix0:ix1, iy0:iy1, iz0:iz1]

        w_obs = torch.clamp(1.6 / (cz * cz), min=0.22, max=2.2)
        carve = in_free & (w_sub > 0.0)
        upd = in_band | carve
        if not torch.any(upd):
            return

        tsdf_obs = torch.clamp(sdf / self.trunc, min=-1.0, max=1.0)
        w_eff = torch.where(in_band, w_obs, torch.where(carve, 0.50 * torch.ones_like(w_obs), torch.zeros_like(w_obs)))

        w_new = w_sub + w_eff
        tsdf_new = (tsdf_sub * w_sub + tsdf_obs * w_eff) / torch.clamp(w_new, min=1e-6)
        w_new = torch.clamp(w_new, max=16.0)

        self.tsdf[ix0:ix1, iy0:iy1, iz0:iz1] = torch.where(upd, tsdf_new, tsdf_sub)
        self.weight[ix0:ix1, iy0:iy1, iz0:iz1] = torch.where(upd, w_new, w_sub)

        if ix0 < self._obs_min[0]:
            self._obs_min[0] = ix0
        if iy0 < self._obs_min[1]:
            self._obs_min[1] = iy0
        if iz0 < self._obs_min[2]:
            self._obs_min[2] = iz0
        if ix1 > self._obs_max[0]:
            self._obs_max[0] = ix1
        if iy1 > self._obs_max[1]:
            self._obs_max[1] = iy1
        if iz1 > self._obs_max[2]:
            self._obs_max[2] = iz1

        if torch.any(in_band):
            az = torch.atan2(-dz, -dx)
            az_bin = torch.clamp(((az + math.pi) * (12.0 / (2.0 * math.pi))).to(torch.int32), 0, 11)
            el_bin = (-dy > 0.35 * torch.sqrt(dx * dx + dz * dz)).to(torch.int32)
            bit = torch.bitwise_left_shift(torch.ones_like(az_bin), az_bin + 12 * el_bin)
            self.view_mask[ix0:ix1, iy0:iy1, iz0:iz1] = torch.where(in_band, torch.bitwise_or(vm_sub, bit), vm_sub)

    @torch.no_grad()
    def compute_global_coverage(self) -> Tuple[int, int]:
        """Compute global TSDF progression rate across the entire observed surface band on GPU (<0.2 ms)."""
        if self._obs_min[0] >= self._obs_max[0]:
            return 0, 0
        x0, y0, z0 = self._obs_min
        x1, y1, z1 = self._obs_max
        w_roi = self.weight[x0:x1, y0:y1, z0:z1]
        t_roi = self.tsdf[x0:x1, y0:y1, z0:z1]
        vm_roi = self.view_mask[x0:x1, y0:y1, z0:z1]

        surf = (w_roi >= 1.5) & (t_roi.abs() < 0.75)
        # Non-negative int32 bitmask has popcount >= 2 iff (vm & (vm - 1)) != 0
        well = surf & ((vm_roi & (vm_roi - 1)) != 0)
        counts = torch.stack((surf.sum(), well.sum())).cpu().tolist()
        total_surface = int(counts[0])
        well_obs = int(counts[1])
        if total_surface == 0:
            return 0, 0
        global_cov_pct = int(round(100.0 * well_obs / max(1, total_surface)))
        return global_cov_pct, total_surface

    @torch.no_grad()
    def extract_msh3_edges(
        self,
        R_wc: np.ndarray,
        t_wc: np.ndarray,
        max_edges: int = 2560,
        min_weight: float = 2.2,
        relax_iters: int = 3,
        min_component_verts: int = 14,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract front-facing, unified 100% all-quad mesh via Constrained Elastic Surface Nets."""
        if self._obs_min[0] >= self._obs_max[0]:
            empty3 = np.zeros((0, 3), dtype=np.float32)
            return empty3, empty3, np.zeros((0,), dtype=np.uint8)

        # Intersect observed TSDF bounds with camera-local 5.6 m ROI (avoids scanning empty 128x64x128 volume!)
        r_vox = int(math.ceil(5.6 / self.vs)) + 2
        cx_v = int(math.floor((float(t_wc[0]) - self._origin_xyz[0]) / self.vs))
        cy_v = int(math.floor((float(t_wc[1]) - self._origin_xyz[1]) / self.vs))
        cz_v = int(math.floor((float(t_wc[2]) - self._origin_xyz[2]) / self.vs))

        bx0 = max(0, max(self._obs_min[0] - 1, cx_v - r_vox))
        by0 = max(0, max(self._obs_min[1] - 1, cy_v - r_vox))
        bz0 = max(0, max(self._obs_min[2] - 1, cz_v - r_vox))
        bx1 = min(self.nx, min(self._obs_max[0] + 1, cx_v + r_vox + 1))
        by1 = min(self.ny, min(self._obs_max[1] + 1, cy_v + r_vox + 1))
        bz1 = min(self.nz, min(self._obs_max[2] + 1, cz_v + r_vox + 1))

        if (bx1 - bx0) < 3 or (by1 - by0) < 3 or (bz1 - bz0) < 3:
            empty3 = np.zeros((0, 3), dtype=np.float32)
            return empty3, empty3, np.zeros((0,), dtype=np.uint8)

        T = self.tsdf[bx0:bx1, by0:by1, bz0:bz1]
        W = self.weight[bx0:bx1, by0:by1, bz0:bz1]
        rx, ry, rz = T.shape

        # 1-byte bool corner tests (32x less GPU memory bandwidth than stacking 8 float32 volumes!)
        w_ok = W >= min_weight
        obs_cell = (
            w_ok[:-1, :-1, :-1] & w_ok[1:, :-1, :-1] & w_ok[:-1, 1:, :-1] & w_ok[1:, 1:, :-1] &
            w_ok[:-1, :-1, 1:]  & w_ok[1:, :-1, 1:]  & w_ok[:-1, 1:, 1:]  & w_ok[1:, 1:, 1:]
        )
        neg = T < 0.0
        neg_any = (
            neg[:-1, :-1, :-1] | neg[1:, :-1, :-1] | neg[:-1, 1:, :-1] | neg[1:, 1:, :-1] |
            neg[:-1, :-1, 1:]  | neg[1:, :-1, 1:]  | neg[:-1, 1:, 1:]  | neg[1:, 1:, 1:]
        )
        all_neg = (
            neg[:-1, :-1, :-1] & neg[1:, :-1, :-1] & neg[:-1, 1:, :-1] & neg[1:, 1:, :-1] &
            neg[:-1, :-1, 1:]  & neg[1:, :-1, 1:]  & neg[:-1, 1:, 1:]  & neg[1:, 1:, 1:]
        )
        active_cell = obs_cell & neg_any & (~all_neg)

        act_sub = torch.nonzero(active_cell, as_tuple=False)
        V = act_sub.shape[0]
        if V < 4:
            empty3 = np.zeros((0, 3), dtype=np.float32)
            return empty3, empty3, np.zeros((0,), dtype=np.uint8)

        sx, sy, sz = act_sub[:, 0], act_sub[:, 1], act_sub[:, 2]
        ix, iy, iz = sx + bx0, sy + by0, sz + bz0

        # Gather 8-corner TSDF ONLY for active cells (V, 8)
        ct = torch.stack([
            T[sx, sy, sz],         T[sx + 1, sy, sz],     T[sx, sy + 1, sz],     T[sx + 1, sy + 1, sz],
            T[sx, sy, sz + 1],     T[sx + 1, sy, sz + 1], T[sx, sy + 1, sz + 1], T[sx + 1, sy + 1, sz + 1],
        ], dim=-1)
        ta = ct[:, self._edges_a]
        tb = ct[:, self._edges_b]
        cross = (ta < 0.0) != (tb < 0.0)

        denom = ta - tb
        denom_safe = torch.where(denom.abs() > 1e-6, denom, torch.ones_like(denom))
        alpha = torch.clamp(ta / denom_safe, 0.05, 0.95)

        pa = self._corner_off_t[self._edges_a]
        pb = self._corner_off_t[self._edges_b]
        p_cross = pa.unsqueeze(0) + alpha.unsqueeze(-1) * (pb - pa).unsqueeze(0)

        cross_f = cross.float().unsqueeze(-1)
        n_cross = torch.clamp(cross_f.sum(dim=1), min=1.0)
        local_pos = (p_cross * cross_f).sum(dim=1) / n_cross
        act_global_f = torch.stack([ix, iy, iz], dim=1).float()
        verts_w = self.origin.unsqueeze(0) + (act_global_f + local_pos) * self.vs

        # Outward surface normal per cell from TSDF gradient (points toward free space / camera!)
        gx_c = (ct[:, 1] + ct[:, 3] + ct[:, 5] + ct[:, 7]) - (ct[:, 0] + ct[:, 2] + ct[:, 4] + ct[:, 6])
        gy_c = (ct[:, 2] + ct[:, 3] + ct[:, 6] + ct[:, 7]) - (ct[:, 0] + ct[:, 1] + ct[:, 4] + ct[:, 5])
        gz_c = (ct[:, 4] + ct[:, 5] + ct[:, 6] + ct[:, 7]) - (ct[:, 0] + ct[:, 1] + ct[:, 2] + ct[:, 3])
        grad_c = torch.stack([gx_c, gy_c, gz_c], dim=1)
        grad_norm = torch.clamp(torch.linalg.norm(grad_c, dim=1, keepdim=True), min=1e-5)
        normals_w = grad_c / grad_norm  # (V, 3)

        # Multi-angle viewing coverage per cell (OR of 8 corners)
        VM = self.view_mask
        vm_cell = (
            VM[ix, iy, iz] | VM[ix + 1, iy, iz] | VM[ix, iy + 1, iz] | VM[ix + 1, iy + 1, iz] |
            VM[ix, iy, iz + 1] | VM[ix + 1, iy, iz + 1] | VM[ix, iy + 1, iz + 1] | VM[ix + 1, iy + 1, iz + 1]
        )

        # Emit 100% all-quad faces on smooth zero-crossing grid edges within ROI
        # Hysteresis cliff threshold: 1.45 for new quads, 1.75 for previously-emitted quads
        cell_id = torch.full((rx - 1, ry - 1, rz - 1), -1, device=self.device, dtype=torch.int32)
        cell_id[sx, sy, sz] = torch.arange(V, device=self.device, dtype=torch.int32)

        quads_list = []
        qkeys_list = []

        prev_mask = self.prev_quad_ttl[:, bx0:bx1, by0:by1, bz0:bz1] > 0
        ex_a, ex_b = T[:-1, 1:-1, 1:-1], T[1:, 1:-1, 1:-1]
        ex_prev = prev_mask[0, :-1, 1:-1, 1:-1]
        ex_thresh = torch.where(ex_prev, 1.75, 1.45)
        ex_cross = ((ex_a < 0.0) != (ex_b < 0.0)) & ((ex_a - ex_b).abs() < ex_thresh)
        ex_idx = torch.nonzero(ex_cross, as_tuple=False)
        if ex_idx.shape[0] > 0:
            ei, ej, ek = ex_idx[:, 0], ex_idx[:, 1] + 1, ex_idx[:, 2] + 1
            q0, q1, q2, q3 = cell_id[ei, ej - 1, ek - 1], cell_id[ei, ej, ek - 1], cell_id[ei, ej, ek], cell_id[ei, ej - 1, ek]
            ok = (q0 >= 0) & (q1 >= 0) & (q2 >= 0) & (q3 >= 0)
            quads_list.append(torch.stack([q0[ok], q1[ok], q2[ok], q3[ok]], dim=1))
            qkeys_list.append(torch.stack([torch.zeros_like(ei[ok]), ei[ok] + bx0, ej[ok] + by0, ek[ok] + bz0], dim=1))

        ey_a, ey_b = T[1:-1, :-1, 1:-1], T[1:-1, 1:, 1:-1]
        ey_prev = prev_mask[1, 1:-1, :-1, 1:-1]
        ey_thresh = torch.where(ey_prev, 1.75, 1.45)
        ey_cross = ((ey_a < 0.0) != (ey_b < 0.0)) & ((ey_a - ey_b).abs() < ey_thresh)
        ey_idx = torch.nonzero(ey_cross, as_tuple=False)
        if ey_idx.shape[0] > 0:
            ei, ej, ek = ey_idx[:, 0] + 1, ey_idx[:, 1], ey_idx[:, 2] + 1
            q0, q1, q2, q3 = cell_id[ei - 1, ej, ek - 1], cell_id[ei, ej, ek - 1], cell_id[ei, ej, ek], cell_id[ei - 1, ej, ek]
            ok = (q0 >= 0) & (q1 >= 0) & (q2 >= 0) & (q3 >= 0)
            quads_list.append(torch.stack([q0[ok], q1[ok], q2[ok], q3[ok]], dim=1))
            qkeys_list.append(torch.stack([torch.ones_like(ei[ok]), ei[ok] + bx0, ej[ok] + by0, ek[ok] + bz0], dim=1))

        ez_a, ez_b = T[1:-1, 1:-1, :-1], T[1:-1, 1:-1, 1:]
        ez_prev = prev_mask[2, 1:-1, 1:-1, :-1]
        ez_thresh = torch.where(ez_prev, 1.75, 1.45)
        ez_cross = ((ez_a < 0.0) != (ez_b < 0.0)) & ((ez_a - ez_b).abs() < ez_thresh)
        ez_idx = torch.nonzero(ez_cross, as_tuple=False)
        if ez_idx.shape[0] > 0:
            ei, ej, ek = ez_idx[:, 0] + 1, ez_idx[:, 1] + 1, ez_idx[:, 2]
            q0, q1, q2, q3 = cell_id[ei - 1, ej - 1, ek], cell_id[ei, ej - 1, ek], cell_id[ei, ej, ek], cell_id[ei - 1, ej, ek]
            ok = (q0 >= 0) & (q1 >= 0) & (q2 >= 0) & (q3 >= 0)
            quads_list.append(torch.stack([q0[ok], q1[ok], q2[ok], q3[ok]], dim=1))
            qkeys_list.append(torch.stack([torch.full_like(ei[ok], 2), ei[ok] + bx0, ej[ok] + by0, ek[ok] + bz0], dim=1))

        if not quads_list:
            empty3 = np.zeros((0, 3), dtype=np.float32)
            return empty3, empty3, np.zeros((0,), dtype=np.uint8)

        quads_t = torch.cat(quads_list, dim=0)
        if quads_t.shape[0] == 0:
            empty3 = np.zeros((0, 3), dtype=np.float32)
            return empty3, empty3, np.zeros((0,), dtype=np.uint8)
        qkeys_t = torch.cat(qkeys_list, dim=0)

        # Constrained Elastic Surface Nets relaxation on GPU:
        # 1) Responsive 50/50 EMA warm-start so closer/moved surfaces reshape quickly
        # 2) 4 iterations of tangential-weighted relaxation so walls stay 165-172 deg straight
        # 3) Deadband lock on sub-1.5cm residual jitter for mature vertices -> zero shimmer & high IoU
        hits_cur = self.vert_hits[ix, iy, iz]
        prev_v = self.vert_ema[ix, iy, iz]
        has_prev = hits_cur > 0

        if relax_iters > 0:
            cell_lo = self.origin.unsqueeze(0) + (act_global_f + 0.03) * self.vs
            cell_hi = self.origin.unsqueeze(0) + (act_global_f + 0.97) * self.vs

            e0, e1, e2, e3 = quads_t[:, [0, 1]], quads_t[:, [1, 2]], quads_t[:, [2, 3]], quads_t[:, [3, 0]]
            all_e = torch.cat([e0, e1, e2, e3], dim=0).to(torch.int64)
            src = torch.cat([all_e[:, 0], all_e[:, 1]], dim=0)
            dst = torch.cat([all_e[:, 1], all_e[:, 0]], dim=0)
            deg = torch.zeros((V, 1), device=self.device, dtype=torch.float32)
            deg.index_add_(0, src, torch.ones((src.shape[0], 1), device=self.device, dtype=torch.float32))
            deg_safe = torch.clamp(deg, min=1.0)

            verts_w = torch.where(has_prev.unsqueeze(1), 0.58 * prev_v + 0.42 * verts_w, verts_w)

            for _ in range(relax_iters):
                nbr_sum = torch.zeros_like(verts_w)
                nbr_sum.index_add_(0, src, verts_w[dst])
                nbr_avg = nbr_sum / deg_safe
                delta = nbr_avg - verts_w
                n_comp = (delta * normals_w).sum(dim=1, keepdim=True) * normals_w
                t_comp = delta - n_comp
                verts_w = verts_w + 0.55 * t_comp + 0.20 * n_comp
                verts_w = torch.minimum(torch.maximum(verts_w, cell_lo), cell_hi)

            # Post-relaxation deadband lock: pin tiny sub-2cm jitter while immediately reshaping >=2cm shifts
            dv_post = torch.linalg.norm(verts_w - prev_v, dim=1, keepdim=True)
            pin = (hits_cur.unsqueeze(1) >= 2) & (dv_post < 0.020)
            verts_w = torch.where(pin, prev_v, verts_w)
            self.vert_ema[ix, iy, iz] = verts_w
            self.vert_hits[ix, iy, iz] = torch.clamp(hits_cur + 1, max=1000)

        # GPU frustum, front-facing & temporal hysteresis filter
        R_wc_t = torch.from_numpy(R_wc.astype(np.float32)).to(self.device)
        t_wc_t = torch.from_numpy(t_wc.astype(np.float32)).to(self.device)

        q_centers = verts_w[quads_t].mean(dim=1)  # (Q, 3)
        q_norms = normals_w[quads_t].mean(dim=1)
        q_norms = q_norms / torch.clamp(torch.linalg.norm(q_norms, dim=1, keepdim=True), min=1e-5)

        to_cam = t_wc_t.unsqueeze(0) - q_centers
        dists = torch.linalg.norm(to_cam, dim=1)
        cos_view = (q_norms * to_cam).sum(dim=1) / torch.clamp(dists, min=1e-4)

        p_cam = (q_centers - t_wc_t.unsqueeze(0)) @ R_wc_t
        z = p_cam[:, 2]
        inv_z = 1.0 / torch.clamp(z, min=0.1)
        u = self.calib.fx * (p_cam[:, 0] * inv_z) + self.calib.cx
        v = self.calib.fy * (p_cam[:, 1] * inv_z) + self.calib.cy

        was_prev = self.prev_quad_ttl[qkeys_t[:, 0], qkeys_t[:, 1], qkeys_t[:, 2], qkeys_t[:, 3]] > 0

        in_core = (
            (z > 0.25) & (z < 4.6) &
            (u >= 0.0) & (u <= self.calib.width) &
            (v >= 0.0) & (v <= self.calib.height)
        )
        in_vis = (
            (z > 0.18) & (z < 5.0) &
            (u >= -110.0) & (u <= self.calib.width + 110.0) &
            (v >= -90.0) & (v <= self.calib.height + 90.0)
        )
        in_wide = (
            (z > 0.12) & (z < 5.5) &
            (u >= -180.0) & (u <= self.calib.width + 180.0) &
            (v >= -150.0) & (v <= self.calib.height + 150.0)
        )

        # GPU 5-point (4 corners + center) coarse Z-buffer occlusion culling (<0.15 ms on CUDA):
        # hides floor/legs under a table and walls behind furniture without punching holes in flat surfaces!
        zb_w, zb_h = 24, 18
        zbuf = torch.full((zb_h * zb_w,), 1e9, dtype=torch.float32, device=self.device)
        occ_src = (cos_view > -0.10) & in_core
        q_src_idx = quads_t[occ_src]  # (Qs, 4)
        if q_src_idx.shape[0] > 0:
            pts5 = torch.cat([verts_w[q_src_idx], q_centers[occ_src].unsqueeze(1)], dim=1).reshape(-1, 3)
            p5_cam = (pts5 - t_wc_t.unsqueeze(0)) @ R_wc_t
            z5 = p5_cam[:, 2]
            iz5 = 1.0 / torch.clamp(z5, min=0.1)
            u5 = self.calib.fx * (p5_cam[:, 0] * iz5) + self.calib.cx
            v5 = self.calib.fy * (p5_cam[:, 1] * iz5) + self.calib.cy
            in5 = (z5 > 0.20) & (z5 < 4.8) & (u5 >= 0.0) & (u5 < self.calib.width) & (v5 >= 0.0) & (v5 < self.calib.height)
            bu5 = torch.clamp((u5[in5] * (zb_w / float(self.calib.width))).long(), 0, zb_w - 1)
            bv5 = torch.clamp((v5[in5] * (zb_h / float(self.calib.height))).long(), 0, zb_h - 1)
            zbuf.scatter_reduce_(0, bv5 * zb_w + bu5, z5[in5], reduce="amin", include_self=True)

        bu_q = torch.clamp((u * (zb_w / float(self.calib.width))).long(), 0, zb_w - 1)
        bv_q = torch.clamp((v * (zb_h / float(self.calib.height))).long(), 0, zb_h - 1)
        z_front = zbuf[bv_q * zb_w + bu_q]
        occluded = in_core & (z > (z_front + 0.28))

        keep_gpu = (
            ~occluded
            & (
                ((cos_view > -0.15) & (in_vis | (dists < 3.0)))
                | (was_prev & (cos_view > -0.35) & (in_wide | (dists < 3.4)))
            )
        )
        if not torch.any(keep_gpu):
            self.prev_quad_ttl.zero_()
            empty3 = np.zeros((0, 3), dtype=np.float32)
            return empty3, empty3, np.zeros((0,), dtype=np.uint8)

        quads_sel = quads_t[keep_gpu]
        qkeys_sel = qkeys_t[keep_gpu]
        wp_k = was_prev[keep_gpu]
        ic_k = in_core[keep_gpu]
        iv_k = in_vis[keep_gpu]
        iw_k = in_wide[keep_gpu]
        d_k = dists[keep_gpu]

        # Strict screen-first hysteresis priority
        scores = torch.where(
            wp_k & iv_k,
            26.0 - d_k,
            torch.where(
                ic_k,
                16.0 - d_k,
                torch.where(wp_k & iw_k, 8.0 - d_k, -d_k),
            ),
        )
        order_t = torch.argsort(scores, descending=True)
        sel_idx = order_t[:2600]
        quads_sel = quads_sel[sel_idx]
        qkeys_sel = qkeys_sel[sel_idx]

        # Compact vertex indexing on GPU
        uniq_v, inv_idx = torch.unique(quads_sel.reshape(-1), return_inverse=True)
        quads_loc_t = inv_idx.reshape(-1, 4)
        V_loc = int(uniq_v.shape[0])

        # GPU SWAR 24-bit popcount for viewing coverage (zero Python loops!)
        vm_u = vm_cell[uniq_v]
        pc = vm_u - ((vm_u >> 1) & 0x55555555)
        pc = (pc & 0x33333333) + ((pc >> 2) & 0x33333333)
        pc = (pc + (pc >> 4)) & 0x0F0F0F0F
        pc = (pc + (pc >> 8) + (pc >> 16)) & 0x3F
        vert_cyan_t = pc >= 2

        # GPU Shiloach-Vishkin connected-component pruning (O(log V) pointer jumping: 8^4 = 4096 max diameter!)
        if min_component_verts > 1:
            parent = torch.arange(V_loc, device=self.device, dtype=torch.int64)
            e_u = torch.cat([quads_loc_t[:, 0], quads_loc_t[:, 1], quads_loc_t[:, 2], quads_loc_t[:, 3]])
            e_v = torch.cat([quads_loc_t[:, 1], quads_loc_t[:, 2], quads_loc_t[:, 3], quads_loc_t[:, 0]])
            for _ in range(4):
                pu = parent[e_u]
                pv = parent[e_v]
                hi = torch.maximum(pu, pv)
                lo = torch.minimum(pu, pv)
                parent.scatter_reduce_(0, hi, lo, reduce="amin", include_self=True)
                parent = parent[parent]
                parent = parent[parent]
                parent = parent[parent]
            parent = parent[parent]
            counts = torch.bincount(parent, minlength=V_loc)
            keep_cc = counts[parent[quads_loc_t[:, 0]]] >= min_component_verts
            quads_loc_t = quads_loc_t[keep_cc]
            qkeys_sel = qkeys_sel[keep_cc]
            if quads_loc_t.shape[0] == 0:
                ttl_roi = self.prev_quad_ttl[:, bx0:bx1, by0:by1, bz0:bz1]
                self.prev_quad_ttl[:, bx0:bx1, by0:by1, bz0:bz1] = torch.where(ttl_roi > 0, ttl_roi - 1, ttl_roi)
                empty3 = np.zeros((0, 3), dtype=np.float32)
                return empty3, empty3, np.zeros((0,), dtype=np.uint8)

        # Vectorized quad-intact edge packing up to max_edges (1,536) — ZERO Python loops!
        quads_local = quads_loc_t.cpu().numpy()
        verts_local = verts_w[uniq_v].cpu().numpy()
        vert_cyan = vert_cyan_t.cpu().numpy()
        Q = len(quads_local)

        eu = quads_local[:, (0, 1, 2, 3)].reshape(-1)
        ev = quads_local[:, (1, 2, 3, 0)].reshape(-1)
        ea_idx = np.minimum(eu, ev)
        eb_idx = np.maximum(eu, ev)
        keys = ea_idx.astype(np.int64) * V_loc + eb_idx.astype(np.int64)
        _, first_idx = np.unique(keys, return_index=True)
        first_quad = first_idx >> 2  # // 4
        new_per_quad = np.bincount(first_quad, minlength=Q)
        cum_edges = np.cumsum(new_per_quad)
        n_emit = int(np.searchsorted(cum_edges, max_edges, side="right"))

        # Update O(1) GPU hysteresis TTL mask directly on GPU (ROI-only!)
        ttl_roi = self.prev_quad_ttl[:, bx0:bx1, by0:by1, bz0:bz1]
        self.prev_quad_ttl[:, bx0:bx1, by0:by1, bz0:bz1] = torch.where(ttl_roi > 0, ttl_roi - 1, ttl_roi)
        if n_emit > 0:
            em_k = qkeys_sel[:n_emit]
            self.prev_quad_ttl[em_k[:, 0], em_k[:, 1], em_k[:, 2], em_k[:, 3]] = 3

        keep_e = first_quad < n_emit
        if not np.any(keep_e):
            empty3 = np.zeros((0, 3), dtype=np.float32)
            return empty3, empty3, np.zeros((0,), dtype=np.uint8)

        e_sel = first_idx[keep_e]
        u_sel = ea_idx[e_sel]
        v_sel = eb_idx[e_sel]
        ea_out = verts_local[u_sel]
        eb_out = verts_local[v_sel]
        col_out = np.where(vert_cyan[u_sel] & vert_cyan[v_sel], 0, 1).astype(np.uint8)
        return ea_out, eb_out, col_out


# ---------------------------------------------------------------------------
# 3b. Persistent, Never-Unloading, Any-Size Global Coarse Minimap Store (MMAP/MPOS)
# ---------------------------------------------------------------------------

STEREO_MAX_MMAP_EDGES = 1024

_MINIMAP_BOX_CENTERS_928 = {
    1: (130.0, 165.0),  # tl
    2: (798.0, 165.0),  # tr
    3: (130.0, 615.0),  # bl
    4: (798.0, 615.0),  # br
}
_MINIMAP_PALETTE_BGR = (
    (255, 215, 50),   # 0: Quest Cyan (>=2 angles)
    (40, 165, 255),   # 1: Warm Amber (1 angle)
    (255, 50, 255),   # 2: Bright Magenta ("You Are Here" arrow)
)


class GlobalCoarseMap:
    """Persistent, never-unloading, unbounded-size coarse global surface store.

    Accumulates world-space surface cells across the entire session (3 m room,
    10 m hall, or 20+ m multi-room) and builds adaptive <=1,024-edge MMAP
    snapshots at 1 Hz with ceiling stripped for a clear 27.5 deg isometric view.
    """

    _KEY_BIAS = 524288  # 2^19 -> +/- 73 km at 0.14 m base resolution

    def __init__(self, calib: StereoCalib, base_res: float = 0.14):
        self.calib = calib
        self.base_res = float(base_res)
        self._inv_res = 1.0 / self.base_res
        # Packed int64 key -> [px_sum, py_sum, pz_sum, nx_sum, ny_sum, nz_sum, hits, view_mask]
        self._cells: dict[int, list] = {}

        stride = 8
        H, W = calib.height, calib.width
        ys = np.arange(4, H - 6, stride, dtype=np.int32)
        xs = np.arange(4, W - 6, stride, dtype=np.int32)
        uu, vv = np.meshgrid(xs, ys)
        self._u = uu.ravel()
        self._v = vv.ravel()
        self._rx = ((self._u - calib.cx) / calib.fx).astype(np.float32)
        self._ry = ((self._v - calib.cy) / calib.fy).astype(np.float32)
        self._rx_dx = ((self._u + 2 - calib.cx) / calib.fx).astype(np.float32)
        self._ry_dy = ((self._v + 2 - calib.cy) / calib.fy).astype(np.float32)

        self.c_room = np.zeros(3, dtype=np.float32)
        self.r_room = 1.0
        self.last_n_edges = 0
        self.last_cell_m = 0.28

    def integrate_depth(self, depth_np: np.ndarray, R_wc: np.ndarray, t_wc: np.ndarray) -> None:
        """Accumulate strided depth surface points + normals into the persistent global store (<0.15 ms)."""
        z0 = depth_np[self._v, self._u]
        zx = depth_np[self._v, self._u + 2]
        zy = depth_np[self._v + 2, self._u]
        valid = (
            (z0 > 0.35) & (z0 < 4.3)
            & (zx > 0.35) & (zy > 0.35)
            & (np.abs(zx - z0) < 0.22)
            & (np.abs(zy - z0) < 0.22)
        )
        if not np.any(valid):
            return

        z = z0[valid]
        zx_v = zx[valid]
        zy_v = zy[valid]
        rx = self._rx[valid]
        ry = self._ry[valid]

        p0 = np.stack((rx * z, ry * z, z), axis=1)
        px = np.stack((self._rx_dx[valid] * zx_v, ry * zx_v, zx_v), axis=1)
        py = np.stack((rx * zy_v, self._ry_dy[valid] * zy_v, zy_v), axis=1)
        n_cam = np.cross(px - p0, py - p0)
        nn = np.linalg.norm(n_cam, axis=1, keepdims=True)
        good_n = nn[:, 0] > 1e-6
        if not np.any(good_n):
            return
        p0 = p0[good_n]
        n_cam = n_cam[good_n] / nn[good_n]
        # Orient surface normals toward camera (free-space side)
        flip = np.sum(n_cam * p0, axis=1) > 0.0
        n_cam[flip] = -n_cam[flip]

        R_f = R_wc.astype(np.float32)
        t_f = t_wc.astype(np.float32)
        p_w = p0 @ R_f.T + t_f[None, :]
        n_w = n_cam @ R_f.T

        dx = p_w[:, 0] - t_f[0]
        dy = p_w[:, 1] - t_f[1]
        dz = p_w[:, 2] - t_f[2]
        az = np.arctan2(-dz, -dx)
        az_bin = np.clip(((az + math.pi) * (12.0 / (2.0 * math.pi))).astype(np.int32), 0, 11)
        el_bin = (-dy > 0.35 * np.hypot(dx, dz)).astype(np.int32)
        bits = (1 << (az_bin + 12 * el_bin)).astype(np.int32)

        ijk = np.floor(p_w * self._inv_res).astype(np.int64)
        B = self._KEY_BIAS
        keys = (ijk[:, 0] + B) | ((ijk[:, 1] + B) << 20) | ((ijk[:, 2] + B) << 40)
        uniq_k, first_idx = np.unique(keys, return_index=True)

        pw_u = p_w[first_idx]
        nw_u = n_w[first_idx]
        bt_u = bits[first_idx]
        cells = self._cells
        for i, k_val in enumerate(uniq_k.tolist()):
            px_i = float(pw_u[i, 0])
            py_i = float(pw_u[i, 1])
            pz_i = float(pw_u[i, 2])
            nx_i = float(nw_u[i, 0])
            ny_i = float(nw_u[i, 1])
            nz_i = float(nw_u[i, 2])
            b_i = int(bt_u[i])
            entry = cells.get(k_val)
            if entry is None:
                cells[k_val] = [px_i, py_i, pz_i, nx_i, ny_i, nz_i, 1, b_i]
            else:
                entry[0] += px_i
                entry[1] += py_i
                entry[2] += pz_i
                entry[3] += nx_i
                entry[4] += ny_i
                entry[5] += nz_i
                entry[6] += 1
                entry[7] |= b_i

    def build_snapshot(
        self,
        max_edges: int = STEREO_MAX_MMAP_EDGES,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Build normalized [-1..+1] global room wireframe edges fitting cleanly in <= max_edges."""
        if len(self._cells) < 6:
            return None

        arr = np.asarray(list(self._cells.values()), dtype=np.float64)
        hits = arr[:, 6]
        mask = hits >= 2.0
        if int(np.count_nonzero(mask)) < 40:
            mask = hits >= 1.0
        arr = arr[mask]
        if len(arr) < 6:
            return None

        inv_h = 1.0 / arr[:, 6:7]
        pts = (arr[:, 0:3] * inv_h).astype(np.float32)
        nsum = arr[:, 3:6].astype(np.float32)
        norms = nsum / np.maximum(np.linalg.norm(nsum, axis=1, keepdims=True), 1e-5)
        vm = arr[:, 7].astype(np.int64)
        is_cyan = (vm & (vm - 1)) != 0

        # Strip ceiling: world +Y is DOWN, so ceiling has downward normal ny > 0.65 or top 18% height
        y_min = float(np.percentile(pts[:, 1], 1.0))
        y_max = float(np.percentile(pts[:, 1], 99.0))
        y_span = y_max - y_min
        is_ceiling = norms[:, 1] > 0.65
        if y_span > 1.5:
            is_ceiling = is_ceiling | (pts[:, 1] < (y_min + 0.18 * y_span))
        keep = ~is_ceiling
        if int(np.count_nonzero(keep)) >= 6:
            pts = pts[keep]
            norms = norms[keep]
            is_cyan = is_cyan[keep]

        bmin = pts.min(axis=0)
        bmax = pts.max(axis=0)
        c_room = (0.5 * (bmin + bmax)).astype(np.float32)
        r_room = max(0.65, float(np.percentile(np.linalg.norm(pts - c_room[None, :], axis=1), 98.0)))
        self.c_room = c_room
        self.r_room = r_room

        # Auto-adapt coarse cell stride so any-size room or multi-room fits cleanly inside <= max_edges
        cell = max(0.28, r_room / 8.5)
        B = self._KEY_BIAS
        best_u = best_v = None
        best_vpos = best_vcyan = None

        for _ in range(12):
            ijk = np.floor((pts - c_room[None, :]) / cell).astype(np.int64)
            keys = (ijk[:, 0] + B) | ((ijk[:, 1] + B) << 20) | ((ijk[:, 2] + B) << 40)
            uniq_k, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
            V = len(uniq_k)
            if V < 2:
                break

            inv_c = 1.0 / counts.astype(np.float64)
            vx = np.bincount(inv, weights=pts[:, 0], minlength=V) * inv_c
            vy = np.bincount(inv, weights=pts[:, 1], minlength=V) * inv_c
            vz = np.bincount(inv, weights=pts[:, 2], minlength=V) * inv_c
            v_pos = np.stack((vx, vy, vz), axis=1).astype(np.float32)
            v_cyan = np.bincount(inv, weights=is_cyan.astype(np.float64), minlength=V) >= (0.30 * counts)

            u_parts = []
            v_parts = []
            has_px = has_pz = has_mz = None

            for di, dj, dk in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                nbr_k = uniq_k + di + (dj << 20) + (dk << 40)
                pos = np.searchsorted(uniq_k, nbr_k)
                pos_c = np.minimum(pos, V - 1)
                ok = (pos < V) & (uniq_k[pos_c] == nbr_k)
                if di == 1 and dj == 0 and dk == 0:
                    has_px = ok
                elif di == 0 and dj == 0 and dk == 1:
                    has_pz = ok
                if np.any(ok):
                    u_idx = np.nonzero(ok)[0]
                    v_idx = pos_c[ok]
                    u_parts.append(u_idx)
                    v_parts.append(v_idx)

            # Bridge 45-degree diagonal walls in XZ when neither axis-aligned intermediate neighbor exists
            nbr_mz = uniq_k - (1 << 40)
            pos_mz = np.searchsorted(uniq_k, nbr_mz)
            has_mz = (pos_mz < V) & (uniq_k[np.minimum(pos_mz, V - 1)] == nbr_mz)

            for dk, has_z_side in ((1, has_pz), (-1, has_mz)):
                nbr_d = uniq_k + 1 + (dk << 40)
                pos_d = np.searchsorted(uniq_k, nbr_d)
                pos_dc = np.minimum(pos_d, V - 1)
                ok_d = (pos_d < V) & (uniq_k[pos_dc] == nbr_d) & (~has_px) & (~has_z_side)
                if np.any(ok_d):
                    u_parts.append(np.nonzero(ok_d)[0])
                    v_parts.append(pos_dc[ok_d])

            if not u_parts:
                break

            u_all = np.concatenate(u_parts)
            v_all = np.concatenate(v_parts)

            # Reject tiny isolated 2-cell floating specks when map has enough structure
            if len(u_all) > 20:
                deg = np.bincount(np.concatenate((u_all, v_all)), minlength=V)
                non_speck = ~((deg[u_all] == 1) & (deg[v_all] == 1))
                if np.any(non_speck):
                    u_all = u_all[non_speck]
                    v_all = v_all[non_speck]

            # Light 1-pass Laplacian smoothing so walls/floor look straight & architectural
            if len(u_all) > 0:
                deg_s = np.bincount(np.concatenate((u_all, v_all)), minlength=V).astype(np.float32)
                deg_safe = np.maximum(deg_s, 1.0)[:, None]
                nsum_v = np.zeros_like(v_pos)
                np.add.at(nsum_v, u_all, v_pos[v_all])
                np.add.at(nsum_v, v_all, v_pos[u_all])
                has_nbr = deg_s > 0
                v_smooth = np.where(has_nbr[:, None], 0.65 * v_pos + 0.35 * (nsum_v / deg_safe), v_pos)
                v_pos = v_smooth.astype(np.float32)

            best_u, best_v, best_vpos, best_vcyan = u_all, v_all, v_pos, v_cyan
            self.last_cell_m = float(cell)
            if len(u_all) <= max_edges:
                break
            cell *= 1.08

        if best_u is None or len(best_u) == 0:
            return None

        if len(best_u) > max_edges:
            best_u = best_u[:max_edges]
            best_v = best_v[:max_edges]

        v_norm = np.clip((best_vpos - c_room[None, :]) / float(r_room), -1.0, 1.0)
        ea_norm = v_norm[best_u]
        eb_norm = v_norm[best_v]
        col = np.where(best_vcyan[best_u] & best_vcyan[best_v], 0, 1).astype(np.uint8)
        self.last_n_edges = int(len(ea_norm))
        return ea_norm, eb_norm, col


def pack_mmap(
    ea_norm: np.ndarray,
    eb_norm: np.ndarray,
    ec: np.ndarray,
    corner: int,
    max_edges: int = STEREO_MAX_MMAP_EDGES,
) -> bytes:
    """Pack MMAP binary payload (4 + 14 * n_edges bytes) for stereo_cam v1.0.0."""
    ea = ea_norm[:max_edges]
    eb = eb_norm[:max_edges]
    col = ec[:max_edges]
    ne = len(ea)

    buf = bytearray(struct.pack(">HBB", ne, int(corner) & 0xFF, 0))
    if ne > 0:
        pa_i16 = np.clip(np.round(ea * 10000.0), -10000, 10000).astype("<i2")
        pb_i16 = np.clip(np.round(eb * 10000.0), -10000, 10000).astype("<i2")
        rec = np.empty(
            ne,
            dtype=np.dtype([("a", "<i2", 3), ("b", "<i2", 3), ("c", "u1"), ("pad", "u1")]),
        )
        rec["a"] = pa_i16
        rec["b"] = pb_i16
        rec["c"] = col.astype(np.uint8)
        rec["pad"] = 0
        buf.extend(rec.tobytes())
    return bytes(buf)


def unpack_mmap(pkt: bytes) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    """Unpack MMAP binary payload -> (corner, ea_norm, eb_norm, ec)."""
    ne, corner, _ = struct.unpack(">HBB", pkt[:4])
    if ne == 0:
        e3 = np.zeros((0, 3), dtype=np.float32)
        return corner, e3, e3, np.zeros((0,), dtype=np.uint8)
    dt = np.dtype([("a", "<i2", 3), ("b", "<i2", 3), ("c", "u1"), ("pad", "u1")])
    rec = np.frombuffer(pkt, dtype=dt, count=ne, offset=4)
    ea = rec["a"].astype(np.float32) * (1.0 / 10000.0)
    eb = rec["b"].astype(np.float32) * (1.0 / 10000.0)
    ec = rec["c"].astype(np.uint8)
    return corner, ea, eb, ec


def pack_mpos(ux: float, uy: float, uz: float, uyaw: float) -> bytes:
    """Pack 16-byte MPOS payload (<4f: ux, uy, uz, uyaw) for stereo_cam v1.0.0."""
    return struct.pack(
        "<4f",
        float(np.clip(ux, -0.95, 0.95)),
        float(np.clip(uy, -0.95, 0.95)),
        float(np.clip(uz, -0.95, 0.95)),
        float(uyaw),
    )


def unpack_mpos(pkt: bytes) -> Tuple[float, float, float, float]:
    """Unpack 16-byte MPOS payload -> (ux, uy, uz, uyaw)."""
    return struct.unpack("<4f", pkt[:16])


def render_minimap_2d_overlay(
    img_bgr: np.ndarray,
    mmap_pkt: Optional[bytes],
    mpos_pkt: Optional[bytes],
    elapsed_s: float,
    corner_override: Optional[int] = None,
) -> None:
    """Render plain-2D shaded 220x190 minimap + rotating room + magenta arrow ON TOP of img_bgr."""
    corner = corner_override if corner_override is not None else 0
    ea = eb = ec = None
    if mmap_pkt is not None and len(mmap_pkt) >= 4:
        mm_corner, ea, eb, ec = unpack_mmap(mmap_pkt)
        if corner_override is None:
            corner = mm_corner

    if corner not in _MINIMAP_BOX_CENTERS_928:
        return

    H, W = img_bgr.shape[:2]
    cx928, cy720 = _MINIMAP_BOX_CENTERS_928[corner]
    sx, sy = W / 928.0, H / 720.0
    bw, bh = 220.0 * sx, 190.0 * sy
    box_cx = cx928 * sx
    box_cy = cy720 * sy
    bx0 = max(0, int(round(box_cx - 0.5 * bw)))
    by0 = max(0, int(round(box_cy - 0.5 * bh)))
    bx1 = min(W - 1, int(round(box_cx + 0.5 * bw)))
    by1 = min(H - 1, int(round(box_cy + 0.5 * bh)))

    # Dark translucent shaded box drawn ON TOP of room mesh so it cleanly covers mesh behind it
    roi = img_bgr[by0:by1, bx0:bx1]
    if roi.size > 0:
        dark = np.full_like(roi, (12, 16, 22))
        cv2.addWeighted(dark, 0.84, roi, 0.16, 0.0, roi)
        cv2.rectangle(img_bgr, (bx0, by0), (bx1, by1), (110, 130, 145), 1, cv2.LINE_AA)

    yaw = 0.55 * float(elapsed_s)
    cy, sy_r = math.cos(yaw), math.sin(yaw)
    pitch = math.radians(27.5)
    cp, sp = math.cos(pitch), math.sin(pitch)
    rad_px = 0.40 * min(bw, bh)
    clip_rect = (bx0 + 2, by0 + 2, max(1, bx1 - bx0 - 4), max(1, by1 - by0 - 4))

    def _proj_2d(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rx = pts[:, 0] * cy + pts[:, 2] * sy_r
        ry = pts[:, 1]
        rz = -pts[:, 0] * sy_r + pts[:, 2] * cy
        px = box_cx + rx * rad_px
        py = box_cy + (ry * cp - rz * sp) * rad_px
        return px, py

    if ea is not None and len(ea) > 0:
        xa, ya = _proj_2d(ea)
        xb, yb = _proj_2d(eb)
        for i in range(len(ea)):
            ok, p0, p1 = cv2.clipLine(
                clip_rect,
                (int(round(xa[i])), int(round(ya[i]))),
                (int(round(xb[i])), int(round(yb[i]))),
            )
            if ok:
                c_idx = int(ec[i])
                col = _MINIMAP_PALETTE_BGR[0] if c_idx == 0 else _MINIMAP_PALETTE_BGR[1]
                cv2.line(img_bgr, p0, p1, col, 1, cv2.LINE_AA)

    if mpos_pkt is not None and len(mpos_pkt) >= 16:
        ux, uy, uz, uyaw = unpack_mpos(mpos_pkt)
        p_u = np.array([ux, uy, uz], dtype=np.float32)
        fwd = np.array([math.sin(uyaw), 0.0, math.cos(uyaw)], dtype=np.float32)
        right = np.array([math.cos(uyaw), 0.0, -math.sin(uyaw)], dtype=np.float32)
        L = 0.28
        W_arr = 0.16
        p_tip = p_u + fwd * (0.65 * L)
        p_tail = p_u - fwd * (0.55 * L)
        p_left = p_u - fwd * (0.12 * L) - right * W_arr
        p_right = p_u - fwd * (0.12 * L) + right * W_arr

        arr_a = np.stack((p_tail, p_tip, p_tip, p_left), axis=0)
        arr_b = np.stack((p_tip, p_left, p_right, p_right), axis=0)
        axa, aya = _proj_2d(arr_a)
        axb, ayb = _proj_2d(arr_b)
        col_mag = _MINIMAP_PALETTE_BGR[2]
        for i in range(4):
            ok, p0, p1 = cv2.clipLine(
                clip_rect,
                (int(round(axa[i])), int(round(aya[i]))),
                (int(round(axb[i])), int(round(ayb[i]))),
            )
            if ok:
                cv2.line(img_bgr, p0, p1, col_mag, 2, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# 4. Unified Engine Wrapper
# ---------------------------------------------------------------------------

@dataclass
class FrameOutput:
    R_wc: np.ndarray
    t_wc: np.ndarray
    R_imu_ref: np.ndarray
    edges_a: np.ndarray
    edges_b: np.ndarray
    edges_col: np.ndarray
    status: str
    n_inliers: int
    ms_rect: float
    ms_depth: float
    ms_track: float
    ms_tsdf: float
    ms_mesh: float
    global_cov_pct: int = 0
    global_surface_voxels: int = 0
    center_dist_m: Optional[float] = None
    center_err_m: Optional[float] = None

    @property
    def ms_total(self) -> float:
        return self.ms_rect + self.ms_depth + self.ms_track + self.ms_tsdf + self.ms_mesh


STEREO_MAX_EDGES = 2560
MINIMAP_CORNER_MAP = {"off": 0, "tl": 1, "tr": 2, "bl": 3, "br": 4}
MINIMAP_CORNER_NAMES = {0: "off", 1: "tl", 2: "tr", 3: "bl", 4: "br"}


class CleanRoomEngine:
    """Unified stereo-inertial SLAM + GPU TSDF Surface Nets AR mesh engine.

    Processes rectified stereo pairs + 100 Hz IMU quaternions into:
    - Drift-bounded 6-DoF camera poses (Known-Rotation 3-DoF VIO + 4-DoF ORB loop closure)
    - All-quad 3D room wireframe edges for MSH3 streaming (2,560 max edges; 4 reserved
      for the optional 3D center rangefinder crosshair when enabled)
    - Progressive 1 Hz global minimap snapshots (MMAP) + per-frame pose arrows (MPOS)
    """

    def __init__(
        self,
        calib: StereoCalib,
        voxel_size: float = 0.092,
        mesh_every: int = 2,
        device: str = "cuda",
        depth_iters: int = 4,
        depth_size: Optional[Tuple[int, int]] = None,
        minimap: str = "br",
        crosshair: bool = True,
    ):
        self.calib = calib
        self.depth_net = RaftStereoDepth(calib, device=device, num_iters=depth_iters, infer_size=depth_size)
        self.tracker = KnownRotationVIO(calib)
        self.tsdf = SurfaceNetsTSDF(calib, voxel_size=voxel_size, device=device)
        self.global_map = GlobalCoarseMap(calib, base_res=0.14)
        self.mesh_every = mesh_every
        self.frame_count = 0
        self._last_edges = (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.uint8),
        )
        self._last_global_cov = (0, 0)

        # Exact rectified ray corresponding to the physical center (464, 360) of the 928x720 raw Left view
        c2l = calib.cam2_left
        r_raw = np.array([
            (calib.width * 0.5 - c2l.cx) / c2l.fx,
            (calib.height * 0.5 - c2l.cy) / c2l.fy,
            1.0,
        ], dtype=np.float64)
        # cam2_left.R is R_rawL_from_rectL = R1.T, so R1 = cam2_left.R.T
        r_rect = c2l.R.T @ r_raw
        self._center_ray_rect = r_rect / float(r_rect[2])
        self._center_u0 = int(np.clip(round(calib.fx * self._center_ray_rect[0] + calib.cx), 5, calib.width - 6))
        self._center_v0 = int(np.clip(round(calib.fy * self._center_ray_rect[1] + calib.cy), 5, calib.height - 6))
        self._fB = float(calib.fx * calib.baseline_m)
        self._cross_tan_out = math.tan(math.radians(1.4))
        self._cross_tan_in = math.tan(math.radians(0.35))
        self._ema_dist_m: Optional[float] = None
        self._ema_err_m: Optional[float] = None

        self.minimap = "off"
        self.set_minimap(minimap)
        self.crosshair = True
        self.set_crosshair(crosshair)

    def set_minimap(self, minimap: str) -> None:
        """Update minimap corner ('off', 'tl', 'tr', 'bl', 'br')."""
        self.minimap = minimap if minimap in ("off", "tl", "tr", "bl", "br") else "br"

    def set_crosshair(self, enabled: bool) -> None:
        """Enable or disable the 3D center rangefinder crosshair.

        When disabled, center depth sampling is skipped and all STEREO_MAX_EDGES (2,560)
        are allocated to the live room wireframe mesh.
        """
        self.crosshair = bool(enabled)
        if not self.crosshair:
            self._ema_dist_m = None
            self._ema_err_m = None

    def build_mmap_packet(self, corner: int) -> Optional[bytes]:
        """Build 1 Hz MMAP binary packet (<=1,024 edges) from persistent global coarse store."""
        snap = self.global_map.build_snapshot(max_edges=STEREO_MAX_MMAP_EDGES)
        if snap is None:
            return None
        ea_norm, eb_norm, ec = snap
        return pack_mmap(ea_norm, eb_norm, ec, corner=corner, max_edges=STEREO_MAX_MMAP_EDGES)

    def build_mpos_packet(self, t_wc: np.ndarray, R_wc: np.ndarray) -> bytes:
        """Build per-frame 16-byte MPOS packet (<4f: ux, uy, uz, uyaw) for 60 Hz arrow."""
        c_room = self.global_map.c_room
        r_room = max(float(self.global_map.r_room), 1e-3)
        u_rel = (t_wc.astype(np.float32) - c_room) / r_room
        uyaw = math.atan2(float(R_wc[0, 2]), float(R_wc[2, 2]))
        return pack_mpos(float(u_rel[0]), float(u_rel[1]), float(u_rel[2]), uyaw)

    def _measure_center_depth(self, depth_np: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
        """Sample 11x11 patch around exact display-center ray for live metric distance + error (<0.3 ms)."""
        u0, v0 = self._center_u0, self._center_v0
        z_patch = depth_np[v0 - 5 : v0 + 6, u0 - 5 : u0 + 6]
        valid = z_patch > 0.0
        if int(np.count_nonzero(valid)) < 20:
            self._ema_dist_m = None
            self._ema_err_m = None
            return None, None

        z_val = z_patch[valid]
        dist_raw = float(np.median(z_val))
        d_val = self._fB / z_val
        d_std = float(np.std(d_val))

        if self.depth_net.last_epi_gpu is not None:
            e_patch = self.depth_net.last_epi_gpu[v0 - 5 : v0 + 6, u0 - 5 : u0 + 6].cpu().numpy()
            e_med = float(np.median(e_patch[valid]))
        else:
            e_med = 0.30

        sigma_stereo = (dist_raw * dist_raw / self._fB) * max(0.30, d_std, e_med)
        p25, p75 = np.percentile(z_val, (25.0, 75.0))
        iqr_z = 0.5 * float(p75 - p25)
        err_raw = float(np.clip(math.hypot(sigma_stereo, iqr_z), 0.01, 0.99))

        # Light 3-frame EMA (alpha=0.5), resetting immediately on large jump > 0.15 m
        if self._ema_dist_m is None or abs(dist_raw - self._ema_dist_m) > 0.15:
            self._ema_dist_m = dist_raw
            self._ema_err_m = err_raw
        else:
            self._ema_dist_m = 0.5 * dist_raw + 0.5 * self._ema_dist_m
            self._ema_err_m = 0.5 * err_raw + 0.5 * self._ema_err_m

        return float(self._ema_dist_m), float(np.clip(self._ema_err_m, 0.01, 0.99))

    def _build_center_crosshair(
        self,
        R_wc: np.ndarray,
        t_wc: np.ndarray,
        dist_m: Optional[float],
        err_m: Optional[float],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build 4 world-space 3D stereo crosshair edges at the exact hit distance."""
        z_cross = dist_m if dist_m is not None else 1.5
        p_hit = t_wc + R_wc @ (self._center_ray_rect * z_cross)
        right_w = R_wc[:, 0]
        down_w = R_wc[:, 1]
        r_out = z_cross * self._cross_tan_out
        r_in = z_cross * self._cross_tan_in

        ea = np.stack((
            p_hit - right_w * r_out,
            p_hit + right_w * r_in,
            p_hit - down_w * r_out,
            p_hit + down_w * r_in,
        ), axis=0).astype(np.float32)
        eb = np.stack((
            p_hit - right_w * r_in,
            p_hit + right_w * r_out,
            p_hit - down_w * r_in,
            p_hit + down_w * r_out,
        ), axis=0).astype(np.float32)
        # Bright Lime Green (col=3) when locked (err <= 5 cm), else Warm Amber (col=1)
        col_val = 3 if (dist_m is not None and err_m is not None and err_m <= 0.05) else 1
        ec = np.full((4,), col_val, dtype=np.uint8)
        return ea, eb, ec

    def process_frame(
        self,
        raw_l: np.ndarray,
        raw_r: np.ndarray,
        quat_wxyz: Tuple[float, float, float, float],
        force_mesh: bool = False,
    ) -> FrameOutput:
        t0 = time.perf_counter()
        rect_l, rect_r = self.calib.rectify(raw_l, raw_r)
        t1 = time.perf_counter()

        depth_gpu, _ = self.depth_net.compute_depth(rect_l, rect_r)
        depth_np = self.depth_net.depth_to_numpy(depth_gpu)
        if self.crosshair:
            center_dist_m, center_err_m = self._measure_center_depth(depth_np)
        else:
            center_dist_m, center_err_m = None, None
        t2 = time.perf_counter()

        R_wc, t_wc, R_imu_ref = self.tracker.update(rect_l, depth_np, quat_wxyz)
        t3 = time.perf_counter()

        if self.tracker.last_status in ("INIT", "TRACK", "ZUPT", "RECOV", "LOOP"):
            self.tsdf.integrate(depth_gpu, R_wc, t_wc)
            self._last_global_cov = self.tsdf.compute_global_coverage()
            if self.frame_count < 10 or (self.frame_count % 2 == 0) or force_mesh:
                self.global_map.integrate_depth(depth_np, R_wc, t_wc)
        t4 = time.perf_counter()

        # Full 2,560-edge MSH3 budget: reserve 4 edges for crosshair only when enabled
        room_edge_budget = (STEREO_MAX_EDGES - 4) if self.crosshair else STEREO_MAX_EDGES
        if force_mesh or (self.frame_count % self.mesh_every == 0):
            self._last_edges = self.tsdf.extract_msh3_edges(R_wc, t_wc, max_edges=room_edge_budget)
        t5 = time.perf_counter()

        if self.crosshair:
            ch_a, ch_b, ch_c = self._build_center_crosshair(R_wc, t_wc, center_dist_m, center_err_m)
            if len(self._last_edges[0]) > 0:
                edges_a = np.concatenate((self._last_edges[0][:room_edge_budget], ch_a), axis=0)
                edges_b = np.concatenate((self._last_edges[1][:room_edge_budget], ch_b), axis=0)
                edges_col = np.concatenate((self._last_edges[2][:room_edge_budget], ch_c), axis=0)
            else:
                edges_a, edges_b, edges_col = ch_a, ch_b, ch_c
        else:
            edges_a, edges_b, edges_col = self._last_edges

        self.frame_count += 1
        return FrameOutput(
            R_wc=R_wc.copy(),
            t_wc=t_wc.copy(),
            R_imu_ref=R_imu_ref.copy(),
            edges_a=edges_a,
            edges_b=edges_b,
            edges_col=edges_col,
            status=self.tracker.last_status,
            n_inliers=self.tracker.last_n_inliers,
            ms_rect=(t1 - t0) * 1000.0,
            ms_depth=(t2 - t1) * 1000.0,
            ms_track=(t3 - t2) * 1000.0,
            ms_tsdf=(t4 - t3) * 1000.0,
            ms_mesh=(t5 - t4) * 1000.0,
            global_cov_pct=self._last_global_cov[0],
            global_surface_voxels=self._last_global_cov[1],
            center_dist_m=center_dist_m,
            center_err_m=center_err_m,
        )


def pack_msh3(
    out: FrameOutput,
    calib: StereoCalib,
    hud_text: bytes,
    cov_pct: int,
    calib_scale: int = 2,
    max_edges: int = STEREO_MAX_EDGES,
    minimap_corner: int = 0,
) -> bytes:
    """Pack MSH3 binary payload (132 + 14 * ne bytes) compatible with stereo_cam v1.0.0."""
    ea = out.edges_a[:max_edges]
    eb = out.edges_b[:max_edges]
    ec = out.edges_col[:max_edges]
    ne = len(ea)

    s = float(calib_scale)
    fx_f = float(calib.fx * s)
    fy_f = float(calib.fy * s)
    cx_f = float(calib.cx * s)
    cy_f = float(calib.cy * s)

    buf = bytearray(struct.pack(">HBB", ne, int(np.clip(cov_pct, 0, 100)), int(minimap_corner) & 0xFF))
    buf.extend(hud_text[:60].ljust(60, b"\x00"))
    buf.extend(struct.pack(
        "<5f3f9f",
        fx_f, fy_f, cx_f, cy_f, float(calib.baseline_m),
        float(out.t_wc[0]), float(out.t_wc[1]), float(out.t_wc[2]),
        *[float(x) for x in out.R_imu_ref.reshape(-1)],
    ))

    if ne > 0:
        pa_mm = np.clip(np.round(ea * 1000.0), -32000, 32000).astype("<i2")
        pb_mm = np.clip(np.round(eb * 1000.0), -32000, 32000).astype("<i2")
        rec = np.empty(
            ne,
            dtype=np.dtype([("a", "<i2", 3), ("b", "<i2", 3), ("c", "u1"), ("pad", "u1")]),
        )
        rec["a"] = pa_mm
        rec["b"] = pb_mm
        rec["c"] = ec.astype(np.uint8)
        rec["pad"] = 0
        buf.extend(rec.tobytes())
    return bytes(buf)
