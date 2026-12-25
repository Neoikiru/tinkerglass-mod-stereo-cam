"""Clean-room stereo calibration, rectification, and CAM2 raw-eye projection."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


P_IMU_TO_CAM = np.array(
    [[0.0, 1.0, 0.0],
     [0.0, 0.0, 1.0],
     [1.0, 0.0, 0.0]],
    dtype=np.float64,
)


def quat_to_R(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    """Convert unit quaternion (w, x, y, z) to 3x3 rotation matrix."""
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = qw / n, qx / n, qy / n, qz / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def make_gravity_aligned_ref(R_imu0: np.ndarray) -> np.ndarray:
    """Build R_imu_ref as a pure yaw rotation around IMU +Z (gravity) so that
    world +Y = down is strictly gravity-aligned and initial camera forward faces +Z."""
    # Camera +Z (forward) in IMU body frame is P.T @ [0,0,1] = [1,0,0].
    # In IMU world frame, initial camera forward is R_imu0 @ [1, 0, 0].
    fwd_imu = R_imu0 @ np.array([1.0, 0.0, 0.0], dtype=np.float64)
    yaw0 = math.atan2(fwd_imu[1], fwd_imu[0])
    c, s = math.cos(-yaw0), math.sin(-yaw0)
    return np.array([
        [c, -s, 0.0],
        [s,  c, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def rot_z_imu(dyaw: float) -> np.ndarray:
    c, s = math.cos(dyaw), math.sin(dyaw)
    return np.array([
        [c, -s, 0.0],
        [s,  c, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)


def imu_to_R_wc(R_imu: np.ndarray, R_imu_ref: np.ndarray) -> np.ndarray:
    """World-from-rectified-left-camera rotation matrix R_wc."""
    return P_IMU_TO_CAM @ (R_imu_ref @ R_imu) @ P_IMU_TO_CAM.T


@dataclass
class Cam2Eye:
    fx: float
    fy: float
    cx: float
    cy: float
    R: np.ndarray  # (3, 3) R_raw_from_rect_left
    t: np.ndarray  # (3,)   t_raw_from_rect_left in meters


@dataclass
class StereoCalib:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    baseline_m: float
    K_rect: np.ndarray
    map_lx: np.ndarray
    map_ly: np.ndarray
    map_rx: np.ndarray
    map_ry: np.ndarray
    cam2_left: Cam2Eye
    cam2_right: Cam2Eye
    D_left: np.ndarray
    D_right: np.ndarray

    def rectify(self, img_l: np.ndarray, img_r: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Crop active wide region (464x360) and stereo-rectify."""
        if img_l.shape[1] != self.width or img_l.shape[0] != self.height:
            # Handle 1280x720 (720p) or 640x360 (scale=2)
            if img_l.shape[0] == self.height * 2:
                img_l = cv2.resize(img_l[:, :self.width * 2], (self.width, self.height), interpolation=cv2.INTER_AREA)
                img_r = cv2.resize(img_r[:, :self.width * 2], (self.width, self.height), interpolation=cv2.INTER_AREA)
            else:
                img_l = img_l[:self.height, :self.width]
                img_r = img_r[:self.height, :self.width]
        rl = cv2.remap(img_l, self.map_lx, self.map_ly, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        rr = cv2.remap(img_r, self.map_rx, self.map_ry, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return rl, rr

    def project_world_to_raw_eye(
        self,
        pts_w: np.ndarray,
        R_wc: np.ndarray,
        t_wc: np.ndarray,
        eye: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact goggles CAM2 pinhole projection of world points (N,3) onto raw eye (0=L, 1=R).
        Returns (u, v, z_eye) in scale=2 (464x360 / 640x360) pixel coordinates."""
        c2 = self.cam2_left if eye == 0 else self.cam2_right
        # World -> rectified left camera
        p_rect = (pts_w - t_wc[None, :]) @ R_wc  # (N, 3) since R_cw = R_wc.T
        # Rectified left camera -> raw eye
        p_eye = p_rect @ c2.R.T + c2.t[None, :]
        z = p_eye[:, 2]
        z_safe = np.where(z > 1e-4, z, 1e-4)
        u = c2.fx * (p_eye[:, 0] / z_safe) + c2.cx
        v = c2.fy * (p_eye[:, 1] / z_safe) + c2.cy
        return u, v, z


def load_stereo_calib(calib_path: str | Path, scale: int = 2) -> StereoCalib:
    """Load stereo_calib_wide.json and scale intrinsics to target resolution (scale=2 -> 464x360)."""
    with open(calib_path, "r") as f:
        d = json.load(f)

    s = 1.0 / float(scale)
    w = int(round(d["image_size"][0] * s))
    h = int(round(d["image_size"][1] * s))

    def scale_K(K_in):
        K = np.array(K_in, dtype=np.float64)
        K[0, 0] *= s
        K[1, 1] *= s
        K[0, 2] *= s
        K[1, 2] *= s
        return K

    K_l = scale_K(d["K_left"])
    K_r = scale_K(d["K_right"])
    D_l = np.array(d["D_left"], dtype=np.float64)
    D_r = np.array(d["D_right"], dtype=np.float64)
    R_lr = np.array(d["R"], dtype=np.float64)         # R_right_from_left
    T_lr_m = np.array(d["T_mm"], dtype=np.float64).reshape(3) / 1000.0
    R1 = np.array(d["R1"], dtype=np.float64)          # R_rectL_from_rawL
    R2 = np.array(d["R2"], dtype=np.float64)          # R_rectR_from_rawR
    P1 = np.array(d["P1"], dtype=np.float64)
    P2 = np.array(d["P2"], dtype=np.float64)
    P1[:2, :] *= s
    P2[:2, :] *= s

    K_rect = P1[:3, :3].copy()
    baseline_m = float(d["baseline_mm"]) / 1000.0

    map_lx, map_ly = cv2.initUndistortRectifyMap(K_l, D_l, R1, P1, (w, h), cv2.CV_32FC1)
    map_rx, map_ry = cv2.initUndistortRectifyMap(K_r, D_r, R2, P2, (w, h), cv2.CV_32FC1)

    # CAM2 transforms: rectified left -> raw left, and rectified left -> raw right
    # Since p_rectL = R1 @ p_rawL  ==>  p_rawL = R1.T @ p_rectL
    R_rawL_from_rectL = R1.T
    t_rawL_from_rectL = np.zeros(3, dtype=np.float64)

    # Since p_rawR = R_lr @ p_rawL + T_lr_m = (R_lr @ R1.T) @ p_rectL + T_lr_m
    R_rawR_from_rectL = R_lr @ R1.T
    t_rawR_from_rectL = T_lr_m.copy()

    cam2_l = Cam2Eye(
        fx=float(K_l[0, 0]), fy=float(K_l[1, 1]),
        cx=float(K_l[0, 2]), cy=float(K_l[1, 2]),
        R=R_rawL_from_rectL, t=t_rawL_from_rectL,
    )
    cam2_r = Cam2Eye(
        fx=float(K_r[0, 0]), fy=float(K_r[1, 1]),
        cx=float(K_r[0, 2]), cy=float(K_r[1, 2]),
        R=R_rawR_from_rectL, t=t_rawR_from_rectL,
    )

    return StereoCalib(
        width=w, height=h,
        fx=float(K_rect[0, 0]), fy=float(K_rect[1, 1]),
        cx=float(K_rect[0, 2]), cy=float(K_rect[1, 2]),
        baseline_m=baseline_m,
        K_rect=K_rect,
        map_lx=map_lx, map_ly=map_ly,
        map_rx=map_rx, map_ry=map_ry,
        cam2_left=cam2_l, cam2_right=cam2_r,
        D_left=D_l, D_right=D_r,
    )
