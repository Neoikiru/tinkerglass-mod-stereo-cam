#!/usr/bin/env python3
"""
stereo_sfm.py — Stage 2 Global Loop-Closure 3D Room Reconstructor for DJI Goggles 3.

Pipeline:
  1. Pairs L+R stereo frames by hardware fb_ts (<= 5 ms) & drops motion-blurred frames via 100 Hz IMU.
  2. Rectifies L+R images with stereo_calib.json and computes metric stereo depth (meters).
  3. Runs pycolmap SIFT + exhaustive matching (full loop closure!) + global bundle adjustment
     with exact calibrated rectified pinhole intrinsics.
  4. Locks exact metric scale (meters) via median ratio of calibrated stereo depth to SfM sparse depth.
  5. Gravity-levels the world frame using 100 Hz IMU orientations (Kabsch alignment).
  6. Fuses all aligned RGB-D keyframes into an Open3D ScalableTSDFVolume -> smooth colored 3D mesh
     (.ply) + interactive Three.js browser viewer (.html).

Usage:
  ./.venv312/bin/python stereo_sfm.py captures/room_walk_720p --calib stereo_calib.json --out room_walk_sfm
"""

import argparse
import base64
import csv
import json
import math
import os
import shutil
import struct
import sys
import tempfile

import cv2
import numpy as np
import open3d as o3d
import pycolmap


def quat_to_rot(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    n = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if n < 1e-9:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = qw / n, qx / n, qy / n, qz / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def rot_z(angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        q = q0 + alpha * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = math.acos(max(-1.0, min(1.0, dot)))
    s = math.sin(theta)
    return (math.sin((1.0 - alpha) * theta) * q0 + math.sin(alpha * theta) * q1) / s


def load_imu(capture_dir: str):
    ts, qs = [], []
    with open(os.path.join(capture_dir, "imu.csv"), newline="") as f:
        for r in csv.DictReader(f):
            ts.append(int(r["t_us"]))
            qs.append([float(r["qw"]), float(r["qx"]), float(r["qy"]), float(r["qz"])])
    return np.array(ts, dtype=np.int64), np.array(qs, dtype=np.float64)


def query_imu(imu_ts: np.ndarray, imu_q: np.ndarray, t_us: int):
    idx = int(np.searchsorted(imu_ts, t_us))
    if idx <= 0:
        return imu_q[0], 0.0
    if idx >= len(imu_ts):
        return imu_q[-1], 0.0
    t0, t1 = imu_ts[idx - 1], imu_ts[idx]
    a = (t_us - t0) / max(1, (t1 - t0))
    q = slerp(imu_q[idx - 1], imu_q[idx], a)
    i0 = max(0, idx - 3)
    i1 = min(len(imu_ts) - 1, idx + 3)
    dt = (imu_ts[i1] - imu_ts[i0]) / 1e6
    dot = min(1.0, abs(float(np.dot(imu_q[i0], imu_q[i1]))))
    omega = math.degrees(2.0 * math.acos(dot)) / max(1e-3, dt)
    return q, omega


def pair_frames(capture_dir: str, max_skew_us: int = 5000):
    left, right = [], []
    with open(os.path.join(capture_dir, "frames.csv"), newline="") as f:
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
                pairs.append((l_t, l_file, right[j][2], skew))
    return pairs


def load_rgb_or_gray(pgm_path: str, w: int, h: int, gray: np.ndarray) -> np.ndarray:
    stem = os.path.splitext(pgm_path)[0]
    nv12_path = stem + ".nv12"
    if os.path.exists(nv12_path):
        raw = np.fromfile(nv12_path, dtype=np.uint8)
        if raw.size == w * h * 3 // 2:
            return cv2.cvtColor(raw.reshape((h * 3 // 2, w)), cv2.COLOR_YUV2RGB_NV12)
    jpg_path = stem + ".jpg"
    if os.path.exists(jpg_path):
        bgr = cv2.imread(jpg_path, cv2.IMREAD_COLOR)
        if bgr is not None and bgr.shape[0] == h and bgr.shape[1] == w:
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


class NeuralStereoEstimator:
    """FP16 CUDA RAFT-Large stereo disparity estimator with built-in epipolar consistency."""
    def __init__(self, iters: int = 10):
        import torch
        from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
        self.torch = torch
        self.iters = iters
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).to(self.device).eval()

    def compute_disparity(self, rect_l_rgb: np.ndarray, rect_r_rgb: np.ndarray):
        torch = self.torch
        h, w = rect_l_rgb.shape[:2]
        ph = (8 - h % 8) % 8
        pw = (8 - w % 8) % 8
        if ph or pw:
            l_in = cv2.copyMakeBorder(rect_l_rgb, 0, ph, 0, pw, cv2.BORDER_REPLICATE)
            r_in = cv2.copyMakeBorder(rect_r_rgb, 0, ph, 0, pw, cv2.BORDER_REPLICATE)
        else:
            l_in, r_in = rect_l_rgb, rect_r_rgb

        tl = torch.from_numpy(l_in).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32) / 127.5 - 1.0
        tr = torch.from_numpy(r_in).permute(2, 0, 1).unsqueeze(0).to(self.device, dtype=torch.float32) / 127.5 - 1.0
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=(self.device == "cuda"), dtype=torch.float16):
            flow = self.model(tl, tr, num_flow_updates=self.iters)[-1][0]  # (2, H, W)
        flow_np = flow[:, :h, :w].float().cpu().numpy()
        disp = -flow_np[0]               # left->right horizontal shift is negative dx
        epi_err = np.abs(flow_np[1])     # vertical epipolar error (should be ~0 px)
        return disp, epi_err


def load_calib_scaled(calib_path: str, w: int, h: int):
    with open(calib_path) as f:
        c = json.load(f)
    cw, ch = c["image_size"]
    sx, sy = w / cw, h / ch
    K_l = np.array(c["K_left"], dtype=np.float64)
    K_r = np.array(c["K_right"], dtype=np.float64)
    for K in (K_l, K_r):
        K[0, 0] *= sx; K[0, 2] *= sx
        K[1, 1] *= sy; K[1, 2] *= sy
    D_l = np.array(c["D_left"], dtype=np.float64)
    D_r = np.array(c["D_right"], dtype=np.float64)
    R = np.array(c["R"], dtype=np.float64)
    T_m = np.array(c["T_mm"], dtype=np.float64) / 1000.0
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K_l, D_l, K_r, D_r, (w, h), R, T_m, alpha=0.0)
    map1_l, map2_l = cv2.initUndistortRectifyMap(K_l, D_l, R1, P1, (w, h), cv2.CV_32FC1)
    map1_r, map2_r = cv2.initUndistortRectifyMap(K_r, D_r, R2, P2, (w, h), cv2.CV_32FC1)
    fx, fy, cx, cy = float(P1[0, 0]), float(P1[1, 1]), float(P1[0, 2]), float(P1[1, 2])
    return map1_l, map2_l, map1_r, map2_r, Q, float(np.linalg.norm(T_m)), (fx, fy, cx, cy)


def write_mesh_html(path: str, mesh: o3d.geometry.TriangleMesh, traj: np.ndarray, n_reg: int, n_tot: int, scale: float) -> None:
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    tris = np.asarray(mesh.triangles, dtype=np.uint32)
    cols = (np.clip(np.asarray(mesh.vertex_colors), 0.0, 1.0) * 255.0).astype(np.uint8)

    # Decimate lightly if huge so browser loads instantaneously
    if len(tris) > 300000:
        mesh_d = mesh.simplify_quadric_decimation(300000)
        verts = np.asarray(mesh_d.vertices, dtype=np.float32)
        tris = np.asarray(mesh_d.triangles, dtype=np.uint32)
        cols = (np.clip(np.asarray(mesh_d.vertex_colors), 0.0, 1.0) * 255.0).astype(np.uint8)

    v_b64 = base64.b64encode(verts.tobytes()).decode("ascii")
    t_b64 = base64.b64encode(tris.tobytes()).decode("ascii")
    c_b64 = base64.b64encode(cols.tobytes()).decode("ascii")
    traj_json = json.dumps(traj.tolist())

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>DJI Goggles 3 — Global SfM + TSDF Room Mesh ({len(tris):,} tris)</title>
<style>
  body {{ margin:0; overflow:hidden; background:#0d1117; color:#e6edf3; font-family:monospace; }}
  #hud {{ position:fixed; top:12px; left:12px; background:rgba(13,17,23,0.88); padding:10px 14px;
          border:1px solid #30363d; border-radius:8px; font-size:13px; }}
  #hud button {{ margin-top:6px; margin-right:6px; background:#21262d; color:#e6edf3;
                 border:1px solid #30363d; border-radius:4px; padding:4px 8px; cursor:pointer; }}
  #hud button.active {{ background:#238636; border-color:#2ea043; }}
</style>
</head>
<body>
<div id="hud">
  <b>DJI Goggles 3 — Global Loop-Closure TSDF Mesh</b><br>
  Registered: {n_reg}/{n_tot} keyframes | Vertices: {len(verts):,} | Triangles: {len(tris):,}<br>
  Metric scale factor: {scale:.3f} m/sfm-unit<br>
  Drag: orbit | Right-drag: pan | Scroll: zoom<br>
  <button id="bMesh" class="active">Solid Mesh</button>
  <button id="bWire">Wireframe</button>
  <button id="bPts">Points</button>
</div>
<script type="importmap">
{{"imports":{{"three":"https://unpkg.com/three@0.170.0/build/three.module.js",
"three/addons/":"https://unpkg.com/three@0.170.0/examples/jsm/"}}}}
</script>
<script type="module">
import * as THREE from 'three';
import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';

const b64ToBuf = s => Uint8Array.from(atob(s), c => c.charCodeAt(0)).buffer;
const pos = new Float32Array(b64ToBuf("{v_b64}"));
const idx = new Uint32Array(b64ToBuf("{t_b64}"));
const rgb8 = new Uint8Array(b64ToBuf("{c_b64}"));
const col = new Float32Array(rgb8.length);
for (let i = 0; i < rgb8.length; i++) col[i] = rgb8[i] / 255.0;

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0d1117);
const camera = new THREE.PerspectiveCamera(60, innerWidth/innerHeight, 0.05, 50);
camera.position.set(0, 1.2, 2.5);

const renderer = new THREE.WebGLRenderer({{ antialias: true }});
renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;

const geom = new THREE.BufferGeometry();
geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
geom.setAttribute('color', new THREE.BufferAttribute(col, 3));
geom.setIndex(new THREE.BufferAttribute(idx, 1));
geom.computeVertexNormals();

const meshMat = new THREE.MeshBasicMaterial({{ vertexColors: true, side: THREE.DoubleSide }});
const meshObj = new THREE.Mesh(geom, meshMat);
scene.add(meshObj);

const ptsObj = new THREE.Points(geom, new THREE.PointsMaterial({{ size: 0.012, vertexColors: true }}));
ptsObj.visible = false;
scene.add(ptsObj);

const traj = {traj_json};
if (traj.length > 1) {{
  const tpts = traj.map(p => new THREE.Vector3(p[0], p[1], p[2]));
  const tgeom = new THREE.BufferGeometry().setFromPoints(tpts);
  scene.add(new THREE.Line(tgeom, new THREE.LineBasicMaterial({{ color: 0x3fb950 }})));
}}
scene.add(new THREE.GridHelper(8, 16, 0x30363d, 0x1c2128));
scene.add(new THREE.AxesHelper(0.4));

const bMesh = document.getElementById('bMesh');
const bWire = document.getElementById('bWire');
const bPts = document.getElementById('bPts');
function setMode(m) {{
  bMesh.classList.toggle('active', m === 'mesh');
  bWire.classList.toggle('active', m === 'wire');
  bPts.classList.toggle('active', m === 'pts');
  meshObj.visible = (m !== 'pts');
  meshMat.wireframe = (m === 'wire');
  ptsObj.visible = (m === 'pts');
}}
bMesh.onclick = () => setMode('mesh');
bWire.onclick = () => setMode('wire');
bPts.onclick = () => setMode('pts');

window.addEventListener('resize', () => {{
  camera.aspect = innerWidth/innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
}});
(function loop() {{
  requestAnimationFrame(loop);
  controls.update();
  renderer.render(scene, camera);
}})();
</script>
</body>
</html>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)


def write_glb(path: str, mesh: o3d.geometry.TriangleMesh) -> None:
    """Write a glTF 2.0 binary (.glb) mesh with float32 positions, normals, and RGB vertex colors."""
    verts = np.ascontiguousarray(np.asarray(mesh.vertices, dtype=np.float32))
    tris = np.ascontiguousarray(np.asarray(mesh.triangles, dtype=np.uint32))
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    norms = np.ascontiguousarray(np.asarray(mesh.vertex_normals, dtype=np.float32))
    has_col = mesh.has_vertex_colors()
    cols = (
        np.ascontiguousarray(np.clip(np.asarray(mesh.vertex_colors, dtype=np.float32), 0.0, 1.0))
        if has_col
        else None
    )

    buf = bytearray()
    buffer_views = []
    accessors = []

    def add_chunk(arr_bytes, target, comp_type, count, acc_type, vmin=None, vmax=None):
        offset = len(buf)
        buf.extend(arr_bytes)
        while len(buf) % 4:
            buf.append(0)
        bv_idx = len(buffer_views)
        bv = {"buffer": 0, "byteOffset": offset, "byteLength": len(arr_bytes)}
        if target is not None:
            bv["target"] = target
        buffer_views.append(bv)
        acc = {"bufferView": bv_idx, "componentType": comp_type, "count": count, "type": acc_type}
        if vmin is not None:
            acc["min"] = vmin
        if vmax is not None:
            acc["max"] = vmax
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    pos_acc = add_chunk(
        verts.tobytes(), 34962, 5126, len(verts), "VEC3", verts.min(0).tolist(), verts.max(0).tolist()
    )
    nrm_acc = add_chunk(norms.tobytes(), 34962, 5126, len(norms), "VEC3")
    attrs = {"POSITION": pos_acc, "NORMAL": nrm_acc}
    if has_col:
        col_acc = add_chunk(cols.tobytes(), 34962, 5126, len(cols), "VEC3")
        attrs["COLOR_0"] = col_acc
    idx_acc = add_chunk(tris.tobytes(), 34963, 5125, tris.size, "SCALAR")

    gltf = {
        "asset": {"version": "2.0", "generator": "stereo_sfm"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "RoomMesh"}],
        "meshes": [
            {
                "name": "RoomMesh",
                "primitives": [{"attributes": attrs, "indices": idx_acc, "material": 0}],
            }
        ],
        "materials": [
            {
                "name": "VertexColorMaterial",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.9,
                },
                "doubleSided": True,
            }
        ],
        "buffers": [{"byteLength": len(buf)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(buf)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, total_len))
        f.write(struct.pack("<I4s", len(json_bytes), b"JSON"))
        f.write(json_bytes)
        f.write(struct.pack("<I4s", len(buf), b"BIN\x00"))
        f.write(buf)


def export_blender_mesh(
    mesh_cam: o3d.geometry.TriangleMesh,
    out_path: str,
    target_tris: int = 200000,
) -> o3d.geometry.TriangleMesh:
    """Clean, smooth, decimate, convert (+Y down -> Blender Z-up [x, z, -y], floor Z~=0), and export .glb/.obj."""
    mesh = o3d.geometry.TriangleMesh(mesh_cam)
    orig_tris = len(mesh.triangles)
    if orig_tris == 0:
        raise RuntimeError("TSDF mesh is empty; nothing to export for Blender.")

    # 1. Remove tiny floating triangle clusters (< 0.5% of total triangles)
    tri_clusters, cluster_n_tris, _ = mesh.cluster_connected_triangles()
    tri_clusters = np.asarray(tri_clusters)
    cluster_n_tris = np.asarray(cluster_n_tris)
    min_tris = max(1, int(orig_tris * 0.005))
    keep_mask = cluster_n_tris[tri_clusters] >= min_tris
    if not np.any(keep_mask):
        largest = int(np.argmax(cluster_n_tris))
        keep_mask = tri_clusters == largest
    dropped_tris = int(np.sum(~keep_mask))
    if dropped_tris > 0:
        mesh.remove_triangles_by_mask(~keep_mask)
        mesh.remove_unreferenced_vertices()

    # 2. Gentle Taubin smoothing (preserves volume & corners without shrinking)
    mesh = mesh.filter_smooth_taubin(number_of_iterations=3)

    # 3. Clean quadric decimation if above target triangle budget
    if target_tris > 0 and len(mesh.triangles) > target_tris:
        mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=target_tris)

    # 4. Convert camera +Y-down -> Blender Z-up metric coordinates [x, z, -y] (det=+1) & floor at Z ~= 0
    T_blender = np.eye(4, dtype=np.float64)
    T_blender[:3, :3] = np.array([
        [1.0,  0.0,  0.0],
        [0.0,  0.0,  1.0],
        [0.0, -1.0,  0.0],
    ], dtype=np.float64)
    mesh.transform(T_blender)

    verts = np.asarray(mesh.vertices)
    if len(verts) > 0:
        z_floor = float(np.percentile(verts[:, 2], 1.0))
        mesh.translate(np.array([0.0, 0.0, -z_floor], dtype=np.float64))

    mesh.compute_vertex_normals()

    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    ext = os.path.splitext(out_path)[1].lower()
    if ext == ".glb":
        write_glb(out_path, mesh)
    else:
        o3d.io.write_triangle_mesh(out_path, mesh, write_vertex_colors=True, write_vertex_normals=True)

    bb_min = mesh.get_min_bound()
    bb_max = mesh.get_max_bound()
    extents = bb_max - bb_min
    print(
        f"      Exported Blender 1:1 metric mesh -> {out_path} "
        f"({len(mesh.vertices):,} verts, {len(mesh.triangles):,} tris, dropped {dropped_tris:,} floater tris; "
        f"Z-up bbox: {extents[0]:.2f} x {extents[1]:.2f} x {extents[2]:.2f} m, Z=[{bb_min[2]:.2f}, {bb_max[2]:.2f}])"
    )
    return mesh


def main():
    ap = argparse.ArgumentParser(description="Global Loop-Closure SfM + Open3D TSDF Room Scanner")
    ap.add_argument("capture_dir", help="Capture folder from stereo_recv.py")
    ap.add_argument("--calib", default="stereo_calib.json", help="Stereo calibration JSON")
    ap.add_argument("--out", default="room_sfm", help="Output prefix (<out>_mesh.ply, <out>.html)")
    ap.add_argument("--max-deg-s", type=float, default=55.0, help="Skip motion-blurred frames faster than this deg/s")
    ap.add_argument("--z-min", type=float, default=0.35, help="Min stereo depth in meters")
    ap.add_argument("--z-max", type=float, default=4.5, help="Max stereo depth in meters")
    ap.add_argument("--voxel", type=float, default=0.015, help="TSDF voxel size in meters (default: 0.015 = 1.5 cm)")
    ap.add_argument("--neural", action="store_true", help="Use GPU FP16 RAFT-Large neural stereo depth (requires CUDA)")
    ap.add_argument("--epi-max", type=float, default=2.0, help="Max vertical epipolar error in px for --neural (default: 2.0)")
    ap.add_argument("--wide", action="store_true", help="Crop active 928x720 / 464x360 (realview_wide) region (auto-detected if omitted)")
    ap.add_argument("--export-colmap", help="Export metric gravity-leveled COLMAP dataset (images/ + sparse/0/) to this directory")
    ap.add_argument("--both-eyes", action="store_true", help="Include rectified Right eye images in --export-colmap (2x views + stereo parallax)")
    ap.add_argument("--sequential", action="store_true", help="Use fast sequential+quadratic matching (3-5x faster on 500+ frames)")
    ap.add_argument("--stride", type=int, default=1, help="Keep every Nth stereo pair (e.g. --stride 4 for 15-20fps scans)")
    ap.add_argument("--sharp-keep", type=float, default=0.75, help="Fraction of sharpest frames to keep per 20-frame chunk via Laplacian variance (default: 0.75; 1.0 disables)")
    ap.add_argument("--match-exposure", action="store_true", help="Gently normalize global luma/gain of exported images toward dataset median (clamped 0.75..1.35)")
    ap.add_argument("--export-blender", help="Export cleaned, Z-up 1:1 metric Blender mesh (.glb or .obj) with floor at Z~=0")
    ap.add_argument("--blender-tris", type=int, default=200000, help="Target triangle count for --export-blender decimation (default: 200000)")
    ap.add_argument("--skip-tsdf", action="store_true", help="Skip Open3D TSDF mesh PLY/HTML (fast COLMAP export; TSDF still runs if --export-blender is set)")
    args = ap.parse_args()

    imu_ts, imu_q = load_imu(args.capture_dir)
    pairs = pair_frames(args.capture_dir)
    if args.stride > 1:
        pairs = pairs[::args.stride]
    if not pairs:
        sys.exit(f"error: no synced L/R pairs in {args.capture_dir}")

    sample = cv2.imread(pairs[0][1], cv2.IMREAD_GRAYSCALE)
    raw_h, raw_w = sample.shape[:2]
    # Auto-detect realview_wide from calibration image_size (928x720) if --wide wasn't passed
    with open(args.calib) as _cf:
        _csize = json.load(_cf).get("image_size", [1280, 720])
    if not args.wide and _csize[0] == 928:
        print("      Calibration is realview_wide (928x720) -> enabling --wide crop automatically.")
        args.wide = True
    crop_w = ((raw_w * 928) // 1280) if args.wide else raw_w
    w, h = crop_w, raw_h
    map1_l, map2_l, map1_r, map2_r, Q, baseline_m, (fx, fy, cx, cy) = load_calib_scaled(args.calib, w, h)
    print(f"[1/5] Preparing {len(pairs)} pairs ({w}x{h}), baseline={baseline_m*1000:.2f} mm, fx={fx:.1f}")

    num_disp = 16 * (12 if w >= 1000 else 8)
    neural = None
    sgbm = None
    if args.neural:
        neural = NeuralStereoEstimator(iters=10)
        print(f"      Using GPU neural stereo depth (RAFT-Large FP16 on {neural.device}, max epipolar err {args.epi_max} px)")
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

    work = tempfile.mkdtemp(prefix="g3_sfm_")
    img_dir = os.path.join(work, "images")
    os.makedirs(img_dir, exist_ok=True)
    db_path = os.path.join(work, "database.db")
    sfm_dir = os.path.join(work, "sparse")
    os.makedirs(sfm_dir, exist_ok=True)

    P_imu_to_cam = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=np.float64)
    R_imu_ref = None

    # Pass 1: IMU omega filter + rectify left image to measure Laplacian variance sharpness
    candidates = []
    skipped_imu = 0
    for idx, (t_us, lf, rf, skew) in enumerate(pairs):
        q, omega = query_imu(imu_ts, imu_q, t_us)
        if omega > args.max_deg_s and len(candidates) > 0:
            skipped_imu += 1
            continue
        img_l = cv2.imread(lf, cv2.IMREAD_GRAYSCALE)
        img_r = cv2.imread(rf, cv2.IMREAD_GRAYSCALE)
        if img_l is None or img_r is None:
            continue
        if args.wide:
            img_l_c = img_l[:, :w]
        else:
            img_l_c = img_l
        rect_l = cv2.remap(img_l_c, map1_l, map2_l, cv2.INTER_LINEAR)
        sharpness = float(cv2.Laplacian(rect_l, cv2.CV_64F).var())
        candidates.append((idx, t_us, lf, rf, q, sharpness))

    if not candidates:
        shutil.rmtree(work, ignore_errors=True)
        sys.exit("error: no valid stereo frames remained after IMU filtering")

    # Per 20-frame chunk sharpness filtering so no part of the room loses coverage
    sharp_keep = max(0.05, min(1.0, float(args.sharp_keep)))
    sharp_before = float(np.median([c[5] for c in candidates]))
    dropped_blur = 0
    if sharp_keep < 1.0 and len(candidates) >= 4:
        kept_candidates = []
        chunk_size = 20
        for start in range(0, len(candidates), chunk_size):
            chunk = candidates[start : start + chunk_size]
            k = max(1, int(round(len(chunk) * sharp_keep)))
            top_indices = set(
                sorted(range(len(chunk)), key=lambda i: chunk[i][5], reverse=True)[:k]
            )
            for i, item in enumerate(chunk):
                if i in top_indices:
                    kept_candidates.append(item)
                else:
                    dropped_blur += 1
        candidates = kept_candidates
    sharp_after = float(np.median([c[5] for c in candidates]))
    print(
        f"      Sharpness filter (--sharp-keep {sharp_keep:.2f}): dropped {dropped_blur} blurry frames "
        f"(median Laplacian var {sharp_before:.1f} -> {sharp_after:.1f}; IMU skipped {skipped_imu})."
    )

    # Pass 2: Compute stereo depth & collect RGB images for sharp keyframes
    kf_data = {}  # filename -> (rect_rgb, depth_m, R_wc_imu, rect_r_rgb)
    for idx, t_us, lf, rf, q, _sharp in candidates:
        img_l = cv2.imread(lf, cv2.IMREAD_GRAYSCALE)
        img_r = cv2.imread(rf, cv2.IMREAD_GRAYSCALE)
        if img_l is None or img_r is None:
            continue
        rgb_l = load_rgb_or_gray(lf, raw_w, raw_h, img_l)
        if args.wide:
            img_l = img_l[:, :w]
            img_r = img_r[:, :w]
            rgb_l = rgb_l[:, :w]
        rect_l = cv2.remap(img_l, map1_l, map2_l, cv2.INTER_LINEAR)
        rect_r = cv2.remap(img_r, map1_r, map2_r, cv2.INTER_LINEAR)
        rect_rgb = cv2.remap(rgb_l, map1_l, map2_l, cv2.INTER_LINEAR)

        rect_r_rgb = None
        if neural is not None or args.both_eyes:
            rgb_r = load_rgb_or_gray(rf, raw_w, raw_h, cv2.imread(rf, cv2.IMREAD_GRAYSCALE))
            if args.wide:
                rgb_r = rgb_r[:, :w]
            rect_r_rgb = cv2.remap(rgb_r, map1_r, map2_r, cv2.INTER_LINEAR)

        if neural is not None:
            disp, epi_err = neural.compute_disparity(rect_rgb, rect_r_rgb)
            xyz = cv2.reprojectImageTo3D(disp.astype(np.float32), Q)
            z = xyz[:, :, 2].astype(np.float32)
            valid = (disp > 1.5) & (epi_err <= args.epi_max) & np.isfinite(z) & (z >= args.z_min) & (z <= args.z_max)
            # Filter out left occlusion border dynamically (x < disp)
            xs = np.arange(w, dtype=np.float32)[None, :]
            valid &= (xs > disp + 4.0)
        else:
            disp_raw = sgbm.compute(rect_l, rect_r).astype(np.float32) / 16.0
            disp = cv2.medianBlur(disp_raw, 5)
            xyz = cv2.reprojectImageTo3D(disp, Q)
            z = xyz[:, :, 2].astype(np.float32)
            valid = (disp_raw > 2.0) & (disp > 2.0) & np.isfinite(z) & (z >= args.z_min) & (z <= args.z_max)
            valid[:, :num_disp] = False
        depth_m = np.where(valid, z, 0.0).astype(np.float32)

        R_imu = quat_to_rot(q[0], q[1], q[2], q[3])
        if R_imu_ref is None:
            yaw0 = math.atan2(R_imu[1, 0], R_imu[0, 0])
            R_imu_ref = rot_z(-yaw0)
        R_wc_imu = P_imu_to_cam @ (R_imu_ref @ R_imu) @ P_imu_to_cam.T

        name = f"kf_{idx:04d}.jpg"
        kf_data[name] = (rect_rgb, depth_m, R_wc_imu, rect_r_rgb)

    # Optional global exposure normalization toward dataset median luma (clamped gain 0.75..1.35)
    if args.match_exposure and kf_data:
        lumas = [
            float(cv2.cvtColor(v[0], cv2.COLOR_RGB2GRAY).mean())
            for v in kf_data.values()
        ]
        target_luma = float(np.median(lumas))
        gains_applied = []
        for name in list(kf_data.keys()):
            rect_rgb, depth_m, R_wc_imu, rect_r_rgb = kf_data[name]
            luma_l = float(cv2.cvtColor(rect_rgb, cv2.COLOR_RGB2GRAY).mean())
            gain_l = float(np.clip(target_luma / max(1.0, luma_l), 0.75, 1.35))
            gains_applied.append(gain_l)
            rect_rgb = np.clip(rect_rgb.astype(np.float32) * gain_l, 0.0, 255.0).astype(np.uint8)
            if rect_r_rgb is not None:
                luma_r = float(cv2.cvtColor(rect_r_rgb, cv2.COLOR_RGB2GRAY).mean())
                gain_r = float(np.clip(target_luma / max(1.0, luma_r), 0.75, 1.35))
                rect_r_rgb = np.clip(rect_r_rgb.astype(np.float32) * gain_r, 0.0, 255.0).astype(np.uint8)
            kf_data[name] = (rect_rgb, depth_m, R_wc_imu, rect_r_rgb)
        print(
            f"      Matched exposure (--match-exposure): target median luma={target_luma:.1f}, "
            f"gain range=[{min(gains_applied):.2f}, {max(gains_applied):.2f}]."
        )

    for name, (rect_rgb, _depth_m, _R_wc_imu, _rect_r_rgb) in kf_data.items():
        cv2.imwrite(os.path.join(img_dir, name), cv2.cvtColor(rect_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])

    print(f"      Prepared {len(kf_data)} sharp keyframes (IMU skipped {skipped_imu}, blur dropped {dropped_blur}).")

    # [2/5] pycolmap SIFT + Exhaustive Matching (full loop closure!) + Incremental SfM
    print("[2/5] Running pycolmap SIFT feature extraction (fixed calibrated PINHOLE intrinsics)...")
    reader_opts = pycolmap.ImageReaderOptions()
    reader_opts.camera_model = "PINHOLE"
    reader_opts.camera_params = f"{fx},{fy},{cx},{cy}"
    pycolmap.extract_features(db_path, img_dir, camera_mode=pycolmap.CameraMode.SINGLE, reader_options=reader_opts)

    if args.sequential:
        print("[3/5] Running fast sequential+quadratic matching (overlap=25)...")
        seq_opts = pycolmap.SequentialPairingOptions()
        seq_opts.overlap = 25
        seq_opts.quadratic_overlap = True
        pycolmap.match_sequential(db_path, pairing_options=seq_opts)
    else:
        print("[3/5] Running exhaustive matching (finding all loop closures across the room)...")
        pycolmap.match_exhaustive(db_path)

    print("[4/5] Running global bundle adjustment & incremental mapping...")
    pipe_opts = pycolmap.IncrementalPipelineOptions()
    pipe_opts.ba_refine_focal_length = False
    pipe_opts.ba_refine_principal_point = False
    pipe_opts.ba_refine_extra_params = False
    maps = pycolmap.incremental_mapping(db_path, img_dir, sfm_dir, options=pipe_opts)
    if not maps:
        shutil.rmtree(work, ignore_errors=True)
        sys.exit("error: pycolmap could not register a 3D model (not enough visual overlap)")

    # Pick the largest registered reconstruction
    recon = max(maps.values(), key=lambda m: len(m.images))
    n_reg = len(recon.images)
    print(f"      Registered {n_reg}/{len(kf_data)} keyframes, {len(recon.points3D):,} sparse 3D points (mean reproj err = {recon.compute_mean_reprojection_error():.2f} px).")

    # Extract metric scale by comparing SfM sparse depth to calibrated stereo depth
    ratios = []
    R_sfm_list, R_imu_list = [], []
    poses_sfm = {}  # name -> (R_cw, t_cw)
    for img_id, img in recon.images.items():
        if not img.has_pose:
            continue
        name = img.name
        if name not in kf_data:
            continue
        _, depth_m, R_wc_imu, _ = kf_data[name]
        cfw = img.cam_from_world()
        R_cw = np.array(cfw.rotation.matrix(), dtype=np.float64)
        t_cw = np.array(cfw.translation, dtype=np.float64)
        poses_sfm[name] = (R_cw, t_cw)
        R_sfm_list.append(R_cw.T)  # R_wc in SfM world
        R_imu_list.append(R_wc_imu)

        for p2d in img.points2D:
            if not p2d.has_point3D():
                continue
            p3d = recon.points3D[p2d.point3D_id].xyz
            pc = R_cw @ p3d + t_cw
            if pc[2] <= 0.05:
                continue
            u, v = int(round(p2d.xy[0])), int(round(p2d.xy[1]))
            if 0 <= u < w and 0 <= v < h:
                zs = float(depth_m[v, u])
                if zs > args.z_min:
                    ratios.append(zs / float(pc[2]))

    if len(ratios) < 20:
        shutil.rmtree(work, ignore_errors=True)
        sys.exit("error: too few stereo-to-SfM depth correspondences to lock metric scale")

    scale = float(np.median(ratios))
    print(f"      Locked metric scale: {scale:.4f} m/sfm-unit (from {len(ratios):,} stereo depth correspondences).")

    # Gravity-level SfM world -> IMU gravity-leveled world via Kabsch SVD: R_align @ R_wc_sfm ~= R_wc_imu
    H = np.zeros((3, 3), dtype=np.float64)
    for R_s, R_i in zip(R_sfm_list, R_imu_list):
        H += R_i @ R_s.T
    U, _, Vt = np.linalg.svd(H)
    R_align = U @ Vt
    if np.linalg.det(R_align) < 0:
        U[:, -1] *= -1
        R_align = U @ Vt

    # Optional: export metric, gravity-leveled COLMAP dataset for 3D Gaussian Splatting (Brush / gsplat / Nerfstudio)
    if args.export_colmap:
        exp_dir = args.export_colmap
        exp_imgs = os.path.join(exp_dir, "images")
        exp_sparse = os.path.join(exp_dir, "sparse", "0")
        if os.path.exists(exp_dir):
            shutil.rmtree(exp_dir)
        os.makedirs(exp_sparse, exist_ok=True)
        shutil.copytree(img_dir, exp_imgs)
        # Apply metric scale + gravity-leveling Sim3 transform directly to COLMAP reconstruction!
        sim3 = pycolmap.Sim3d(scale, pycolmap.Rotation3d(R_align), np.zeros(3, dtype=np.float64))
        recon.transform(sim3)

        added_r = 0
        if args.both_eyes:
            # Add exact metric rectified Right-eye views (same R_cw, t_cw_r = t_cw - [baseline_m, 0, 0])
            next_id = max(recon.images.keys()) + 1
            next_frame_id = (max(recon.frames.keys()) + 1) if hasattr(recon, "frames") and len(recon.frames) > 0 else next_id
            cam_id = next(iter(recon.cameras.keys()))
            orig_imgs = list(recon.images.values())
            for img in orig_imgs:
                if not img.has_pose or img.name not in kf_data:
                    continue
                rect_r_rgb = kf_data[img.name][3]
                if rect_r_rgb is None:
                    continue
                r_name = os.path.splitext(img.name)[0] + "_r.jpg"
                cv2.imwrite(os.path.join(exp_imgs, r_name), cv2.cvtColor(rect_r_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
                cfw = img.cam_from_world()
                R_cw = np.array(cfw.rotation.matrix(), dtype=np.float64)
                t_cw_r = np.array(cfw.translation, dtype=np.float64) - np.array([baseline_m, 0.0, 0.0], dtype=np.float64)
                r_pose = pycolmap.Rigid3d(pycolmap.Rotation3d(R_cw), t_cw_r)
                r_img = pycolmap.Image(image_id=next_id, name=r_name, camera_id=cam_id)
                if hasattr(recon, "add_frame"):
                    fr = pycolmap.Frame()
                    fr.frame_id = next_frame_id
                    fr.rig_id = img.frame.rig_id
                    fr.rig_from_world = r_pose
                    fr.add_data_id(r_img.data_id)
                    r_img.frame_id = next_frame_id
                    recon.add_frame(fr)
                    recon.add_image(r_img)
                    next_frame_id += 1
                else:
                    r_img.cam_from_world = r_pose
                    recon.add_image(r_img)
                next_id += 1
                added_r += 1

        recon.write(exp_sparse)
        print(f"      Exported metric gravity-leveled COLMAP dataset -> {exp_dir} ({n_reg + added_r} images [{n_reg} L + {added_r} R], {len(recon.points3D):,} pts)")

    if args.skip_tsdf and not args.export_blender:
        shutil.rmtree(work, ignore_errors=True)
        return

    # [5/5] Open3D UniformTSDFVolume integration (centered on trajectory; avoids ScalableTSDFVolume 0.20 bug)
    t_wcs = []
    for name in sorted(poses_sfm.keys()):
        R_cw, t_cw = poses_sfm[name]
        t_wcs.append(R_align @ (-R_cw.T @ t_cw * scale))
    origin = np.mean(t_wcs, axis=0) - np.array([4.0, 4.0, 4.0], dtype=np.float64)
    vol_len = 8.0
    vol_res = min(512, max(128, int(round(vol_len / args.voxel))))
    print(f"[5/5] Integrating {len(poses_sfm)} globally-aligned RGB-D keyframes into Open3D TSDF ({vol_len/vol_res*1000:.1f} mm voxels, {vol_res}^3)...")
    volume = o3d.pipelines.integration.UniformTSDFVolume(
        length=vol_len,
        resolution=vol_res,
        sdf_trunc=max(0.06, args.voxel * 4.0),
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        origin=origin,
    )
    intr = o3d.camera.PinholeCameraIntrinsic(w, h, fx, fy, cx, cy)
    R_cam_to_gl = np.diag([1.0, -1.0, -1.0])

    traj_gl = []
    for name in sorted(poses_sfm.keys()):
        rect_rgb, depth_m, _, _ = kf_data[name]
        R_cw, t_cw = poses_sfm[name]
        # Camera-to-world in metric gravity-leveled OpenCV frame
        R_wc = R_align @ R_cw.T
        t_wc = R_align @ (-R_cw.T @ t_cw * scale)

        T_wc = np.eye(4, dtype=np.float64)
        T_wc[:3, :3] = R_wc
        T_wc[:3, 3] = t_wc
        T_cw = np.linalg.inv(T_wc)

        o3d_rgb = o3d.geometry.Image(np.ascontiguousarray(rect_rgb))
        o3d_dep = o3d.geometry.Image(np.ascontiguousarray((depth_m * 1000.0).clip(0, 65535).astype(np.uint16)))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d_rgb, o3d_dep, depth_scale=1000.0, depth_trunc=args.z_max, convert_rgb_to_intensity=False
        )
        volume.integrate(rgbd, intr, T_cw)
        traj_gl.append(R_cam_to_gl @ t_wc)

    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()

    if args.export_blender:
        export_blender_mesh(mesh, args.export_blender, target_tris=args.blender_tris)

    if not args.skip_tsdf:
        # Transform mesh vertices into Three.js upright frame (+X right, +Y up, -Z fwd)
        T_gl = np.eye(4, dtype=np.float64)
        T_gl[:3, :3] = R_cam_to_gl
        mesh.transform(T_gl)

        mesh_path = args.out + "_mesh.ply"
        html_path = args.out + ".html"
        o3d.io.write_triangle_mesh(mesh_path, mesh)
        write_mesh_html(html_path, mesh, np.array(traj_gl, dtype=np.float32), n_reg, len(kf_data), scale)
        print(f"Done! Extracted {len(mesh.vertices):,} vertices / {len(mesh.triangles):,} triangles.")
        print(f"  Mesh PLY: {mesh_path}")
        print(f"  Viewer:   {html_path}  (open in browser!)")

    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
