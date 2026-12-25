#!/usr/bin/env python3
"""
stereo_live.py — Real-Time GPU Stereo Scanner + Wireless In-Goggles 3D AR HUD
for DJI Goggles 3 (stereo_cam v1.0.0).

Uses cleanroom_v2 (GPU TSDF + Constrained Elastic Surface Nets + Known-Rotation
3-DoF Stereo-Inertial VIO + Continuous 4-DoF ORB Loop Closure) for 100% all-quad
AR wireframe generation, plus CAM2 calibrated raw per-eye stereo projection,
MSH3 streaming (up to 2,560 edges; 2,556 room + 4 crosshair when crosshair is on),
dedicated 1 Hz MMAP progressive global minimap, per-frame 16-byte MPOS arrow,
and live Hz HUD.

Usage:
  python3 stereo_live.py <goggles-ip> \
      --calib stereo_calib_wide.json --goggles-hud --save captures/room_ar
"""

import argparse
from collections import deque
import csv
import http.server
import json
import os
import signal
import socket
import socketserver
import struct
import sys
import threading
import time

import cv2
import numpy as np

_CLEANROOM_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cleanroom_v2")
if _CLEANROOM_DIR not in sys.path:
    sys.path.insert(0, _CLEANROOM_DIR)

from calib import load_stereo_calib
from engine import (
    CleanRoomEngine,
    MINIMAP_CORNER_MAP,
    MINIMAP_CORNER_NAMES,
    pack_msh3,
    render_minimap_2d_overlay,
)

WIRE_VERSION = 1
FLAG_LUMA_ONLY = 1
FLAG_JPEG = 2
FLAG_CFG_MODE = 4
FLAG_CROSSHAIR = 1 << 11  # INFO flags bit 11: 1 = crosshair ON, 0 = OFF (stereo_cam v1.0.0)
FMT_Y8 = 1
FMT_NV12 = 2
FMT_JPEG = 3

_EDGE_PALETTE_BGR = (
    (255, 215, 50),   # 0: Quest Cyan
    (40, 165, 255),   # 1: Warm Amber
    (255, 50, 255),   # 2: Bright Magenta ("You Are Here" arrow)
    (60, 255, 80),    # 3: Bright Lime Green (locked crosshair)
    (245, 245, 245),  # 4: Crisp White
)


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("connection closed")
        buf.extend(chunk)
    return bytes(buf)


def send_record(sock: socket.socket, tag: bytes, body: bytes = b"") -> None:
    sock.sendall(struct.pack(">I", 4 + len(body)) + tag + body)


def build_cam2_payload(calib_path: str) -> bytes:
    """Build exact 128-byte CAM2 calibrated raw per-eye stereo projection payload."""
    with open(calib_path, "r") as cf:
        cd = json.load(cf)
    K1 = np.asarray(cd["K_left"], dtype=np.float64)
    K2 = np.asarray(cd["K_right"], dtype=np.float64)
    R_lr = np.asarray(cd["R"], dtype=np.float64)
    T_m = np.asarray(cd["T_mm"], dtype=np.float64).reshape(3) / 1000.0
    R1_T = np.asarray(cd["R1"], dtype=np.float64).T
    R_r = R_lr @ R1_T
    cam2_vals = [
        float(K1[0, 0]), float(K1[1, 1]), float(K1[0, 2]), float(K1[1, 2]),
        *[float(x) for x in R1_T.reshape(-1)], 0.0, 0.0, 0.0,
        float(K2[0, 0]), float(K2[1, 1]), float(K2[0, 2]), float(K2[1, 2]),
        *[float(x) for x in R_r.reshape(-1)], float(T_m[0]), float(T_m[1]), float(T_m[2]),
    ]
    return struct.pack("<32f", *cam2_vals)


class LiveState:
    def __init__(self):
        self.lock = threading.Lock()
        self.pair_event = threading.Event()
        self.stop = False
        self.latest_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.pending_eye = {}
        self.latest_pair = None
        self.pair_count = 0
        self.hud_jpg = None


def start_mjpeg_server(state: LiveState, port: int):
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while not state.stop:
                        with state.lock:
                            jpg = state.hud_jpg
                        if jpg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                        time.sleep(0.05)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            html = (
                b"<!doctype html><html><body style='margin:0;background:#0d1117;color:#e6edf3;font-family:monospace'>"
                b"<img src='/stream' style='width:100vw;height:100vh;object-fit:contain'></body></html>"
            )
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)

    class ThreadedTCP(socketserver.ThreadingMixIn, socketserver.TCPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = ThreadedTCP(("127.0.0.1", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def receiver_thread(state: LiveState, sock: socket.socket, save_dir: str | None):
    imu_f = frm_f = None
    imu_csv = frm_csv = None
    if save_dir:
        os.makedirs(os.path.join(save_dir, "cam0"), exist_ok=True)
        os.makedirs(os.path.join(save_dir, "cam1"), exist_ok=True)
        imu_f = open(os.path.join(save_dir, "imu.csv"), "w", newline="")
        imu_csv = csv.writer(imu_f)
        imu_csv.writerow(["t_us", "mcu_t_us", "seq", "qw", "qx", "qy", "qz"])
        frm_f = open(os.path.join(save_dir, "frames.csv"), "w", newline="")
        frm_csv = csv.writer(frm_f)
        frm_csv.writerow(["t_us", "fb_ts", "eye", "w", "h", "fmt", "file"])

    try:
        while not state.stop:
            hdr = recv_exact(sock, 8)
            length = struct.unpack(">I", hdr[:4])[0]
            tag = hdr[4:8]
            body = recv_exact(sock, length - 4) if length > 4 else b""

            if tag == b"IMUS":
                t_us, mcu_t, seq, qw, qx, qy, qz = struct.unpack(">QIIffff", body)
                with state.lock:
                    state.latest_q = np.array([qw, qx, qy, qz], dtype=np.float64)
                if imu_csv:
                    imu_csv.writerow([t_us, mcu_t, seq, qw, qx, qy, qz])
            elif tag == b"FRAM":
                t_us, fb_ts, eye, w, h, fmt = struct.unpack(">QQIIII", body[:32])
                pix = body[32:]
                y_len = w * h
                if fmt == FMT_JPEG:
                    bgr = cv2.imdecode(np.frombuffer(pix, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if bgr is None:
                        continue
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                else:
                    gray = np.frombuffer(pix[:y_len], dtype=np.uint8).reshape(h, w).copy()
                    if fmt == FMT_NV12:
                        nv12 = np.frombuffer(pix, dtype=np.uint8).reshape(h * 3 // 2, w)
                        rgb = cv2.cvtColor(nv12, cv2.COLOR_YUV2RGB_NV12)
                    else:
                        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

                if frm_csv:
                    sub = f"cam{eye}"
                    rel = f"{sub}/{t_us}.pgm"
                    with open(os.path.join(save_dir, rel), "wb") as pf:
                        pf.write(f"P5\n{w} {h}\n255\n".encode("ascii"))
                        pf.write(gray.tobytes() if fmt == FMT_JPEG else pix[:y_len])
                    if fmt == FMT_JPEG:
                        with open(os.path.join(save_dir, f"{sub}/{t_us}.jpg"), "wb") as jf:
                            jf.write(pix)
                    elif fmt == FMT_NV12:
                        with open(os.path.join(save_dir, f"{sub}/{t_us}.nv12"), "wb") as nf:
                            nf.write(pix)
                    frm_csv.writerow([t_us, fb_ts, eye, w, h, fmt, rel])

                other = 1 - eye
                with state.lock:
                    state.pending_eye[eye] = (fb_ts, t_us, rgb, gray, w, h)
                    if other in state.pending_eye:
                        ofb, ot, orgb, ogray, ow, oh = state.pending_eye[other]
                        if abs(ofb - fb_ts) <= 5000 and ow == w and oh == h:
                            if eye == 0:
                                state.latest_pair = (t_us, rgb, gray, ogray, w, h)
                            else:
                                state.latest_pair = (ot, orgb, ogray, gray, w, h)
                            state.pair_count += 1
                            state.pending_eye.clear()
                            state.pair_event.set()
            elif tag == b"DONE":
                break
    except (EOFError, OSError):
        pass
    finally:
        state.stop = True
        state.pair_event.set()
        if imu_f:
            imu_f.close()
        if frm_f:
            frm_f.close()


def render_browser_hud(
    calib,
    rgb_l: np.ndarray,
    out,
    status_text: str,
    minimap: str = "off",
    mmap_pkt: bytes | None = None,
    mpos_pkt: bytes | None = None,
    elapsed_s: float = 0.0,
    crosshair: bool = True,
) -> np.ndarray:
    """Render live CAM2 left-eye quad overlay + plain-2D minimap ON TOP for browser MJPEG HUD."""
    bgr = cv2.cvtColor(rgb_l, cv2.COLOR_RGB2BGR)
    if bgr.shape[0] == calib.height * 2:
        bgr = cv2.resize(bgr[:, :calib.width * 2], (calib.width, calib.height), interpolation=cv2.INTER_AREA)
    else:
        bgr = bgr[:calib.height, :calib.width].copy()

    H, W = bgr.shape[:2]

    col_amber = _EDGE_PALETTE_BGR[1]
    col_lime = _EDGE_PALETTE_BGR[3]
    n_edges = len(out.edges_a)
    # Only the trailing 4 edges are crosshair strokes when crosshair is enabled
    ch_start = max(0, n_edges - 4) if crosshair else n_edges
    if n_edges > 0:
        ua, va, za = calib.project_world_to_raw_eye(out.edges_a, out.R_wc, out.t_wc, 0)
        ub, vb, zb = calib.project_world_to_raw_eye(out.edges_b, out.R_wc, out.t_wc, 0)
        for i in range(n_edges):
            if za[i] <= 0.22 or zb[i] <= 0.22:
                continue
            x0, y0 = int(round(ua[i])), int(round(va[i]))
            x1, y1 = int(round(ub[i])), int(round(vb[i]))
            if (x0 < -W and x1 < -W) or (x0 > 2 * W and x1 > 2 * W):
                continue
            if (y0 < -H and y1 < -H) or (y0 > 2 * H and y1 > 2 * H):
                continue
            c_idx = int(out.edges_col[i])
            color = _EDGE_PALETTE_BGR[c_idx] if 0 <= c_idx < len(_EDGE_PALETTE_BGR) else _EDGE_PALETTE_BGR[0]
            thick = 2 if (c_idx in (2, 3) or i >= ch_start) else 1
            cv2.line(bgr, (x0, y0), (x1, y1), color, thick, cv2.LINE_AA)

    # Plain-2D shaded 220x190 minimap + rotating room + bright magenta arrow ON TOP of room mesh
    mm_corner = MINIMAP_CORNER_MAP.get(minimap, 0)
    if mm_corner != 0:
        render_minimap_2d_overlay(bgr, mmap_pkt, mpos_pkt, elapsed_s=elapsed_s, corner_override=mm_corner)

    # Center distance + approximate error readout next to the 3D crosshair (omitted when disabled)
    if crosshair:
        cx_i, cy_i = W // 2, H // 2
        if out.center_dist_m is not None and out.center_err_m is not None:
            ch_lbl = f"D:{out.center_dist_m:.2f}M E:{int(round(out.center_err_m * 100)):d}CM"
            ch_col = col_lime if out.center_err_m <= 0.05 else col_amber
        else:
            ch_lbl = "D:--"
            ch_col = col_amber
        cv2.putText(bgr, ch_lbl, (cx_i + 12, cy_i + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (13, 17, 23), 3, cv2.LINE_AA)
        cv2.putText(bgr, ch_lbl, (cx_i + 12, cy_i + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.40, ch_col, 1, cv2.LINE_AA)

    cv2.rectangle(bgr, (0, 0), (W, 24), (13, 17, 23), -1)
    cv2.putText(bgr, status_text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (230, 237, 243), 1, cv2.LINE_AA)
    return bgr


def main():
    ap = argparse.ArgumentParser(description="Real-time RTX 4060 Stereo Scanner + In-Goggles 3D AR HUD")
    ap.add_argument("host", nargs="?", default="127.0.0.1")
    ap.add_argument("port", nargs="?", type=int, default=47900)
    ap.add_argument("--calib", default="calib/stereo_calib_wide.json")
    ap.add_argument("--scale", type=int, choices=[1, 2], default=None, help="Override goggles scale (omit to use goggles config)")
    ap.add_argument("--fps", type=int, default=None, help="Override goggles FPS (omit to use goggles config)")
    ap.add_argument("--luma-only", action="store_true", help="Override goggles config: grayscale Y8 stream")
    ap.add_argument("--jpeg", action="store_true", help="Override goggles config: on-device JPEG compression")
    ap.add_argument("--raw", action="store_true", help="Override goggles config: uncompressed NV12 stream")
    ap.add_argument("--wide", action="store_true")
    ap.add_argument("--voxel", type=float, default=0.085, help="TSDF Surface Nets voxel size in meters")
    ap.add_argument("--angle-bin-deg", type=float, default=20.0, help="Distinct viewing angle bin size in deg")
    ap.add_argument("--minimap", choices=["off", "tl", "tr", "bl", "br"], default=None, help="Override goggles floating 3D minimap corner")
    ch_grp = ap.add_mutually_exclusive_group()
    ch_grp.add_argument("--crosshair", dest="crosshair", action="store_true", default=None, help="Force-enable 3D center rangefinder crosshair (overrides goggles config)")
    ch_grp.add_argument("--no-crosshair", dest="crosshair", action="store_false", help="Disable 3D center rangefinder crosshair (gives all 2,560 edges to room mesh)")
    ap.add_argument("--goggles-hud", action="store_true", help="Stream live 3D AR mesh to goggles")
    ap.add_argument("--hud-port", type=int, default=8090)
    ap.add_argument("--save", help="Simultaneously record raw stereo+IMU capture to this folder")
    args = ap.parse_args()

    print("Loading calibration & CleanRoom v2 GPU TSDF Surface Nets + CUDA-Graphed RAFT-Large FP16...")
    calib_scale = 2  # Fast live 464x360 processing (~23 ms E2E / ~43 FPS on RTX 4060)
    calib = load_stereo_calib(args.calib, scale=calib_scale)
    engine = CleanRoomEngine(
        calib,
        voxel_size=args.voxel,
        mesh_every=2,
        device="cuda",
        minimap=args.minimap or "br",
        crosshair=True if args.crosshair is None else args.crosshair,
    )

    req_scale = 0 if args.scale is None else int(args.scale)
    req_fps = 0 if args.fps is None else int(args.fps)
    if not args.jpeg and not args.luma_only and not args.raw:
        flags = FLAG_CFG_MODE
    else:
        flags = FLAG_LUMA_ONLY if args.luma_only else (FLAG_JPEG if args.jpeg else 0)

    print(f"Connecting to {args.host}:{args.port} (req_scale={req_scale}, req_fps={req_fps}, req_flags={flags}, goggles_hud={args.goggles_hud})...")
    sock = socket.create_connection((args.host, args.port), timeout=5)
    sock.settimeout(None)
    send_record(sock, b"HELO", struct.pack(">IIII", WIRE_VERSION, req_scale, req_fps, flags))
    hdr = recv_exact(sock, 8)
    length = struct.unpack(">I", hdr[:4])[0]
    body = recv_exact(sock, length - 4)
    ver, sc, fps, fl = struct.unpack(">IIII", body)

    eff_luma = bool(fl & FLAG_LUMA_ONLY)
    eff_jpeg = bool(fl & FLAG_JPEG) and not eff_luma
    info_mm_idx = (fl >> 8) & 0x7
    info_mm_name = MINIMAP_CORNER_NAMES.get(info_mm_idx, "off")
    eff_minimap = args.minimap if args.minimap is not None else info_mm_name
    eff_minimap_idx = MINIMAP_CORNER_MAP[eff_minimap]
    engine.set_minimap(eff_minimap)

    # INFO flags bit 11 = crosshair (1=ON, 0=OFF in v1.0.0); explicit CLI flag wins
    info_crosshair = bool((fl >> 11) & 1)
    use_crosshair = args.crosshair if args.crosshair is not None else info_crosshair
    engine.set_crosshair(use_crosshair)

    print(
        f"Connected: proto v{ver}, scale={sc}, fps={fps}, "
        f"jpeg={eff_jpeg}, luma_only={eff_luma}, minimap={eff_minimap}, crosshair={use_crosshair}"
    )

    if args.goggles_hud:
        try:
            send_record(sock, b"CAM2", build_cam2_payload(args.calib))
        except Exception as e:
            print(f"Warning: CAM2 calib upload skipped ({e})")

    state = LiveState()
    signal.signal(signal.SIGINT, lambda s, f: setattr(state, "stop", True))

    srv = start_mjpeg_server(state, args.hud_port)
    print(f"\n>>> Browser HUD: http://127.0.0.1:{args.hud_port}/ <<<")
    if args.goggles_hud:
        print(">>> In-Goggles Wireless AR HUD: ACTIVE <<<")
    if args.save:
        print(f">>> Simultaneously recording raw dataset -> {args.save}/ <<<")
    print("Press Ctrl+C to finish.\n")

    threading.Thread(target=receiver_thread, args=(state, sock, args.save), daemon=True).start()

    processed = 0
    t_start = time.monotonic()
    hz_win: deque[float] = deque()
    active_dt_list: list[float] = []
    e2e_ms_list: list[float] = []
    last_active_t: float | None = None
    last_global_cov_pct = 0
    last_global_surface_voxels = 0
    last_mmap_t = -1e9
    mmap_sent_once = False
    last_mmap_pkt: bytes | None = None
    last_mpos_pkt: bytes | None = None

    try:
        while not state.stop:
            state.pair_event.wait(timeout=0.05)
            state.pair_event.clear()
            with state.lock:
                pair = state.latest_pair
                state.latest_pair = None
                q = state.latest_q.copy()
                pair_cnt = state.pair_count

            if pair is None:
                continue

            t_us, rgb_l, gray_l, gray_r, raw_w, raw_h = pair
            quat_wxyz = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
            out = engine.process_frame(gray_l, gray_r, quat_wxyz)

            t_now = time.monotonic()
            if last_active_t is not None:
                dt_frame = t_now - last_active_t
                # Active-only streaming intervals: skip any gap > 1.0 s (before Real View or paused)
                if 0.0 < dt_frame <= 1.0:
                    active_dt_list.append(dt_frame)
            last_active_t = t_now
            e2e_ms_list.append(out.ms_total)
            last_global_cov_pct = out.global_cov_pct
            last_global_surface_voxels = out.global_surface_voxels

            hz_win.append(t_now)
            cutoff = t_now - 1.0
            while len(hz_win) > 2 and hz_win[0] < cutoff:
                hz_win.popleft()
            if len(hz_win) >= 2:
                live_hz = (len(hz_win) - 1) / max(1e-3, hz_win[-1] - hz_win[0])
            else:
                live_hz = 1000.0 / max(1.0, out.ms_total)

            dt_now = max(1e-3, t_now - t_start)
            mm, ss = divmod(int(dt_now), 60)
            if use_crosshair:
                if out.center_dist_m is not None and out.center_err_m is not None:
                    dist_str = f"D:{out.center_dist_m:.2f}M E:{int(round(out.center_err_m * 100)):d}CM"
                else:
                    dist_str = "D:--"
                hud_str = f"{mm:02d}:{ss:02d} | {int(round(live_hz)):2d}HZ | {out.global_cov_pct:3d}% ALL | {dist_str}"
            else:
                dist_str = ""
                hud_str = f"{mm:02d}:{ss:02d} | {int(round(live_hz)):2d}HZ | {out.global_cov_pct:3d}% ALL"
            hud_text = hud_str.encode("ascii")[:60].ljust(60, b"\x00")

            # Dedicated 1 Hz MMAP (or immediate on >= 15 edges) + per-frame 16-byte MPOS
            mmap_to_send: bytes | None = None
            if eff_minimap_idx != 0:
                need_mmap = (not mmap_sent_once) or ((t_now - last_mmap_t) >= 1.0)
                if need_mmap:
                    pkt = engine.build_mmap_packet(eff_minimap_idx)
                    if pkt is not None:
                        n_mm_edges = struct.unpack(">H", pkt[:2])[0]
                        if mmap_sent_once or n_mm_edges >= 15:
                            last_mmap_pkt = pkt
                            mmap_to_send = pkt
                            last_mmap_t = t_now
                            mmap_sent_once = True
                last_mpos_pkt = engine.build_mpos_packet(out.t_wc, out.R_wc)

            if args.goggles_hud:
                send_record(
                    sock,
                    b"MSH3",
                    pack_msh3(
                        out,
                        calib,
                        hud_text,
                        out.global_cov_pct,
                        calib_scale=calib_scale,
                        minimap_corner=0,
                    ),
                )
                if eff_minimap_idx != 0:
                    if mmap_to_send is not None:
                        send_record(sock, b"MMAP", mmap_to_send)
                    if last_mpos_pkt is not None:
                        send_record(sock, b"MPOS", last_mpos_pkt)

            processed += 1
            dt = max(1e-3, time.monotonic() - t_start)
            status = (
                f"Live {live_hz:.1f}Hz | E={len(out.edges_a)} | {out.status} inl={out.n_inliers} "
                f"| {out.ms_total:.0f}ms | {out.global_cov_pct}% ALL"
                + (f" | {dist_str}" if dist_str else "")
            )
            bgr = render_browser_hud(
                calib,
                rgb_l,
                out,
                status,
                minimap=eff_minimap,
                mmap_pkt=last_mmap_pkt,
                mpos_pkt=last_mpos_pkt,
                elapsed_s=dt_now,
                crosshair=use_crosshair,
            )
            _, hud_buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
            with state.lock:
                state.hud_jpg = hud_buf.tobytes()

            sys.stdout.write(f"\r[{dt:5.1f}s] {status}   ")
            sys.stdout.flush()
    finally:
        state.stop = True
        try:
            send_record(sock, b"QUIT")
        except OSError:
            pass
        sock.close()
        srv.shutdown()
        print("\n\n=== Session Summary ===")
        if active_dt_list:
            dts = np.asarray(active_dt_list, dtype=np.float64)
            active_dur_s = float(np.sum(dts))
            hz_arr = 1.0 / np.maximum(dts, 1e-4)
            mean_hz = float(len(dts)) / max(active_dur_s, 1e-6)
            med_hz = float(np.median(hz_arr))
            p05_hz = float(np.percentile(hz_arr, 5.0))
            min_hz = float(np.min(hz_arr))
            max_hz = float(np.max(hz_arr))
            print(f"  Active duration : {active_dur_s:.2f} s ({processed} frames, {len(engine.tracker.keyframes)} keyframes)")
            print(
                f"  Live FPS (Hz)   : Mean={mean_hz:.2f} | Median={med_hz:.2f} | "
                f"P05={p05_hz:.2f} | Min={min_hz:.2f} | Max={max_hz:.2f}"
            )
        else:
            print(f"  Active duration : 0.00 s ({processed} frames, {len(engine.tracker.keyframes)} keyframes)")
        if e2e_ms_list:
            e2e_arr = np.asarray(e2e_ms_list, dtype=np.float64)
            print(
                f"  PC E2E time (ms): Mean={float(np.mean(e2e_arr)):.2f} ms | "
                f"P95={float(np.percentile(e2e_arr, 95.0)):.2f} ms"
            )
        print(
            f"  Global coverage : {last_global_cov_pct}% ALL "
            f"({last_global_surface_voxels} global surface voxels, "
            f"{len(engine.global_map._cells)} persistent minimap cells)"
        )
        if args.save:
            print(f"  Saved raw capture -> {args.save}/")


if __name__ == "__main__":
    main()
