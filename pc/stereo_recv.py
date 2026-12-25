#!/usr/bin/env python3
"""PC Receiver & Dataset Recorder for Tinkerglass stereo_cam mod.

Connects over Wi-Fi (e.g. 192.168.4.1:47900) or USB (`adb forward tcp:47900 tcp:47900`),
requests full 1280x720 (--scale 1) or 640x360 (--scale 2), NV12 or Y8 grayscale,
and saves synced Left/Right frames + 100 Hz IMU into a clean EuRoC/OpenCV dataset folder:
  <out>/cam0/*.pgm (or .png if Pillow/cv2 available)
  <out>/cam1/*.pgm
  <out>/frames.csv   (t_us,fb_ts,eye,w,h,fmt,filename)
  <out>/imu.csv      (t_us,mcu_t_us,seq,w,x,y,z)

Zero external dependencies required (uses PGM/raw fallback if cv2/PIL aren't installed).
"""

import argparse
import csv
import socket
import struct
import sys
import time
from pathlib import Path

WIRE_VERSION = 1
DEFAULT_PORT = 47900
FMT_Y8 = 1
FMT_NV12 = 2
FMT_JPEG = 3
FLAG_LUMA_ONLY = 1
FLAG_JPEG = 2


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        c = sock.recv(n - len(buf))
        if not c:
            raise EOFError("connection closed")
        buf += c
    return bytes(buf)


def save_pgm(path: Path, y_bytes: bytes, w: int, h: int) -> None:
    with open(path, "wb") as f:
        f.write(f"P5\n{w} {h}\n255\n".encode("ascii"))
        f.write(y_bytes)


def main() -> None:
    p = argparse.ArgumentParser(description="Receive & record synced Goggles 3 stereo cameras + 100Hz IMU.")
    p.add_argument("host", nargs="?", default="127.0.0.1", help="Goggles IP (192.168.4.1 for Wi-Fi, 127.0.0.1 for adb forward)")
    p.add_argument("port", nargs="?", type=int, default=DEFAULT_PORT)
    p.add_argument("--scale", type=int, choices=[1, 2], default=2, help="1 = 1280x720 native, 2 = 640x360 (default)")
    p.add_argument("--fps", type=int, default=10, help="Target FPS per eye (1..30, default 10)")
    p.add_argument("--luma-only", action="store_true", help="Request Y8 grayscale only (33%% less bandwidth)")
    p.add_argument("--jpeg", action="store_true", help="Request on-device JPEG compression (when not --luma-only)")
    p.add_argument("--out", type=Path, default=Path("room_scan_data"), help="Output dataset directory")
    p.add_argument("--duration", type=float, default=0.0, help="Optional max recording duration in seconds (0 = until Ctrl-C)")
    args = p.parse_args()

    out_dir = args.out
    cam0_dir = out_dir / "cam0"
    cam1_dir = out_dir / "cam1"
    cam0_dir.mkdir(parents=True, exist_ok=True)
    cam1_dir.mkdir(parents=True, exist_ok=True)

    use_jpeg = args.jpeg and not args.luma_only
    print(f"Connecting to {args.host}:{args.port} (scale={args.scale}, fps={args.fps}, luma_only={args.luma_only}, jpeg={use_jpeg})...")
    sock = socket.create_connection((args.host, args.port), timeout=5)
    sock.settimeout(None)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    flags = FLAG_LUMA_ONLY if args.luma_only else (FLAG_JPEG if use_jpeg else 0)
    sock.sendall(struct.pack(">I4sIIII", 20, b"HELO", WIRE_VERSION, args.scale, args.fps, flags))

    imu_f = open(out_dir / "imu.csv", "w", newline="")
    frm_f = open(out_dir / "frames.csv", "w", newline="")
    imu_w = csv.writer(imu_f)
    frm_w = csv.writer(frm_f)
    imu_w.writerow(["t_us", "mcu_t_us", "seq", "qw", "qx", "qy", "qz"])
    frm_w.writerow(["t_us", "fb_ts", "eye", "w", "h", "fmt", "file"])

    n_imu = 0
    n_cam = [0, 0]
    t0 = time.monotonic()
    last_print = t0

    try:
        while True:
            if args.duration > 0 and (time.monotonic() - t0) >= args.duration:
                break
            n, tag = struct.unpack(">I4s", recv_exact(sock, 8))
            body = recv_exact(sock, n - 4)

            if tag == b"INFO" and len(body) >= 16:
                ver, sc, fps, fl = struct.unpack(">4I", body[:16])
                print(f"Connected: proto v{ver}, scale={sc}, fps={fps}, flags={fl} -> recording to {out_dir}/")
            elif tag == b"IMUS" and len(body) >= 32:
                t_us, mcu_t, seq, qw, qx, qy, qz = struct.unpack(">QIIffff", body[:32])
                imu_w.writerow([t_us, mcu_t, seq, f"{qw:.6f}", f"{qx:.6f}", f"{qy:.6f}", f"{qz:.6f}"])
                n_imu += 1
            elif tag == b"FRAM" and len(body) >= 32:
                t_us, fb_ts, eye, w, h, fmt = struct.unpack(">QQIIII", body[:32])
                pix = body[32:]
                eye_idx = 0 if eye == 0 else 1
                sub = cam0_dir if eye_idx == 0 else cam1_dir
                if fmt == FMT_JPEG:
                    (sub / f"{t_us}.jpg").write_bytes(pix)
                    fname = f"{t_us}.jpg"
                    try:
                        import cv2
                        import numpy as np
                        bgr = cv2.imdecode(np.frombuffer(pix, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if bgr is not None:
                            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
                            save_pgm(sub / f"{t_us}.pgm", gray.tobytes(), w, h)
                            fname = f"{t_us}.pgm"
                    except ImportError:
                        pass
                else:
                    # Always save lossless Y-plane PGM (universal for Kalibr/ORB-SLAM3/OpenCV)
                    y_len = w * h
                    fname = f"{t_us}.pgm"
                    save_pgm(sub / fname, pix[:y_len], w, h)
                    if fmt == FMT_NV12 and len(pix) >= y_len + y_len // 2:
                        (sub / f"{t_us}.nv12").write_bytes(pix)
                frm_w.writerow([t_us, fb_ts, eye_idx, w, h, fmt, f"cam{eye_idx}/{fname}"])
                n_cam[eye_idx] += 1
            elif tag == b"DONE":
                print("Bridge ended:", body.decode("utf-8", "replace"))
                break

            now = time.monotonic()
            if now - last_print >= 1.0:
                dt = now - t0
                print(f"\r[{dt:5.1f}s] IMU:{n_imu:5d} ({n_imu/dt:5.1f}Hz) | L:{n_cam[0]:4d} R:{n_cam[1]:4d} frames", end="", flush=True)
                last_print = now
    except (EOFError, KeyboardInterrupt):
        print()
    finally:
        try:
            sock.sendall(struct.pack(">I4s", 4, b"QUIT"))
        except OSError:
            pass
        sock.close()
        imu_f.close()
        frm_f.close()
        print(f"Saved {n_imu} IMU samples, {n_cam[0]} left frames, {n_cam[1]} right frames -> {out_dir}/")


if __name__ == "__main__":
    main()
