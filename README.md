# stereo_cam — Synced Stereo Camera + 100 Hz IMU Mod for DJI Goggles 3

Tinkerglass mod (`zv902`, firmware `01.00.1600`, Schema 3) that streams hardware-shutter-synchronized front stereo cameras (`1280×720` or `640×360`, NV12 color or Y8 grayscale) alongside 100 Hz `core.hub` IMU quaternions over TCP `:47900` (USB `adb forward` or 5 GHz Wi-Fi via `network` mod).

## Highlights (v0.2.0)
- **Zero display freezing:** Dedicated non-blocking `tx_thread` (4-slot drop-oldest queue) + `$TG_RUN_DIR/ctrl.shm` shared memory control block (`ptrace` runs once at startup, never on client connect/disconnect).
- **Hardware shutter sync (`0–50 µs` skew):** Symmetric `fb_ts` gating across Left and Right eyes ensures exact same hardware exposure regardless of arrival order.
- **`realview_wide` compatible (any order):** Self-healing GOT hook chaining (`ensure_got_chained`) works whether `realview_wide` is absent, enabled before `stereo_cam`, or toggled after `stereo_cam`.
- **Clean stop:** `sigaction` without `SA_RESTART` + socket shutdown on `SIGTERM`.

## Build & Check
```bash
cd /home/meow/Programming/dji_goggles_3/tinkerglass
./bin/tg.js dev pack --dir mods-external/stereo_cam --platform zv902
./bin/tg.js dev check --dir mods-external/stereo_cam --target g3 --strict
./bin/tg.js dev push network realview_wide stereo_cam --adb --preview
```

## Wire Protocol (`stereo_wire.h`, v1)
Framed big-endian TCP (`uint32 len | char tag[4] | body`):
- Client → Goggles: `HELO` (`ver, scale [1|2], fps [1..30], flags [bit0=luma_only]`), `QUIT`
- Goggles → Client: `INFO`, `IMUS` (100 Hz `t_us, mcu_t_us, seq, qw, qx, qy, qz`), `FRAM` (`t_us, fb_ts, eye [0|1], w, h, fmt [1=Y8|2=NV12], pixels`), `DONE`
