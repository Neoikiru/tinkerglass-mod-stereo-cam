# Changelog

All notable changes to `stereo_cam` are documented in this file.

## [1.0.0] - 2026-12-25
### Added
- **Live `crosshair` setting** in `mod.json` (`Center crosshair & rangefinder`, default `true`) + PC `--crosshair`/`--no-crosshair` override.
- **Publish-ready `pc/` companion suite** (`stereo_live.py`, `stereo_recv.py`, `stereo_calibrate.py`, `stereo_sfm.py`, `colmap_to_blender.py`, `cleanroom_v2/`).
- **Laplacian sharpness filtering** (`--sharp-keep`), **exposure normalization** (`--match-exposure`), and **1:1 metric Z-up Blender `.glb`/`.obj` export** (`--export-blender`).
- **AGPL-3.0 `LICENSE`**, `src/` directory layout, GitHub `tinkerglass-mod` topic, and `CHANGELOG.md`.

### Changed
- Promoted maturity to `beta`; set default target FPS to `20` (with NEON JPEG enabled by default).
- Removed remaining `lroundf` call in `src/hook.c` so `stereo_cam.so` has zero `libm` dependencies.

## [0.9.2] - 2026-12-25
### Fixed
- Replaced `sinf`/`cosf`/`lroundf` in `hook.c` with pure-C `fast_sinf`/`fast_cosf`/`fast_roundi`, eliminating the undefined `sincosf` (`libm`) symbol that prevented `dlopen` inside `dji_media_server`.

## [0.9.1] - 2026-12-25
### Added
- Dedicated `MMAP` (1 Hz, up to 1,024 normalized edges) and `MPOS` (16 B live user pose) packets for 60 Hz on-device rotating progressive minimap rendering.
- Active-only session FPS statistics on exit in `stereo_live.py`.

### Fixed
- Reordered `hook.c` drawing layers so the flat 2D dark minimap backdrop renders cleanly on top of the 3D room mesh.

## [0.9.0] - 2026-12-25
### Added
- Expanded `MSH3` budget to `2,560` edges with a 5-color YUV palette (cyan, amber, bright magenta, bright lime green, white).
- Translucent dark minimap backdrop (`nv12_darken_rect`) and full live `mod.json` settings (`scale`, `fps`, `jpeg`, `luma_only`, `minimap`, `hide_o4_popup`).

## [0.8.1] - 2026-12-25
### Changed
- Upgraded `nv12_jpeg.h` to pure integer Q12 fixed-point + AArch64 NEON 4-lane DCT with 64-bit flat-block skip (4.3x faster single-core).
- Added 2-core parallel L/R JPEG encoding in `main.c` and pair-safe overflow dropping (`Q_CAP = 8`) in `hook.c`, enabling full-res `1280x720` @ 20 fps over Wi-Fi.

## [0.8.0] - 2026-12-25
### Added
- Self-contained userspace NV12→JPEG Q80 encoder (`nv12_jpeg.h`, 18–33x bandwidth reduction, `STEREO_FMT_JPEG = 3`, `STEREO_FLAG_JPEG = 2`) with automatic raw-NV12 fallback.

## [0.7.6] - 2026-12-25
### Fixed
- Removed legacy `gui_hide` lease from `main.c` so exiting 3D Real View while streaming no longer freezes the UI or swallows joystick events.

## [0.7.5] - 2026-12-25
### Fixed
- Marked `hide_o4_popup` as `"live": true` in `mod.json` so changing it updates in-place without reloading the goggles UI.

## [0.7.4] - 2026-12-25
### Added
- Configurable `hide_o4_popup` setting (`streaming` / `always` / `off`) with live `tg_mod_changed` reload.

## [0.7.3] - 2026-12-25
### Added
- `CAM2` calibrated raw per-eye stereo projection in `hook.c`, fixing ~19 px raw-camera binocular depth offset.

## [0.7.2] - 2026-12-25
### Fixed
- Suppressed DJI's `"Connection failed. Try to link..."` stereo-3D toast via `libew_gls.so` interposition inside `dji_glasses` (fixing `host->path()` length return check).

## [0.7.0] - [0.7.1] - 2026-12-24
### Added
- 60 Hz on-device 3D→2D stereo reprojection with 100 Hz IMU late-latching (`MSH3`) and lock-free double-buffered front/back mesh slots.

## [0.2.0] - [0.6.0] - 2026-12-24
### Added
- Initial `dji_media_server` DisplaySink hook with zero-freeze `ctrl.shm` control block, symmetric `fb_ts` hardware shutter sync, 100 Hz `core.hub` IMU streaming, self-healing GOT chaining with `realview_wide`, and early dual-eye NV12 AR HUD prototypes.
