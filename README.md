# Eon OS Spatial Shell

A self-contained, gesture-driven spatial desktop for Windows, written in Rust.

[![ci](https://github.com/shidikusik/SpatialOS/actions/workflows/ci.yml/badge.svg)](https://github.com/shidikusik/SpatialOS/actions/workflows/ci.yml)

**Download:** [latest release](https://github.com/shidikusik/SpatialOS/releases/latest) —
`eon-spatial-1.0.2-windows-x64.zip` (exe + Russian user guide + default config) or
`eon-spatial.exe` on its own. Unpack, run, allow the camera. No installer, no
runtime, no network, **no Visual C++ redistributable** (static CRT). Windows 10
1809+/11 x64, DX12 (WARP fallback included), a webcam.

Русский гайд: [`docs/GUIDE.ru.md`](docs/GUIDE.ru.md).

Point your palm at the camera, pinch, and hold: a radial launcher blooms in the air in front of you. Draw a window out of it, drag it with a pinch, spin it with two hands, scribble on it, play a synth pad with an air tap. The mouse and the keyboard are never consulted — **gestures are the only input** — and the entire UI is painted by custom WGSL shaders on top of the live camera feed, tinted with a Material You palette sampled from the room itself.

```
        ┌─────────────────────────────┐
        │  SYSTEM MONITOR      [×]    │      ← floating M3 panel,
        │  FRAME   8.31 ms  ▁▂▃▅▃▂    │        tonal surface, hairline
        │  CPU     23 %     ▁▁▂▂▁▁    │        outline, live sparklines
        │  MEM     41 %     ▂▂▂▂▂▃    │
        └─────────────────────────────┘
   ▐◉▐  ▐◧▐  ▐◫▐  ▐▦▐  ▐◎▐           ← nav rail (gesture targets)
      pinch + hold 0.45 s → launcher → tap an applet
```

Nothing is downloaded, installed or interpreted at run time:

* **no Electron, no WebView, no browser, no Python, no cloud**;
* all shaders, the default config, the glyph atlas and every asset are `include_str!`/`include_bytes!`-embedded in the executable;
* the only native facilities used are Media Foundation (camera), DX12 (GPU), WASAPI (audio) and `kernel32` (telemetry) — all part of Windows;
* the only optional external file is an `eon-spatial.toml` next to the `.exe` that *overrides* defaults.

---

## 1. Build

### Prerequisites (Windows)

| Requirement | Notes |
|---|---|
| Windows 10 1809+ / Windows 11 | x64 |
| Rust 1.82 or newer | `rustc 1.82+`, MSVC toolchain (`stable-x86_64-pc-windows-msvc`) |
| Visual Studio Build Tools 2019/2022 | "Desktop development with C++" (linker + Windows SDK) |
| A camera and a microphone-less speaker | any Media-Foundation-visible webcam |

No other runtime, SDK, DLL, codec pack or installer is needed. The output is one `.exe`.

### Build the deliverable

```powershell
git clone <this repo> SpatialOS
cd SpatialOS
cargo build --release --target x86_64-pc-windows-msvc
```

The binary lands at:

```
target\release\eon-spatial.exe
```

Run it:

```powershell
.\target\release\eon-spatial.exe
```

Logs go to `%LOCALAPPDATA%\EonOS\eon-os.log` (the release build has no console window).

### Cross-compiling from Linux/macOS

```bash
rustup target add x86_64-pc-windows-msvc
cargo install cargo-xwin
cargo xwin build --release --target x86_64-pc-windows-msvc
```

`cargo-xwin` fetches the MSVC headers/import libraries; the result is the same
`eon-spatial.exe` and still links only against standard Windows system libraries
(`d3d12`, `dxgi`, `mfplat`, `mfreadwrite`, `ole32`, `user32`, `gdi32`, `kernel32`,
`avrt`, `oleaut32`, `uuid`).

### Checks and tests

```bash
cargo check --workspace --all-targets      # type-check everything
cargo test -p eon-core                     # 142 tests: geometry, camera, tracking,
                                           # gestures, palette, material, font, shell, audio
cargo test -p eon-app                      # 10 tests: shader layout contracts, projection,
                                           # text layout, stride inference, scrim response
cargo build --release --target x86_64-pc-windows-msvc
```

**Verification status of this checkout** — read this before trusting anything:

| What | State |
|---|---|
| `eon-core` (geometry, capture conversion, tracking, gestures, M3 palette/material/type, font atlas, shell, audio, diagnostics) | **142/142 unit tests pass** with `rustc 1.88.0` (`cargo test -p eon-core`) |
| `eon-app` (renderer, scene builder, capture thread, tracker thread, audio out, entry point) | **type-checked and borrow-checked**, 10/10 unit tests pass |
| `eon-spatial.exe` | **Built by CI on `windows-latest`** with a static CRT (no `vcruntime140.dll` dependency) (`cargo build --release --target x86_64-pc-windows-msvc`, MSVC, LTO, strip) from the commit this release is tagged with; the binary is published in [releases](https://github.com/shidikusik/SpatialOS/releases) together with its SHA-256. 5.4 MB, no bundled DLLs. |
| Compiling the whole app against the real crates | Done: `wgpu 0.20.1`, `winit 0.30.13`, `nokhwa 0.10.11`, `cpal 0.15.3` all compile and link for `x86_64-pc-windows-msvc`. The pinned versions are not guesses — three of them were corrected after the first CI run (see the commit log). |
| Running it on real hardware | **Not verified.** CI has no camera, no GPU adapter and no screen, so no frame was ever rendered and no hand was ever tracked. The first real run is yours; the diagnostics badge and `%LOCALAPPDATA%\EonOS\eon-os.log` exist so that whatever goes wrong is visible and survivable instead of a crash. |

If the first `cargo build` reports a mismatch in a third-party API, the fix is localised: every call into `wgpu`, `winit`, `nokhwa` and `cpal` lives in `crates/eon-app/src/{gpu,main,capture,audio_out}.rs`, one module per dependency.

---

## 2. First run

1. The window opens at 1600×950 (resizable, DPI-aware).
2. The camera opens in `OPENING → WARMING UP → STREAMING` (frames are discarded until 12 consecutive valid frames arrive).
3. Hold an open palm toward the camera, pinch thumb and index finger, and keep pinching for **0.45 s** without moving: a dwell arc fills, the launcher blooms, and four applets appear.
4. Keep the pinch and move over an applet, then release: the panel opens where you released, springs into place, and plays a sound panned to its world position.
5. `Esc` quits. That is the only key the program reads — everything else ignores the keyboard, mouse and touch, by design and in code.

---

## 3. Gesture grammar

| Gesture | Recognition | Result |
|---|---|---|
| **Pinch** | thumb–index closeness ≥ 0.72 to engage, ≤ 0.55 to release (hysteresis) | cursor, ray lock, drag, tap |
| **Air tap** | pinch released after 25–190 ms with ≤ 0.035 travel | activate the thing under the cursor |
| **Hold** | pinch held still (≤ 0.30 widths/s) for 380 ms | open / commit / context action |
| **Launcher chord** | pinch ≥ **450 ms** **and** palm facing the camera ≥ 0.55 **and** confidence ≥ 0.30 (1.6 s cooldown) | radial launcher |
| **Swipe** | palm speed ≥ 0.95 widths/s with ≥ 0.10 travel | cycle focus between panels |
| **Grab** | fist curl ≥ 0.62 (release at 0.45) | move a panel in world space |
| **Two-hand rotate** | ≥ 12° of inter-palm rotation | rotate a panel / adjust a slider |
| **Two-hand scale** | ≥ 10 % change of palm separation | resize a panel |

Pre-commit feedback is always drawn *before* anything fires: a proximity ring around the pinch point, a dwell arc for holds, a locked target ring on the panel under the ray. Mouse, keyboard and touch events are counted and discarded (`ignored_pointer_events` in the exit log) so the property is observable, not just claimed.

---

## 4. What is in the box

| Applet | Gesture interaction |
|---|---|
| **System Monitor** | live frame-time / CPU / memory sparklines (tabular numerals, no jitter) |
| **Pipeline Inspector** | capture state, format, stride, FPS, warm-up progress, mirror flag, tracking confidence, depth, latency; tap it to toggle the GPU debug overlays |
| **Spatial Notes** | pinch-drag to ink strokes in panel space; tap to cycle ink colour; grab to undo |
| **Synth Pad** | 4×4 pentatonic pads, air-tap to play a pitched voice panned and attenuated by world position |

Plus: a floating nav rail (8 gesture targets), a bottom settings sheet (mirror policy, gesture gain, palette pin, scheme), the radial launcher, the diagnostics badge, and the debug overlay suite.

---

## 5. Design system — Material You / M3, honestly

* **Colour**: the seed is sampled from the live feed (4 Hz, dominant hue histogram that de-emphasises skin); `DynamicTheme` applies a deadband, a 420 ms hold and slew limits so the palette can never flicker. Roles come from the M3 tonal model (`surface_container` ladder, `primary/secondary/tertiary` containers, `error`).
* **Contrast**: text on surfaces is enforced at ≥ 4.5:1 and interactive outlines at ≥ 3:1 by construction (`tone_with_contrast`); the worst ratio observed per frame is one of the runtime invariants.
* **Scrim, not frosted glass**: there is no blur pass and no glass morphism. Behind every panel a soft, feathered tonal scrim whose opacity rises with the measured brightness of the camera image keeps panels legible over a moving video.
* **Shape**: M3 corner tokens are evaluated as signed distance fields in WGSL (`sd_round_box`, `sd_ring`, `sd_arc`) — the same maths the CPU uses for hit testing, so a pill's hit volume *is* its painted shape.
* **Type**: an embedded geometric stroke face, rasterised at start-up into an SDF atlas (one `r8unorm` texture, 95 glyphs). M3 type roles drive size/line-height/tracking; telemetry uses tabular figures.
* **Motion**: M3 spring specs (expressive / standard / gentle / snappy) integrated per frame for panel placement, scale, opacity, scrims, launcher bloom and the sheet.

---

## 6. Coordinate spaces and the one transform chain

```
CameraPx ──camera_px_to_normalized (explicit mirror_x)──▶ NormalizedFrame
NormalizedFrame ──normalized_to_ray (fov_y, aspect)────▶ WorldSpace ray
WorldSpace ──panel ray_hit / world_to_panel────────────▶ PanelLocal
NormalizedFrame ──normalized_to_ndc_unit───────────────▶ DisplayNdc
```

* `CameraPx` is top-left origin, +y down, **unmirrored** (physical sensor).
* `NormalizedFrame` is 0..1, +y down, and is *mirrored* only when the policy says so.
* `DisplayNdc` is −1..1, +y up; `PassthroughLayout::contain` letterboxes the video without ever stretching it.
* `PanelLocal` is metres, centred, +y up.

**Mirroring is a single explicit boolean.** The capture layer never flips pixels; the passthrough shader applies `u' = 1 − u` from the frame uniform, and the tracker applies the same flag to its landmark output (`TrackerConfig::mirror_x`). Video, skeleton, raycast and overlays therefore cannot disagree, and `Diagnostics` verifies the three flags are equal every frame.

The gesture ray and the projection share `fov_y` and the display aspect, so a hand at normalised (u, v) renders exactly over the same (u, v) in the video — enforced by a unit test (`ray_and_projection_agree_on_fov_and_aspect`).

---

## 7. Runtime invariants (never crash, always show)

`eon_core::diag` evaluates nine invariants every frame and surfaces the worst as an in-world badge:

1. **Frame freshness** — displayed frame age ≤ 250 ms.
2. **Transform invertibility** — determinant of the full chain ≥ 1e-6 (also verified at start-up with a round-trip over four sample points).
3. **Mirror parity** — renderer flag == tracker flag == camera model flag.
4. **Tracking confidence** — warn under 0.25 while a hand is present.
5. **Frame pacing** — smoothed frame time vs the measured refresh interval.
6. **Cursor finiteness** — no NaN/∞ world cursor.
7. **Audio queue health** — bounded ring never grows; drops are counted.
8. **Contrast floor** — worst text ratio in the live palette.
9. **Capture state** — `STREAMING` / fault label propagated to the badge.

A failed invariant downgrades to a badge and a log line. Panics are reserved for programmer error, and the capture path drops uninitialised, zero-sized, stale and malformed frames instead of unwrapping them.

---

## 8. Dependencies (pinned, minimal)

```toml
wgpu   = "=0.20.1"    # DX12 backend
winit  = "=0.30.13"   # window + event loop (ApplicationHandler era)
nokhwa = "=0.10.11"   # Media Foundation capture (features = ["input-native"])
cpal   = "=0.15.3"    # WASAPI output
pollster   = "=0.3.0"
jpeg-decoder = "=0.3.1"   # pure-Rust baseline JPEG for MJPEG cameras
```

`eon-core` has **zero dependencies** (std only), including hand tracking, the
SDF text atlas, the M3 palette maths and the JPEG-free colour conversion. Values
are `=`-pinned so a rebuild resolves the same versions.

`Cargo.lock` in this checkout lists the two workspace members only. The full
graph is written by the first `cargo build`; because every third-party
dependency is `=`-pinned in `Cargo.toml`, that resolution is deterministic, and
it is exactly what the CI release build used. Commit the regenerated lock when
you first build locally.

---

## 9. Repository layout

```
Cargo.toml                  workspace, release profile (LTO, panic=abort, strip)
crates/eon-core/            pure-Rust, dependency-free engine + 142 tests
  src/geom.rs               typed spaces, affine transforms, rays, panel hit tests
  src/camera.rs             strict pipeline state machine, NV12/YUY2/MJPEG/BGRA/RGBA
                            → canonical RGBA8 with explicit stride handling
  src/tracking.rs           skin segmentation, contour tracing, 21 landmarks,
                            palm orientation, depth from apparent hand size
  src/gesture.rs            pinch/airtap/hold/swipe/grab/rotate/scale + launcher
                            chord, hysteresis, cooldowns, pre-commit feedback
  src/palette.rs            Material You tonal palettes, dynamic seed with slew
  src/material.rs           M3 shape/type/state-layer/elevation/spring tokens
  src/font.rs               embedded stroke font → SDF atlas + layout
  src/shell.rs              spatial window manager, gesture-only state machine
  src/audio.rs              voice engine, equal-power pan, distance attenuation,
                            lock-free SPSC queue
  src/diag.rs               runtime invariants + badge
  src/sysmon.rs             CPU/memory via Win32 FFI (or /proc on Linux)
  src/config.rs             dependency-free TOML subset, never panics
crates/eon-app/             the binary
  build.rs                  embeds/validates assets, build provenance, link args
  assets/default.toml       embedded default configuration
  shaders/scene.wgsl        SDF surfaces, panel-local content, SDF text, debug lines
  shaders/passthrough.wgsl  camera composite (letterbox + explicit mirror)
  src/main.rs               winit ApplicationHandler, frame loop, input policy
  src/gpu.rs                wgpu 0.20 renderer: 6 pipelines, fixed-capacity
                            instance buffers, dynamic-offset panel uniforms
  src/scene.rs              shell state → GPU instances (layout + painting)
  src/overlay.rs            camera bounds, skeletons, velocity, axes, ray hit
  src/capture.rs            Media Foundation thread, state machine, conversion
  src/tracker.rs            hand-tracking + gesture worker, bounded ring
  src/audio_out.rs          cpal stream + lock-free voice queue
  src/bytes.rs              zero-copy `#[repr(C)]` → upload bytes
```

## 10. Performance notes

* Present mode is vsync (`AutoVsync`), so the shell runs at the monitor's refresh rate — 120 Hz and above when the display supports it. `target_fps` in the config can throttle it for battery.
* All GPU buffers are created once with fixed capacity (`1024` surfaces, `6144` content quads, `12288` glyphs, `8192` line vertices, 48 panel uniform slots); a frame only `write_buffer`s the used range. **No per-frame buffer allocation or pipeline creation.**
* The scene builder clears and refills pre-allocated `Vec`s; the text layout reuses one scratch buffer per frame.
* Capture → upload → tracking hand-off is by `Arc`: one conversion per camera frame (≈30 fps), never per rendered frame.
* System telemetry is sampled at ~4 Hz; palette extraction at ~4 Hz; hand tracking at the camera rate on its own thread.

## 11. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Badge says `FAULTED · CAMERA OPEN FAILED` | camera busy or privacy-blocked. Close other apps; check Windows camera privacy settings; try another `camera_index` or `camera_name` in `eon-spatial.toml`. |
| Badge says `FAULTED · WARM-UP TIMEOUT` | the driver opened but delivered no valid frames. Force a format: most laptops work with MJPEG at 1280×720. |
| Feed is mirrored the wrong way | it is never implicit: set `mirror = on` (or use the settings sheet) for a selfie view, `off` for a physically faithful view. |
| Hand cursor lags or jitters | lower `tracking_width` (e.g. 128) or raise `skin_threshold`; the room lighting matters more than the camera. |
| No sound | `audio_enabled = true`; check the log for `audio: no output device`. The engine never blocks the UI thread. |
| Nothing opens | the launcher chord is strict: pinch **and** hold ≥ 450 ms **and** palm toward the camera. Watch the dwell arc — it shows how close you are. |
| Window is blank / no camera image | GPU adapter issue: the log records the adapter, backend and surface format. |

## 12. Licence

MIT. See `LICENSE`.
