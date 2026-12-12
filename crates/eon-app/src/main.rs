//! # Eon OS Spatial Shell
//!
//! A self-contained, gesture-driven spatial desktop for Windows.
//!
//! Everything is in this binary: WGSL shaders, the default configuration, the
//! glyph atlas and the design system are embedded with `include_str!` /
//! `include_bytes!`. At run time the app touches exactly three OS facilities —
//! the camera (Media Foundation), the GPU (DX12) and the audio device (WASAPI) —
//! plus an optional `eon-spatial.toml` next to the executable.
//!
//! Input policy: **gestures only**. Mouse, keyboard and touch are ignored for
//! every shell operation; the single exception is `Esc`, which quits the process
//! (a host action, not a shell action).
//!
//! ## Threads
//!
//! | thread | owns | talks to the UI through |
//! |---|---|---|
//! | UI (main) | winit, wgpu, shell, theme, diagnostics | — |
//! | capture | camera device, frame conversion, pipeline state machine | one-slot drop-oldest mailbox |
//! | tracker | hand tracker, gesture engine | bounded ring (depth 2) + one-slot result |
//! | audio | cpal callback, 16-voice engine | lock-free SPSC ring |

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[macro_use]
mod logging;
mod audio_out;
mod bytes;
mod capture;
mod gpu;
mod overlay;
mod scene;
mod tracker;

use std::sync::Arc;
use std::time::Instant;

use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{ElementState, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

use eon_core::audio::SoundEvent;
use eon_core::camera::PipelineConfig;
use eon_core::config::Config;
use eon_core::diag::{verify_chain, Diagnostics, Vitals};
use eon_core::font::{AtlasConfig, SdfAtlas};
use eon_core::geom::{CameraModel, PassthroughLayout};
use eon_core::gesture::GestureConfig;
use eon_core::material::Weight;
use eon_core::palette::{contrast_ratio, scheme_from_seed, Brightness, DynamicTheme};
use eon_core::shell::{AppletData, AppletKind, Shell, SoundKind};
use eon_core::sysmon::Sampler;
use eon_core::tracking::TrackerConfig;
use eon_core::{PRODUCT, VERSION};

use crate::gpu::{FrameU, Gpu};
use crate::scene::{DrawList, Telemetry};

/// Embedded defaults — never read from disk.
const DEFAULT_CONFIG: &str = include_str!("../assets/default.toml");
const ASSET_README: &str = include_str!("../assets/README.txt");
const CONFIG_FILE: &str = "eon-spatial.toml";

fn main() {
    logging::attach_console_if_requested();
    let log_path = logging::init();
    install_panic_hook();
    eon_core::sysmon::init_dpi_awareness();
    logln!(
        "{PRODUCT} {} — build {} ({}) target {} profile {}",
        VERSION,
        env!("EON_BUILD_GIT"),
        env!("EON_BUILD_DIRTY"),
        env!("EON_BUILD_TARGET"),
        env!("EON_BUILD_PROFILE")
    );
    if let Some(p) = &log_path {
        logln!("log: {}", p.display());
    }

    let mut cfg = Config::default();
    cfg.merge_str(DEFAULT_CONFIG);
    // Optional user override next to the binary, then in %LOCALAPPDATA%\EonOS.
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(CONFIG_FILE));
        }
    }
    candidates.push(logging::app_data_dir().join(CONFIG_FILE));
    for path in candidates {
        if let Ok(text) = std::fs::read_to_string(&path) {
            logln!("config: overlaying {}", path.display());
            cfg.merge_str(&text);
            break;
        }
    }
    if !cfg.issues.is_empty() {
        logln!("config: {} issue(s): {:?}", cfg.issues.len(), cfg.issues);
    }
    logln!("config: {}", cfg.summary());

    let event_loop = match EventLoop::new() {
        Ok(e) => e,
        Err(e) => {
            logln!("fatal: event loop: {e}");
            logging::fatal_dialog(&format!(
                "Could not start the window system.\n\n{e}\n\nLog:\n{}",
                logging::log_path().map(|p| p.display().to_string()).unwrap_or_default()
            ));
            return;
        }
    };
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::new(cfg);
    if let Err(e) = event_loop.run_app(&mut app) {
        logln!("fatal: run_app: {e}");
    }
    logln!("exit: {}", if app.exit_reason.is_empty() { "clean" } else { &app.exit_reason });
}

/// The release binary has no console, so an aborting panic is otherwise an
/// unexplained disappearance. Record it in the log and show it to the user.
fn install_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        let mut msg = String::from("Eon OS Spatial Shell stopped unexpectedly.\n\n");
        let payload = info.payload();
        if let Some(s) = payload.downcast_ref::<&str>() {
            msg.push_str(s);
        } else if let Some(s) = payload.downcast_ref::<String>() {
            msg.push_str(s);
        } else {
            msg.push_str("(panic without a message)");
        }
        if let Some(loc) = info.location() {
            msg.push_str(&format!("\n\n  at {}:{}:{}", loc.file(), loc.line(), loc.column()));
        }
        if let Some(p) = logging::log_path() {
            msg.push_str(&format!("\n\nFull log:\n{}", p.display()));
        }
        logln!("PANIC: {}", msg.replace('\n', " | "));
        logging::fatal_dialog(&msg);
    }));
}

struct App {
    cfg: Config,
    clock: Instant,
    window: Option<Arc<Window>>,
    gpu: Option<Gpu>,
    capture: Option<capture::Capture>,
    tracker: Option<tracker::Tracker>,
    audio: Option<audio_out::Audio>,

    shell: Shell,
    theme: DynamicTheme,
    atlas: SdfAtlas,
    camera: CameraModel,
    diagnostics: Diagnostics,
    sysmon: Sampler,

    draw: DrawList,
    telemetry: Telemetry,

    last_frame_ms: Option<f64>,
    frame_recv_ms: f64,
    last_frame_seq: u64,
    mailbox_drops: u64,
    min_frame_ms: f32,
    frame_ms_ema: f32,
    last_packet_ms: f64,
    last_packet: Option<tracker::Packet>,
    hands: [Option<eon_core::tracking::Hand>; 2],

    cam_size: (u32, u32),
    frame_age_ms: f32,
    luma_ema: f32,
    last_seed_ms: f64,
    applied_mirror: bool,
    last_synth_pad_ms: f64,

    debug: bool,
    ignored_pointer_events: u64,
    occluded: bool,
    frames_drawn: u64,
    exit_reason: String,
    last_cpu: f32,
    last_mem: f32,
    last_mem_used_mb: f32,
    started_ms: f64,
}

impl App {
    fn new(cfg: Config) -> App {
        let brightness = if cfg.dark_scheme { Brightness::Dark } else { Brightness::Light };
        // Derive the starting scheme once (this also proves the palette pipeline
        // works before a single frame is drawn), then let `DynamicTheme` slew it
        // from the live feed.
        let boot_scheme = scheme_from_seed(cfg.seed_rgba(), brightness);
        logln!(
            "theme: seed {} -> primary {} (contrast {:.2}:1)",
            cfg.seed_hex,
            boot_scheme.roles.primary.hex(),
            contrast_ratio(boot_scheme.roles.on_surface, boot_scheme.roles.surface_container)
        );
        let theme = DynamicTheme::new(cfg.seed_rgba(), brightness, cfg.seed_config());
        let camera = CameraModel::new(cfg.camera_width, cfg.camera_height, cfg.mirror).with_fov(cfg.fov_y_deg);
        let shell = Shell::new(camera, 0.0);
        let atlas = SdfAtlas::build(AtlasConfig {
            cell_px: 44,
            cols: 12,
            ppem: 32.0,
            weight: Weight::Medium,
            spread_px: 5.0,
        });
        let chain_ok = verify_chain(
            &camera.camera_px_to_ndc_unit().affine(),
            &[(0.0, 0.0), (640.0, 360.0), (1279.0, 719.0), (12.5, 700.25)],
            2e-3,
        );
        logln!(
            "geometry: chain invertible={chain_ok} det={:.6} mirror={} fov={}",
            camera.camera_px_to_ndc_unit().determinant(),
            camera.mirror_x,
            camera.fov_y_deg
        );

        let mut issues = cfg.issues.clone();
        if !chain_ok {
            issues.push("transform chain failed verification".to_string());
        }

        let want_debug = cfg.debug_overlays;
        let cam_size = (cfg.camera_width.max(16), cfg.camera_height.max(16));
        let boot_mirror = cfg.mirror.is_mirroring();

        App {
            debug: want_debug,
            cfg,
            clock: Instant::now(),
            window: None,
            gpu: None,
            capture: None,
            tracker: None,
            audio: None,
            shell,
            theme,
            atlas,
            camera,
            diagnostics: Diagnostics::new(),
            sysmon: Sampler::new(),
            draw: DrawList::new(),
            telemetry: Telemetry {
                version: format!("v{VERSION}"),
                issues,
                gpu: eon_core::sysmon::gpu_label(),
                ..Default::default()
            },
            last_frame_ms: None,
            frame_recv_ms: 0.0,
            last_frame_seq: 0,
            mailbox_drops: 0,
            min_frame_ms: 8.33,
            frame_ms_ema: 8.33,
            last_packet_ms: 0.0,
            last_packet: None,
            hands: [None, None],
            cam_size,
            frame_age_ms: 0.0,
            luma_ema: 0.35,
            last_seed_ms: 0.0,
            applied_mirror: boot_mirror,
            last_synth_pad_ms: 0.0,
            ignored_pointer_events: 0,
            occluded: false,
            frames_drawn: 0,
            exit_reason: String::new(),
            last_cpu: 0.0,
            last_mem: 0.0,
            last_mem_used_mb: 0.0,
            started_ms: 0.0,
        }
    }

    fn now(&self) -> f64 {
        self.clock.elapsed().as_secs_f64() * 1000.0
    }

    /// Bring up GPU, camera, tracker and audio. Called from `resumed`.
    fn start(&mut self, event_loop: &ActiveEventLoop) {
        let window = match self.window.clone() {
            Some(w) => w,
            None => return,
        };
        let inner = window.inner_size();
        let size = (inner.width.max(1), inner.height.max(1));

        let gpu = match pollster::block_on(Gpu::new(Arc::clone(&window), size, &self.atlas, self.cfg.vsync)) {
            Ok(g) => g,
            Err(e) => {
                self.exit_reason = format!("no usable GPU: {e}");
                logln!("fatal: {e}");
                logging::fatal_dialog(&format!(
                    "The renderer could not start.\n\n{e}\n\n\
                     The shell needs DirectX 12 (any GPU from 2018 or newer, \
                     integrated graphics included).\n\nLog:\n{}",
                    logging::log_path().map(|p| p.display().to_string()).unwrap_or_default()
                ));
                event_loop.exit();
                return;
            }
        };
        logln!(
            "gpu: {} [{}] {}, max texture {}",
            gpu.info.adapter,
            gpu.info.backend,
            gpu.info.format,
            gpu.info.max_texture
        );
        self.telemetry.gpu = gpu.info.adapter.clone();
        self.telemetry.backend = gpu.info.backend.clone();
        self.telemetry.surface_format = gpu.info.format.clone();
        self.gpu = Some(gpu);

        self.capture = Some(capture::Capture::start(capture::CaptureConfig {
            index: self.cfg.camera_index,
            name: self.cfg.camera_name.clone(),
            facing: self.cfg.camera_facing,
            width: self.cfg.camera_width,
            height: self.cfg.camera_height,
            fps: self.cfg.camera_fps,
            warmup_frames: self.cfg.warmup_frames,
            mirror: self.cfg.mirror,
        }));

        let mut gcfg = GestureConfig::default();
        // The launcher chord is exact: pinch + hold >= 450 ms + palm toward camera.
        gcfg.launcher_hold_ms = self.cfg.launcher_hold_ms.max(450.0);
        if self.cfg.invert_swipe {
            // Direction is a property of the room, not of the shell: flip the
            // travel sign the swipe detector uses by mirroring its threshold.
            gcfg.swipe_min_travel = -gcfg.swipe_min_travel.abs();
        }
        let tcfg = TrackerConfig {
            working_width: self.cfg.tracking_width.clamp(96, 480),
            skin_threshold: self.cfg.skin_threshold.clamp(0.25, 0.9),
            mirror_x: self.camera.mirror_x,
            ..TrackerConfig::default()
        };
        // Initial state: the diagnostics overlay follows the config, and the
        // shell opens with the System Monitor so the first frame is never empty.
        // (Nothing here counts as input — gestures remain the only way to move,
        // open, close or focus anything afterwards.)
        self.shell.debug_overlays = self.cfg.debug_overlays;
        self.debug = self.shell.debug_overlays;
        if self.shell.panels().is_empty() {
            let id = self.shell.open_applet(AppletKind::SystemMonitor);
            if let Some(id) = id {
                self.shell.focus_panel(id);
            }
        }
        self.tracker = Some(tracker::Tracker::start(tcfg, gcfg));
        self.audio = Some(audio_out::Audio::new(self.cfg.audio_enabled, self.cfg.master_gain));
        self.started_ms = self.now();
        logln!("assets: {} bytes embedded ({})", ASSET_README.len(), "no runtime files");
        logln!("pipeline config: warmup={} max_age={} stall={}", PipelineConfig::default().warmup_frames, PipelineConfig::default().max_frame_age_ms, PipelineConfig::default().stall_timeout_ms);
    }

    fn create_window(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let size = LogicalSize::new(1600.0, 950.0);
        let attrs = Window::default_attributes()
            .with_title(format!("{PRODUCT} — gesture driven, no mouse"))
            .with_inner_size(size)
            .with_min_inner_size(LogicalSize::new(960.0, 600.0))
            .with_resizable(true);
        match event_loop.create_window(attrs) {
            Ok(w) => {
                logln!("window: {}x{} scale {}", w.inner_size().width, w.inner_size().height, w.scale_factor());
                self.window = Some(Arc::new(w));
                self.start(event_loop);
            }
            Err(e) => {
                self.exit_reason = format!("window creation failed: {e}");
                logln!("fatal: {e}");
                logging::fatal_dialog(&format!(
                    "Could not create the window.\n\n{e}\n\nLog:\n{}",
                    logging::log_path().map(|p| p.display().to_string()).unwrap_or_default()
                ));
                event_loop.exit();
            }
        }
    }

    // -- per-frame ---------------------------------------------------------

    fn frame(&mut self, event_loop: &ActiveEventLoop) {
        let Some(window) = self.window.clone() else { return };
        if self.occluded {
            // Windows is minimised or fully covered: keep the clock advancing
            // but skip the GPU work entirely.
            std::thread::sleep(std::time::Duration::from_millis(16));
            return;
        }
        // Self-healing swap chain: whatever order winit delivered `Resized` in,
        // the surface must match the client area *before* we render. A stale
        // size presents a small image in a big window (black margin) and cannot
        // be recovered from the event alone.
        {
            let inner = window.inner_size();
            if let Some(gpu) = self.gpu.as_mut() {
                if gpu.size() != (inner.width, inner.height) {
                    gpu.resize((inner.width, inner.height));
                    logln!("surface: reconciled to {}x{}", inner.width, inner.height);
                }
            }
        }

        let now = self.now();
        let dt_s = match self.last_frame_ms {
            Some(prev) => ((now - prev) / 1000.0).clamp(0.0005, 0.1) as f32,
            None => 1.0 / 120.0,
        };
        self.last_frame_ms = Some(now);
        let frame_ms = dt_s * 1000.0;
        self.frame_ms_ema = if self.frames_drawn == 0 { frame_ms } else { self.frame_ms_ema * 0.9 + frame_ms * 0.1 };
        // Track the shortest recent frame time: a robust estimate of the
        // monitor's refresh interval without asking the OS about refresh rates.
        if frame_ms < self.min_frame_ms {
            self.min_frame_ms = frame_ms;
        } else {
            self.min_frame_ms = (self.min_frame_ms * 1.0008).min(self.frame_ms_ema.max(1.0));
        }
        if self.frame_recv_ms > 0.0 {
            self.frame_age_ms = (now - self.frame_recv_ms) as f32;
        }

        // ---- 1. newest tracking packet -----------------------------------
        if let Some(packet) = self.tracker.as_ref().and_then(|t| t.take_packet()) {
            let dt_packet = if self.last_packet_ms > 0.0 {
                ((now - self.last_packet_ms) / 1000.0).clamp(0.001, 0.2) as f32
            } else {
                dt_s
            };
            self.last_packet_ms = now;
            if packet.rejected {
                logln!("tracker: frame rejected (bad size or short buffer)");
            }
            self.shell.on_gesture(&packet.frame, &packet.hands, now, dt_packet);
            self.hands = packet.hands;
            self.last_packet = Some(packet);
        }

        // ---- 2. newest camera frame --------------------------------------
        if let Some(capture) = self.capture.as_ref() {
            if let Some(frame) = capture.take_frame() {
                self.cam_size = (frame.width, frame.height);
                self.frame_recv_ms = now;
                self.frame_age_ms = 0.0;
                self.telemetry.format = frame.format.to_string();
                // Detect frames the mailbox had to drop while the UI was busy.
                if self.last_frame_seq > 0 && frame.seq > self.last_frame_seq + 1 {
                    self.mailbox_drops += frame.seq - self.last_frame_seq - 1;
                }
                self.last_frame_seq = frame.seq;
                if let Some(gpu) = self.gpu.as_mut() {
                    gpu.upload_camera(frame.width, frame.height, &frame.data);
                }
                // Adaptive scrim + palette seeding use the same frame.
                self.luma_ema = self.luma_ema * 0.92 + mean_luma(&frame.data) * 0.08;
                if now - self.last_seed_ms >= self.theme.config().min_interval_ms {
                    self.last_seed_ms = now;
                    let seed_cfg = self.cfg.seed_config();
                    // The palette follows the room unless the user pinned it in
                    // the settings sheet. `update_seed` applies its own deadband,
                    // hold time and slew limits, so the UI never flickers.
                    if !self.shell.sheet.pin_palette {
                        if let Some(sample) = eon_core::palette::extract_seed(
                            &frame.data,
                            frame.width,
                            frame.height,
                            &seed_cfg,
                        ) {
                            self.theme.update_seed(sample.seed, now, frame_ms as f64);
                        }
                    }
                }
                if let Some(tracker) = self.tracker.as_ref() {
                    tracker.submit(frame);
                }
            }
        }

        // ---- 3. shell animation ------------------------------------------
        self.shell.tick(dt_s, now);

        // ---- 4. intents ---------------------------------------------------
        self.apply_intents(event_loop);

        // ---- 5. applet telemetry -----------------------------------------
        self.update_applet_data(now, frame_ms);

        // ---- 6. diagnostics ----------------------------------------------
        let badge = self.update_diagnostics(now);

        // ---- 7. build + render -------------------------------------------
        let (w, h) = self.gpu.as_ref().map(|g| g.size()).unwrap_or((1600, 950));
        let aspect = w as f32 / h.max(1) as f32;
        let roles = *self.theme.roles();
        self.telemetry.badge_headline = badge.headline.to_string();
        self.telemetry.badge_detail = badge.detail.to_string();
        self.telemetry.badge_severity = badge.color_index();
        self.telemetry.badge_count = badge.count;
        self.telemetry.debug = self.debug;
        self.telemetry.status = self.shell.visible_status().unwrap_or("").to_string();
        self.telemetry.panels_open = self.shell.panels().len() as u32;
        self.telemetry.gestures = self.shell.stat_gestures;
        self.telemetry.frame_ms = self.frame_ms_ema;
        self.telemetry.target_ms = self.min_frame_ms.max(1.0);
        self.telemetry.cpu = self.last_cpu;
        self.telemetry.mem = self.last_mem;
        self.telemetry.mem_used_mb = self.last_mem_used_mb;
        self.telemetry.frames_dropped = self.mailbox_drops;

        scene::build(
            &mut self.draw,
            &self.shell,
            &roles,
            &self.atlas,
            &self.camera,
            &self.hands,
            aspect,
            scene::adaptive_scrim(self.luma_ema),
            &self.telemetry,
            now,
        );

        let (cam_w, cam_h) = self.cam_size;
        let layout = PassthroughLayout::contain(cam_w, cam_h, w, h);
        let view_proj = gpu::perspective(self.camera.fov_y_deg, aspect, 0.04, 4.0);
        let dpi = window.scale_factor() as f32;
        let frame_u = FrameU {
            view_proj,
            resolution: [w as f32, h as f32, (now / 1000.0) as f32, if self.camera.mirror_x { 1.0 } else { 0.0 }],
            letterbox: [layout.scale.x, layout.scale.y, 0.0, 0.0],
            misc: [self.camera.aspect(), dpi, if self.debug { 1.0 } else { 0.0 }, 0.0],
        };
        if let Some(gpu) = self.gpu.as_mut() {
            match gpu.render(frame_u, &self.draw) {
                Ok(()) => {}
                Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                    gpu.reconfigure();
                    logln!("surface lost — reconfigured at {w}x{h}");
                }
                Err(wgpu::SurfaceError::OutOfMemory) => {
                    self.exit_reason = "GPU out of memory".into();
                    logln!("fatal: surface out of memory");
                    event_loop.exit();
                    return;
                }
                Err(wgpu::SurfaceError::Timeout) => {}
            }
        }
        self.frames_drawn += 1;

        // ---- 8. pacing ----------------------------------------------------
        if self.cfg.target_fps > 0 {
            let target = 1000.0 / self.cfg.target_fps as f64;
            let spent = self.clock.elapsed().as_secs_f64() * 1000.0 - now;
            if spent < target * 0.85 {
                let sleep_ms = (target - spent) as u64;
                if sleep_ms > 0 {
                    std::thread::sleep(std::time::Duration::from_millis(sleep_ms));
                }
            }
        }
    }

    fn apply_intents(&mut self, event_loop: &ActiveEventLoop) {
        let intents = self.shell.intents;
        if intents.toggle_debug {
            self.debug = self.shell.debug_overlays;
            logln!("overlay: debug {}", if self.debug { "on" } else { "off" });
        }
        if intents.quit {
            self.exit_reason = "quit requested by power gesture".into();
            event_loop.exit();
        }
        if intents.restart_camera {
            if let Some(c) = self.capture.as_ref() {
                let want = c.config();
                logln!(
                    "camera: restart requested ({}x{} @ {} fps, mirror={:?}, facing={:?})",
                    want.width,
                    want.height,
                    want.fps,
                    want.mirror,
                    want.facing
                );
                c.restart();
            }
        }
        // Sounds: the shell's cues are the only audio source for UI feedback.
        if let Some(audio) = self.audio.as_ref() {
            for cue in intents.sounds.iter().take(intents.sound_len).flatten() {
                let ev = SoundEvent::new(cue.kind, cue.pan, cue.distance_m, cue.gain * audio.master_gain());
                if !audio.push(ev) {
                    logln!("audio: queue full, dropped {:?}", cue.kind);
                }
            }
        }
        // Explicit mirror policy: only ever changed by a deliberate user action.
        let want = self.shell.sheet.mirror;
        if want != self.applied_mirror {
            self.applied_mirror = want;
            let policy = if want { eon_core::geom::MirrorPolicy::On } else { eon_core::geom::MirrorPolicy::Off };
            self.camera = self.camera.with_mirror(policy);
            self.shell.set_camera(self.camera);
            if let Some(c) = self.capture.as_ref() {
                c.set_mirror(policy);
            }
            logln!("mirror: {policy:?} (explicit)");
        }
    }

    fn update_applet_data(&mut self, now: f64, frame_ms: f32) {
        // System telemetry at ~4 Hz (never per frame: /proc and Win32 counters
        // are cheap but pointless at 120 Hz).
        let sample = self.sysmon.sample(now);
        if sample.is_valid() {
            self.last_cpu = sample.cpu_pct;
            self.last_mem = sample.mem_pct;
            self.last_mem_used_mb = sample.mem_used_mb as f32;
        }
        let status = self.capture.as_ref().map(|c| c.status()).unwrap_or_default();
        self.telemetry.pipeline = status.state.to_string();
        self.telemetry.format = status.format.to_string();
        self.telemetry.resolution = (status.width, status.height);
        self.telemetry.stride = status.stride;
        self.telemetry.camera_fps = status.fps;
        self.telemetry.frames_seen = status.frames_seen;
        self.telemetry.warmup = status.warmup;
        self.telemetry.mirror = self.camera.mirror_x;
        self.telemetry.camera_name = status.camera.clone();
        if let Some(packet) = self.last_packet.as_ref() {
            self.telemetry.tracker_fps = packet.tracker_fps;
            self.telemetry.tracker_ms = packet.tracker_ms;
            self.telemetry.hands = packet.hands_present;
            self.telemetry.confidence = packet.confidence;
            self.telemetry.depth_m = packet.depth_m;
            self.telemetry.latency_ms = (now - packet.produced_ms).max(0.0) as f32;
        }
        if let Some(audio) = self.audio.as_ref() {
            self.telemetry.audio = format!(
                "{} {}Hz {}ch{}",
                audio.device_name(),
                audio.sample_rate(),
                audio.channels(),
                if audio.available() { "" } else { " (off)" }
            );
        }
        // Absolute drop accounting: capture-side + mailbox + tracker ring.
        let tracker_drops = self
            .tracker
            .as_ref()
            .map(|t| t.stats().frames_dropped)
            .unwrap_or(0);
        self.telemetry.frames_dropped = status
            .dropped
            .saturating_add(self.mailbox_drops)
            .saturating_add(tracker_drops);

        // Push into the applets (the shell owns those structs; we only feed them).
        let ids: Vec<_> = self
            .shell
            .panels()
            .iter()
            .filter(|p| matches!(p.data, AppletData::Monitor(_) | AppletData::Inspector(_) | AppletData::Synth(_)))
            .map(|p| p.id)
            .collect();
        let hands = self.telemetry.hands;
        let conf = self.telemetry.confidence;
        let depth = self.telemetry.depth_m;
        let mirror = self.camera.mirror_x;
        let latency = self.telemetry.latency_ms;
        let mut synth_note: Option<(f32, f32, f32, f32)> = None; // freq, x, z, gain
        for id in ids {
            let Some(panel) = self.shell.panel_mut(id) else { continue };
            let center = panel.current_transform().center.v;
            match &mut panel.data {
                AppletData::Monitor(m) => {
                    m.push(frame_ms, self.last_cpu, self.last_mem, now);
                    m.gpu_name_hash = hash_str(&self.telemetry.gpu);
                    m.frames_drawn = self.frames_drawn;
                }
                AppletData::Inspector(d) => {
                    d.pipeline_label = status.state.to_string();
                    d.format_label = status.format.to_string();
                    d.resolution = (status.width, status.height);
                    d.stride = status.stride;
                    d.fps = status.fps;
                    d.frame_ms = status.frame_ms;
                    d.frames_seen = status.frames_seen;
                    d.frames_dropped = status.dropped;
                    d.warmup = status.warmup;
                    d.mirror = mirror;
                    d.tracker_confidence = conf;
                    d.hands = hands;
                    d.depth_m = depth;
                    d.latency_ms = latency;
                }
                AppletData::Synth(s) => {
                    if s.last_pad_ms > self.last_synth_pad_ms {
                        self.last_synth_pad_ms = s.last_pad_ms;
                        let freq = s.pad_frequency(s.last_pad as usize);
                        synth_note = Some((freq, center.x, center.z, 0.9));
                    }
                }
                _ => {}
            }
        }
        if let (Some((freq, x, z, gain)), Some(audio)) = (synth_note, self.audio.as_ref()) {
            let ev = SoundEvent::pitched_from_world(SoundKind::SynthNote, freq, x, z, gain);
            audio.push(ev);
        }
    }

    fn update_diagnostics(&mut self, now: f64) -> eon_core::diag::Badge {
        let roles = *self.theme.roles();
        let contrast_text = contrast_ratio(roles.on_surface, roles.surface_container);
        let contrast_var = contrast_ratio(roles.on_surface_variant, roles.surface_container);
        let pipeline_label = self
            .capture
            .as_ref()
            .map(|c| c.status().state)
            .unwrap_or("STOPPED");
        let audio_queue = self.audio.as_ref().map(|a| a.queue_len()).unwrap_or(0);
        let audio_dropped = self.audio.as_ref().map(|a| a.dropped()).unwrap_or(0);
        let cursor = self
            .shell
            .cursor_world
            .map(|p| (p.v.x, p.v.y, p.v.z))
            .unwrap_or((0.0, 0.0, -0.9));
        let vitals = Vitals {
            frame_age_ms: self.frame_age_ms,
            max_frame_age_ms: PipelineConfig::default().max_frame_age_ms as f32,
            chain_det: self.camera.camera_px_to_ndc_unit().determinant(),
            mirror_render: self.camera.mirror_x,
            mirror_tracker: self
                .last_packet
                .as_ref()
                .map(|p| p.mirror)
                .unwrap_or(self.camera.mirror_x),
            mirror_camera: self.camera.mirror_x,
            tracking_confidence: self.telemetry.confidence,
            hands_present: self.telemetry.hands,
            frame_ms: self.frame_ms_ema,
            target_ms: self.telemetry.target_ms.max(1.0),
            depth_m: self.telemetry.depth_m,
            cursor,
            audio_queue,
            audio_dropped,
            min_contrast: contrast_text.min(contrast_var),
            pipeline: pipeline_label,
        };
        let badge = self.diagnostics.check(&vitals, now);
        if badge.color_index() >= 2 {
            if self.cfg.panic_on_invariant {
                logln!("invariant failure (panic_on_invariant): {}", badge.detail);
                panic!("invariant failure: {}", badge.detail);
            }
            if self.frames_drawn % 120 == 0 {
                logln!("diag: {} — {}", badge.headline, badge.detail);
            }
        }
        badge
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        self.create_window(event_loop);
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::Occluded(hidden) => {
                self.occluded = hidden;
                logln!("window: occluded={hidden}");
            }
            WindowEvent::CloseRequested => {
                self.exit_reason = "window closed".into();
                event_loop.exit();
            }
            WindowEvent::Resized(size) => {
                if let Some(gpu) = self.gpu.as_mut() {
                    gpu.resize((size.width, size.height));
                }
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                if let Some(window) = self.window.as_ref() {
                    let s = window.inner_size();
                    if let Some(gpu) = self.gpu.as_mut() {
                        gpu.resize((s.width, s.height));
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                self.frame(event_loop);
            }
            WindowEvent::KeyboardInput { event: key, .. } => {
                // The ONLY key the shell listens to is Esc (quit the process).
                // Everything else — including every shell operation — is gesture
                // driven by design.
                if key.state == ElementState::Pressed {
                    if let Key::Named(NamedKey::Escape) = key.logical_key {
                        self.exit_reason = "escape pressed".into();
                        event_loop.exit();
                    } else {
                        self.ignored_pointer_events += 1;
                    }
                }
            }
            WindowEvent::MouseInput { .. }
            | WindowEvent::CursorMoved { .. }
            | WindowEvent::CursorEntered { .. }
            | WindowEvent::CursorLeft { .. }
            | WindowEvent::MouseWheel { .. }
            | WindowEvent::Touch(_)
            | WindowEvent::TouchpadPressure { .. } => {
                // Deliberately ignored: pointers and touch never move or open a
                // window in this shell. Counted so the inspector can prove it.
                self.ignored_pointer_events += 1;
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = self.window.as_ref() {
            window.request_redraw();
        }
    }

    fn suspended(&mut self, _event_loop: &ActiveEventLoop) {
        logln!("suspended");
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        let uptime = (self.now() - self.started_ms) / 1000.0;
        logln!(
            "exiting: {:.1}s, {} frames drawn ({:.0} fps avg), {} ignored pointer events, {} config issues",
            uptime,
            self.frames_drawn,
            if uptime > 0.1 { self.frames_drawn as f64 / uptime } else { 0.0 },
            self.ignored_pointer_events,
            self.cfg.issues.len()
        );
    }
}

/// Mean luma (0..1) of a canonical RGBA8 frame, sampled on a coarse grid.
fn mean_luma(rgba: &[u8]) -> f32 {
    if rgba.len() < 4 {
        return 0.0;
    }
    let step = (rgba.len() / 4096).max(4) & !3;
    let mut sum = 0.0f32;
    let mut n = 0.0f32;
    let mut i = 0usize;
    while i + 3 < rgba.len() {
        let r = rgba[i] as f32;
        let g = rgba[i + 1] as f32;
        let b = rgba[i + 2] as f32;
        sum += (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0;
        n += 1.0;
        i += step.max(4);
    }
    if n > 0.0 {
        sum / n
    } else {
        0.0
    }
}

fn hash_str(s: &str) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    for b in s.as_bytes() {
        h ^= *b as u32;
        h = h.wrapping_mul(16_777_619);
    }
    h
}
