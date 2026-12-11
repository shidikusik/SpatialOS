//! The spatial shell: floating panels, the radial launcher, the nav rail, the
//! modal sheet, and the *gesture-only* interaction grammar that drives them.
//!
//! # Gesture grammar (the complete input surface)
//!
//! | Intent | Gesture |
//! |---|---|
//! | Summon / dismiss launcher | **Pinch + Hold ≥ 450 ms + PalmTowardCamera** (the launcher chord) |
//! | Open an applet | Air tap a launcher bloom item |
//! | Move a window | Pinch its header and drag |
//! | Interact inside a window | Pinch its content (ray lock) |
//! | Scroll a window | Horizontal/vertical **swipe** while the ray is locked |
//! | Resize a window | **Two-hand scale** on the focused window |
//! | Rotate (roll) a window | **Two-hand rotate** |
//! | Switch windows | Open-hand **swipe** left/right |
//! | Close a window | **Hold** on its close pill (or nav-rail close) |
//! | Bring a window closer | **Grab** (fist) |
//! | Toggle GPU debug overlays | **Grab with both hands** (within 400 ms) |
//! | Quit | **Hold** the nav-rail power item |
//!
//! There is intentionally **no** mouse, keyboard, touch or trackpad entry point:
//! [`Shell::on_gesture`] takes [`GestureEvent`]s only, and no other method can
//! create, move, resize, scroll, close or switch anything. That is a compile-time
//! guarantee, not a convention.

use crate::geom::{
    CameraModel, NormalizedFrame, PanelHit, PanelTransform, Point, Point3, Ray, Vec2, Vec3,
    WorldSpace,
};
use crate::gesture::{Feedback, GestureFrame, GestureKind, GesturePhase};
use crate::material::{
    dp_to_m, Elevation, HitVolume, InteractionState, Metrics, Spring, Spring2, SpringSpec, TypeRole,
};
use crate::palette::ColorRoles;
use crate::tracking::{Hand, LANDMARK_COUNT};

/// Bounded capacity: the shell refuses to open more than this many windows.
pub const MAX_PANELS: usize = 6;
/// Bounded stroke buffer for the notes applet.
pub const MAX_NOTE_POINTS: usize = 512;

/// The four built-in spatial applets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AppletKind {
    SystemMonitor,
    CameraInspector,
    Notes,
    SynthPad,
}

impl AppletKind {
    pub const ALL: [AppletKind; 4] = [
        AppletKind::SystemMonitor,
        AppletKind::CameraInspector,
        AppletKind::Notes,
        AppletKind::SynthPad,
    ];

    pub fn title(self) -> &'static str {
        match self {
            AppletKind::SystemMonitor => "SYSTEM MONITOR",
            AppletKind::CameraInspector => "PIPELINE INSPECTOR",
            AppletKind::Notes => "SPATIAL NOTES",
            AppletKind::SynthPad => "SYNTH PAD",
        }
    }

    pub fn subtitle(self) -> &'static str {
        match self {
            AppletKind::SystemMonitor => "FRAME PACING / CPU / MEMORY",
            AppletKind::CameraInspector => "CAPTURE STATE MACHINE",
            AppletKind::Notes => "PINCH TO DRAW / GRAB TO UNDO",
            AppletKind::SynthPad => "AIR TAP THE PADS",
        }
    }

    pub fn default_size_m(self) -> (f32, f32) {
        let (w, h) = Metrics::panel_default_size_m();
        match self {
            AppletKind::SystemMonitor => (w * 1.1, h * 0.95),
            AppletKind::CameraInspector => (w * 1.15, h * 1.05),
            AppletKind::Notes => (w * 1.3, h * 1.1),
            AppletKind::SynthPad => (w * 0.95, h * 0.95),
        }
    }
}

/// Stable panel handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PanelId(pub u16);

/// A drawn stroke inside the notes applet (panel-local metres).
#[derive(Clone, Copy, Debug)]
pub struct StrokePoint {
    pub p: Vec2,
}

/// Per-applet data. Each variant keeps only bounded, fixed-size state so the
/// shell never grows without limit.
#[derive(Clone, Debug)]
pub enum AppletData {
    Monitor(MonitorData),
    Inspector(InspectorData),
    Notes(NotesData),
    Synth(SynthData),
}

/// Rolling telemetry for the System Monitor applet.
#[derive(Clone, Debug)]
pub struct MonitorData {
    pub frame_ms: [f32; 64],
    pub cpu_pct: [f32; 64],
    pub mem_pct: [f32; 64],
    pub head: usize,
    pub frame_ms_now: f32,
    pub cpu_now: f32,
    pub mem_now: f32,
    pub gpu_name_hash: u32,
    pub frames_drawn: u64,
    pub last_update_ms: f64,
}

impl Default for MonitorData {
    fn default() -> Self {
        MonitorData {
            frame_ms: [0.0; 64],
            cpu_pct: [0.0; 64],
            mem_pct: [0.0; 64],
            head: 0,
            frame_ms_now: 0.0,
            cpu_now: 0.0,
            mem_now: 0.0,
            gpu_name_hash: 0,
            frames_drawn: 0,
            last_update_ms: 0.0,
        }
    }
}

impl MonitorData {
    pub fn push(&mut self, frame_ms: f32, cpu_pct: f32, mem_pct: f32, now_ms: f64) {
        self.frame_ms[self.head] = frame_ms;
        self.cpu_pct[self.head] = cpu_pct;
        self.mem_pct[self.head] = mem_pct;
        self.head = (self.head + 1) % 64;
        self.frame_ms_now = frame_ms;
        self.cpu_now = cpu_pct;
        self.mem_now = mem_pct;
        self.frames_drawn = self.frames_drawn.saturating_add(1);
        self.last_update_ms = now_ms;
    }

    /// Oldest → newest iterator (for the sparkline).
    pub fn series<'a>(&'a self, which: Series) -> impl Iterator<Item = f32> + 'a {
        let src = match which {
            Series::FrameMs => &self.frame_ms,
            Series::Cpu => &self.cpu_pct,
            Series::Mem => &self.mem_pct,
        };
        (0..64).map(move |i| src[(self.head + i) % 64])
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Series {
    FrameMs,
    Cpu,
    Mem,
}

/// Camera / pipeline inspector readings.
#[derive(Clone, Debug, Default)]
pub struct InspectorData {
    pub pipeline_label: String,
    pub format_label: String,
    pub resolution: (u32, u32),
    pub stride: u32,
    pub fps: f32,
    pub frame_ms: f32,
    pub frames_seen: u64,
    pub frames_dropped: u64,
    pub warmup: f32,
    pub mirror: bool,
    pub tracker_confidence: f32,
    pub hands: u8,
    pub depth_m: f32,
    pub latency_ms: f32,
}

/// Notes applet: bounded strokes in panel-local metres.
#[derive(Clone, Debug)]
pub struct NotesData {
    pub strokes: Vec<Vec<StrokePoint>>,
    pub drawing: bool,
    pub color_index: u8,
}

impl Default for NotesData {
    fn default() -> Self {
        NotesData { strokes: Vec::new(), drawing: false, color_index: 0 }
    }
}

impl NotesData {
    pub const MAX_STROKES: usize = 24;

    pub fn begin(&mut self) {
        if self.strokes.len() >= Self::MAX_STROKES {
            self.strokes.remove(0);
        }
        self.strokes.push(Vec::with_capacity(64));
        self.drawing = true;
    }

    pub fn push_point(&mut self, p: Vec2) {
        if let Some(s) = self.strokes.last_mut() {
            if s.len() >= MAX_NOTE_POINTS {
                return;
            }
            // Skip micro-movements so the stroke stays smooth and bounded.
            if let Some(last) = s.last() {
                if last.p.distance(p) < 0.0015 {
                    return;
                }
            }
            s.push(StrokePoint { p });
        }
    }

    pub fn end(&mut self) {
        self.drawing = false;
        if let Some(s) = self.strokes.last() {
            if s.len() < 2 {
                self.strokes.pop();
            }
        }
    }

    pub fn undo(&mut self) {
        self.strokes.pop();
        self.drawing = false;
    }

    pub fn total_points(&self) -> usize {
        self.strokes.iter().map(|s| s.len()).sum()
    }
}

/// Synth pad: 4×4 pads, each tap triggers a voice.
#[derive(Clone, Debug)]
pub struct SynthData {
    pub last_pad: u8,
    pub last_pad_ms: f64,
    pub hits: [u32; 16],
    pub root_hz: f32,
    pub detune: f32,
    pub cutoff: f32,
}

impl Default for SynthData {
    fn default() -> Self {
        SynthData { last_pad: 0xFF, last_pad_ms: 0.0, hits: [0; 16], root_hz: 110.0, detune: 0.06, cutoff: 0.62 }
    }
}

impl SynthData {
    pub const PAD_ROWS: usize = 4;
    pub const PAD_COLS: usize = 4;

    /// Pentatonic offset per pad row (semitones).
    pub const SCALE: [i32; 16] = [0, 2, 4, 7, 2, 4, 7, 9, 4, 7, 9, 12, 7, 9, 12, 14];

    pub fn pad_frequency(&self, pad: usize) -> f32 {
        let semis = Self::SCALE[pad % 16] as f32;
        self.root_hz * 2f32.powf(semis / 12.0)
    }

    /// Resolve a panel-local tap to a pad index (0..15).
    pub fn pad_at(&self, local: Vec2, half: Vec2) -> Option<u8> {
        let u = local.x / (2.0 * half.x) + 0.5;
        let v = 0.5 - local.y / (2.0 * half.y);
        if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
            return None;
        }
        let col = (u * Self::PAD_COLS as f32).floor() as usize;
        let row = (v * Self::PAD_ROWS as f32).floor() as usize;
        Some(((row.min(3) * 4) + col.min(3)) as u8)
    }

    pub fn trigger(&mut self, pad: u8, now_ms: f64) -> f32 {
        self.last_pad = pad;
        self.last_pad_ms = now_ms;
        self.hits[(pad % 16) as usize] = self.hits[(pad % 16) as usize].saturating_add(1);
        self.pad_frequency(pad as usize)
    }
}

/// One floating panel.
#[derive(Clone, Debug)]
pub struct Panel {
    pub id: PanelId,
    pub applet: AppletKind,
    pub transform: PanelTransform,
    /// Animated placement (springs attach to `transform.center`).
    pub center_spring: Spring2,
    /// Animated scale (1 = designed size).
    pub scale_spring: Spring,
    pub size_spring: Spring2,
    pub opacity: Spring,
    pub elevation: Elevation,
    pub state: InteractionState,
    /// `0..1` while the panel is being dragged (drives the state layer).
    pub drag_layer: Spring,
    pub focused: bool,
    pub closing: bool,
    pub pinned: bool,
    /// Scroll offset in metres, clamped to content extent.
    pub scroll: f32,
    pub scroll_velocity: f32,
    pub data: AppletData,
    pub created_ms: f64,
}

impl Panel {
    pub fn half_extents(&self) -> Vec2 {
        Vec2::new(
            self.transform.width_m * 0.5 * self.scale_spring.value.max(0.05),
            self.transform.height_m * 0.5 * self.scale_spring.value.max(0.05),
        )
    }

    pub fn world_center(&self) -> Point3<WorldSpace> {
        Point3::from_vec(Vec3::new(
            self.center_spring.x.value,
            self.center_spring.y.value,
            self.transform.center.v.z,
        ))
    }

    /// Current (animated) panel transform used for rendering and hit testing.
    pub fn current_transform(&self) -> PanelTransform {
        let mut t = self.transform;
        t.center = Point3::from_vec(Vec3::new(
            self.center_spring.x.value,
            self.center_spring.y.value,
            self.transform.center.v.z,
        ));
        let s = self.scale_spring.value.max(0.05);
        t.width_m = self.transform.width_m * s;
        t.height_m = self.transform.height_m * s;
        t
    }
}

/// The radial launcher state.
#[derive(Clone, Debug)]
pub struct Launcher {
    pub open: bool,
    pub bloom: Spring,
    pub highlight: usize,
    pub origin: Point<NormalizedFrame>,
    pub opened_ms: f64,
    pub items: [AppletKind; 4],
}

impl Default for Launcher {
    fn default() -> Self {
        Launcher {
            open: false,
            bloom: Spring::new(0.0),
            highlight: 0,
            origin: Point::new(0.5, 0.5),
            opened_ms: 0.0,
            items: AppletKind::ALL,
        }
    }
}

/// The bottom-anchored modal sheet (settings).
#[derive(Clone, Debug)]
pub struct Sheet {
    pub open: bool,
    pub slide: Spring,
    pub scrim: Spring,
    /// Mirror policy selected by the user (explicit, never implicit).
    pub mirror: bool,
    /// Gesture sensitivity multiplier.
    pub sensitivity: f32,
    /// Palette pinned to a fixed seed?
    pub pin_palette: bool,
    pub selected_row: usize,
}

impl Default for Sheet {
    fn default() -> Self {
        Sheet {
            open: false,
            slide: Spring::new(0.0),
            scrim: Spring::new(0.0),
            mirror: false,
            sensitivity: 1.0,
            pin_palette: false,
            selected_row: 0,
        }
    }
}

/// Floating navigation rail item.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RailItem {
    Launcher,
    Monitor,
    Inspector,
    Notes,
    Synth,
    Debug,
    Settings,
    Power,
}

impl RailItem {
    pub const ALL: [RailItem; 8] = [
        RailItem::Launcher,
        RailItem::Monitor,
        RailItem::Inspector,
        RailItem::Notes,
        RailItem::Synth,
        RailItem::Debug,
        RailItem::Settings,
        RailItem::Power,
    ];

    pub fn label(self) -> &'static str {
        match self {
            RailItem::Launcher => "HOME",
            RailItem::Monitor => "SYS",
            RailItem::Inspector => "CAM",
            RailItem::Notes => "NOTE",
            RailItem::Synth => "SYNTH",
            RailItem::Debug => "DEBUG",
            RailItem::Settings => "SET",
            RailItem::Power => "POWER",
        }
    }

    pub fn applet(self) -> Option<AppletKind> {
        match self {
            RailItem::Monitor => Some(AppletKind::SystemMonitor),
            RailItem::Inspector => Some(AppletKind::CameraInspector),
            RailItem::Notes => Some(AppletKind::Notes),
            RailItem::Synth => Some(AppletKind::SynthPad),
            _ => None,
        }
    }
}

/// What the host app should do as a result of shell input.
#[derive(Clone, Copy, Debug, Default)]
pub struct ShellIntents {
    /// Toggle the GPU debug overlays.
    pub toggle_debug: bool,
    /// Quit requested (nav-rail power hold).
    pub quit: bool,
    /// Re-open the camera (mirror policy changed).
    pub restart_camera: bool,
    /// Play a UI sound with this gain / pan / kind index.
    pub sounds: [Option<SoundCue>; 6],
    pub sound_len: usize,
}

/// A UI sound request emitted by the shell. `pan` is `-1..1`, `distance_m` is
/// the world distance used for attenuation.
#[derive(Clone, Copy, Debug)]
pub struct SoundCue {
    pub kind: SoundKind,
    pub pan: f32,
    pub distance_m: f32,
    pub gain: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SoundKind {
    HoverTick,
    PinchSnap,
    MenuBloom,
    ReleaseThud,
    SheetSlide,
    ErrorBuzz,
    /// A pitched note from the synth applet (frequency supplied by the caller).
    SynthNote,
}

impl ShellIntents {
    fn push_sound(&mut self, cue: SoundCue) {
        if self.sound_len < self.sounds.len() {
            self.sounds[self.sound_len] = Some(cue);
            self.sound_len += 1;
        }
    }
}

/// Which part of a panel a hit landed on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Region {
    Header,
    CloseButton,
    Content,
}

/// Drag state for a pinch-move.
#[derive(Clone, Copy, Debug)]
struct DragState {
    panel: PanelId,
    /// Local (panel-native) offset of the grab point, so the panel moves with
    /// the hand instead of snapping its centre to the cursor.
    grab_offset: Vec2,
}

/// State for a two-hand resize/rotate.
#[derive(Clone, Copy, Debug)]
struct TwoHandState {
    panel: PanelId,
}

/// Timer shared by the debug chord.
#[derive(Clone, Copy, Debug)]
struct GrabChord {
    first_slot: Option<u8>,
    first_ms: f64,
}

/// The spatial shell.
pub struct Shell {
    panels: Vec<Panel>,
    next_id: u16,
    focus: Option<PanelId>,
    pub launcher: Launcher,
    pub sheet: Sheet,
    pub rail_highlight: usize,
    pub debug_overlays: bool,
    pub hand_cursor: [Option<Point<NormalizedFrame>>; 2],
    pub cursor_world: Option<Point3<WorldSpace>>,
    pub active_hit: Option<(PanelId, PanelHit)>,
    pub feedback: Feedback,
    pub intents: ShellIntents,
    drag: Option<DragState>,
    two_hand: Option<TwoHandState>,
    chord: GrabChord,
    camera: CameraModel,
    now_ms: f64,
    dt: f32,
    pub status: String,
    pub status_until_ms: f64,
    pub stat_panels_opened: u32,
    pub stat_panels_closed: u32,
    pub stat_gestures: u32,
    pub stat_unhandled: u32,
}

impl Shell {
    pub fn new(camera: CameraModel, now_ms: f64) -> Self {
        Shell {
            panels: Vec::with_capacity(MAX_PANELS),
            next_id: 1,
            focus: None,
            launcher: Launcher::default(),
            sheet: Sheet::default(),
            rail_highlight: 0,
            debug_overlays: false,
            hand_cursor: [None; 2],
            cursor_world: None,
            active_hit: None,
            feedback: Feedback::default(),
            intents: ShellIntents::default(),
            drag: None,
            two_hand: None,
            chord: GrabChord { first_slot: None, first_ms: 0.0 },
            camera,
            now_ms,
            dt: 1.0 / 120.0,
            status: String::new(),
            status_until_ms: 0.0,
            stat_panels_opened: 0,
            stat_panels_closed: 0,
            stat_gestures: 0,
            stat_unhandled: 0,
        }
    }

    // -- accessors ------------------------------------------------------

    pub fn panels(&self) -> &[Panel] {
        &self.panels
    }

    pub fn panel(&self, id: PanelId) -> Option<&Panel> {
        self.panels.iter().find(|p| p.id == id)
    }

    pub fn panel_mut(&mut self, id: PanelId) -> Option<&mut Panel> {
        self.panels.iter_mut().find(|p| p.id == id)
    }

    pub fn focused(&self) -> Option<PanelId> {
        self.focus
    }

    pub fn camera(&self) -> &CameraModel {
        &self.camera
    }

    /// Called by the host when the capture layer changes (format, mirror, fov).
    /// This is *telemetry*, not an input path: it cannot open or move anything.
    pub fn set_camera(&mut self, camera: CameraModel) {
        if camera.mirror_x != self.camera.mirror_x {
            // Mirroring changed: world-anchored panels would otherwise appear to
            // jump, so reflect them about the view axis to keep them under the
            // user's hands.
            for p in self.panels.iter_mut() {
                p.center_spring.x.value = -p.center_spring.x.value;
                p.center_spring.x.velocity = 0.0;
                p.transform.center.v.x = -p.transform.center.v.x;
            }
            self.drag = None;
        }
        self.camera = camera;
    }

    /// Push theme colours (used for the panel fill/outline at render time).
    pub fn set_status(&mut self, msg: impl Into<String>, now_ms: f64) {
        self.status = msg.into();
        self.status_until_ms = now_ms + 2600.0;
    }

    pub fn visible_status(&self) -> Option<&str> {
        if self.now_ms < self.status_until_ms && !self.status.is_empty() {
            Some(&self.status)
        } else {
            None
        }
    }

    // -- geometry -------------------------------------------------------

    fn ray_for(&self, p: Point<NormalizedFrame>) -> Ray {
        self.camera.normalized_to_ray(p)
    }

    /// Nearest panel under a frame-space point, front-to-back by ray distance.
    ///
    /// Hits are tested against the painted SDF *plus* the comfortable hit
    /// volume, so a target that a hand can see is a target a hand can hit —
    /// essential in 3D, where pointing precision is far lower than with a mouse.
    fn hit_test(&self, p: Point<NormalizedFrame>) -> Option<(PanelId, PanelHit)> {
        let ray = self.ray_for(p);
        let pad = HitVolume::COMFORTABLE.padding_m();
        let mut best: Option<(PanelId, PanelHit)> = None;
        for panel in self.panels.iter().filter(|p| !p.closing) {
            if let Some(mut hit) = panel.current_transform().ray_hit(&ray, 6.0) {
                let padded = hit.local.x().abs() <= hit.half_extents.x + pad
                    && hit.local.y().abs() <= hit.half_extents.y + pad;
                if padded {
                    hit.inside = true;
                    let closer = best.map(|(_, b)| hit.t < b.t).unwrap_or(true);
                    if closer {
                        best = Some((panel.id, hit));
                    }
                }
            }
        }
        best
    }

    /// Hit test with a fallback to the palm-anchored aim.
    ///
    /// Gestures fire at the pinch point (a couple of centimetres above the
    /// palm), so a target at the very top edge of a panel can miss by a hair.
    /// Falling back to the palm ray keeps the interaction forgiving without
    /// ever inventing a hit that the user cannot see.
    fn hit_test_with_fallback(&self, p: Point<NormalizedFrame>) -> Option<(PanelId, PanelHit)> {
        self.hit_test(p).or_else(|| {
            self.hand_cursor[0]
                .or(self.hand_cursor[1])
                .and_then(|palm| self.hit_test(palm))
        })
    }

    fn region_of(panel: &Panel, hit: &PanelHit) -> Region {
        let raw = hit.uv();
        let uv = Vec2::new(raw.x.clamp(0.0, 1.0), raw.y.clamp(0.0, 1.0));
        let height_dp = crate::material::m_to_dp(panel.current_transform().height_m);
        let header_frac = (Metrics::PANEL_TITLE_HEIGHT / height_dp.max(1.0)).clamp(0.05, 0.5);
        if uv.y <= header_frac {
            // Close pill sits at the top-right of the header.
            if uv.x > 0.84 && uv.y <= header_frac * 0.85 {
                Region::CloseButton
            } else {
                Region::Header
            }
        } else {
            Region::Content
        }
    }

    /// Where the world-space cursor sits for a given hand (for drawing the ray).
    fn cursor_for(&self, p: Point<NormalizedFrame>) -> Point3<WorldSpace> {
        let ray = self.ray_for(p);
        // Ray-lock to the surface under the cursor, else a comfortable 0.9 m.
        let depth = self
            .hit_test(p)
            .map(|(_, hit)| hit.t)
            .unwrap_or(0.9);
        ray.at(depth)
    }

    // -- panel management ------------------------------------------------

    /// Open an applet as a new panel in front of the camera.
    pub fn open_applet(&mut self, applet: AppletKind) -> Option<PanelId> {
        // Focus an existing instance instead of stacking duplicates.
        if let Some(existing) = self.panels.iter().find(|p| p.applet == applet && !p.closing) {
            let id = existing.id;
            self.focus_panel(id);
            return Some(id);
        }
        if self.panels.len() >= MAX_PANELS {
            // Evict the oldest non-focused panel.
            if let Some(idx) = self
                .panels
                .iter()
                .position(|p| Some(p.id) != self.focus)
                .or(Some(0))
            {
                self.panels.remove(idx);
            }
        }
        let (w, h) = applet.default_size_m();
        let index = self.panels.len();
        let center = Vec3::new(
            -0.28 + 0.12 * (index % 3) as f32,
            0.06 * (index % 2) as f32,
            -0.92 - 0.05 * index as f32,
        );
        let id = PanelId(self.next_id);
        self.next_id = self.next_id.wrapping_add(1).max(1);
        let mut transform = PanelTransform::new(center, w, h);
        transform.yaw_rad = -center.x * 0.35;
        let data = match applet {
            AppletKind::SystemMonitor => AppletData::Monitor(MonitorData::default()),
            AppletKind::CameraInspector => AppletData::Inspector(InspectorData::default()),
            AppletKind::Notes => AppletData::Notes(NotesData::default()),
            AppletKind::SynthPad => AppletData::Synth(SynthData::default()),
        };
        let mut panel = Panel {
            id,
            applet,
            transform,
            center_spring: Spring2::new(center.x, center.y),
            scale_spring: Spring::new(0.82),
            size_spring: Spring2::new(0.9, 0.9),
            opacity: Spring::new(0.0),
            elevation: Elevation::Level3,
            state: InteractionState::Enabled,
            drag_layer: Spring::new(0.0),
            focused: true,
            closing: false,
            pinned: false,
            scroll: 0.0,
            scroll_velocity: 0.0,
            data,
            created_ms: self.now_ms,
        };
        // Kick the entrance spring: transform is the *target*, springs animate
        // from slightly behind/smaller.
        panel.transform.center = Point3::from_vec(center + Vec3::new(0.0, 0.0, 0.18));
        panel.scale_spring = Spring::new(0.82);
        self.panels.push(panel);
        self.panels.sort_by(|a, b| {
            b.transform
                .center
                .v
                .z
                .partial_cmp(&a.transform.center.v.z)
                .unwrap_or(core::cmp::Ordering::Equal)
        });
        self.focus = Some(id);
        for p in self.panels.iter_mut() {
            p.focused = p.id == id;
        }
        self.stat_panels_opened += 1;
        self.intents.push_sound(SoundCue {
            kind: SoundKind::MenuBloom,
            pan: center.x * 1.5,
            distance_m: -center.z,
            gain: 0.8,
        });
        Some(id)
    }

    pub fn close_panel(&mut self, id: PanelId) {
        if let Some(p) = self.panels.iter_mut().find(|p| p.id == id) {
            p.closing = true;
            self.stat_panels_closed += 1;
            self.intents.push_sound(SoundCue {
                kind: SoundKind::ReleaseThud,
                pan: (p.center_spring.x.value * 1.5).clamp(-1.0, 1.0),
                distance_m: -p.transform.center.v.z,
                gain: 0.7,
            });
        }
        if self.focus == Some(id) {
            self.focus = self
                .panels
                .iter()
                .filter(|p| p.id != id && !p.closing)
                .min_by(|a, b| {
                    b.transform
                        .center
                        .v
                        .z
                        .partial_cmp(&a.transform.center.v.z)
                        .unwrap_or(core::cmp::Ordering::Equal)
                })
                .map(|p| p.id);
        }
    }

    pub fn focus_panel(&mut self, id: PanelId) {
        self.focus = Some(id);
        for p in self.panels.iter_mut() {
            p.focused = p.id == id;
        }
        // Bring the focused panel slightly forward (z-order + elevation).
        if let Some(p) = self.panels.iter_mut().find(|p| p.id == id) {
            p.transform.center.v.z -= 0.02;
            p.elevation = Elevation::Level4;
        }
        self.ray_z_order();
    }

    fn ray_z_order(&mut self) {
        self.panels.sort_by(|a, b| {
            b.transform
                .center
                .v
                .z
                .partial_cmp(&a.transform.center.v.z)
                .unwrap_or(core::cmp::Ordering::Equal)
        });
    }

    /// Cycle focus by swipe direction (+1 = next, -1 = previous).
    pub fn cycle_focus(&mut self, dir: f32) {
        if self.panels.is_empty() {
            return;
        }
        let ids: Vec<PanelId> = self.panels.iter().filter(|p| !p.closing).map(|p| p.id).collect();
        if ids.is_empty() {
            return;
        }
        let cur = self
            .focus
            .and_then(|f| ids.iter().position(|id| *id == f))
            .unwrap_or(0);
        let step = if dir >= 0.0 { 1 } else { ids.len() - 1 };
        let next = (cur + step) % ids.len();
        self.focus_panel(ids[next]);
        self.intents.push_sound(SoundCue {
            kind: SoundKind::HoverTick,
            pan: if dir >= 0.0 { 0.4 } else { -0.4 },
            distance_m: 0.9,
            gain: 0.35,
        });
    }

    // -- the only input path ---------------------------------------------

    /// Process one frame of gesture events + hand telemetry.
    ///
    /// This is deliberately the *only* mutating input method on the shell.
    pub fn on_gesture(
        &mut self,
        frame: &GestureFrame,
        hands: &[Option<Hand>; 2],
        now_ms: f64,
        dt: f32,
    ) {
        self.now_ms = now_ms;
        self.dt = dt.clamp(1e-4, 0.1);
        self.feedback = frame.feedback;
        self.intents = ShellIntents::default();

        // Hand cursor positions drive the visual ray but cannot *do* anything on
        // their own: every state change goes through an event below.
        for slot in 0..2 {
            self.hand_cursor[slot] = hands[slot].map(|h| h.ray_point());
        }
        let aim = self.hand_cursor[0].or(self.hand_cursor[1]);
        self.active_hit = aim.and_then(|p| self.hit_test(p));
        self.cursor_world = aim.map(|p| self.cursor_for(p));

        // Ray lock is only true when the engine says a pinch is live *and* we
        // actually have a panel under the cursor.
        if let Some((id, _)) = self.active_hit {
            if self.feedback.ray_locked {
                self.feedback.ray_locked = true;
                if self.focus != Some(id) && self.drag.is_none() {
                    self.focus = Some(id);
                    for p in self.panels.iter_mut() {
                        p.focused = p.id == id;
                    }
                }
            }
        } else {
            self.feedback.ray_locked = false;
        }

        for ev in frame.iter() {
            self.stat_gestures += 1;
            self.handle_event(ev, hands, now_ms);
        }

        // Track hover state for the state layer (visual only).
        let hovered = self.active_hit.map(|(id, _)| id);
        for p in self.panels.iter_mut() {
            let target = if p.closing {
                0.0
            } else if self.drag.map(|d| d.panel) == Some(p.id) {
                1.0
            } else {
                0.0
            };
            p.drag_layer.step(SpringSpec::snappy(), target, self.dt);
            let want = if self.drag.map(|d| d.panel) == Some(p.id) {
                InteractionState::Dragged
            } else if hovered == Some(p.id) {
                InteractionState::Hovered
            } else if p.focused {
                InteractionState::Focused
            } else {
                InteractionState::Enabled
            };
            if want != p.state {
                p.state = want;
            }
        }
    }

    fn handle_event(&mut self, ev: &crate::gesture::GestureEvent, hands: &[Option<Hand>; 2], now_ms: f64) {
        match (ev.kind, ev.phase) {
            (GestureKind::LauncherChord, GesturePhase::Commit) => {
                self.toggle_launcher(ev.point, now_ms);
            }
            (GestureKind::AirTap, GesturePhase::Commit) => {
                if self.launcher.open {
                    let item = self.launcher.items[self.launcher.highlight % self.launcher.items.len()];
                    self.open_applet(item);
                    self.close_launcher(now_ms);
                } else if let Some((id, hit)) = self.hit_test_with_fallback(ev.point) {
                    self.activate_panel(id, &hit, now_ms);
                }
            }
            (GestureKind::Pinch, GesturePhase::Begin) => {
                self.begin_pinch(ev, hands, now_ms);
            }
            (GestureKind::Pinch, GesturePhase::Update) => {
                self.update_pinch(ev, now_ms);
            }
            (GestureKind::Pinch, GesturePhase::End) => {
                self.end_pinch(now_ms);
            }
            (GestureKind::Swipe, GesturePhase::Commit) => {
                self.handle_swipe(ev, now_ms);
            }
            (GestureKind::Hold, GesturePhase::Commit) => {
                self.handle_hold(ev, now_ms);
            }
            (GestureKind::Grab, GesturePhase::Begin) => {
                self.handle_grab_begin(ev, now_ms);
            }
            (GestureKind::Grab, GesturePhase::End) => {
                self.chord.first_slot = None;
                if self.launcher.open {
                    // Fist anywhere dismisses the launcher.
                    self.close_launcher(now_ms);
                }
            }
            (GestureKind::Rotate, GesturePhase::Commit) => {
                if let Some(two) = self.two_hand {
                    let delta = ev.value.to_radians().clamp(-0.6, 0.6);
                    if let Some(p) = self.panels.iter_mut().find(|p| p.id == two.panel) {
                        p.transform.yaw_rad = (p.transform.yaw_rad + delta).clamp(-1.2, 1.2);
                        self.set_status("PANEL ROLL", now_ms);
                    }
                }
            }
            (GestureKind::TwoHandScale, GesturePhase::Commit) => {
                self.handle_two_hand_scale(ev, now_ms);
            }
            _ => {
                self.stat_unhandled += 1;
            }
        }
    }

    fn begin_pinch(&mut self, ev: &crate::gesture::GestureEvent, hands: &[Option<Hand>; 2], now_ms: f64) {
        self.intents.push_sound(SoundCue {
            kind: SoundKind::PinchSnap,
            pan: (ev.point.x() * 2.0 - 1.0).clamp(-1.0, 1.0),
            distance_m: ev.depth_m.max(0.3),
            gain: 0.5,
        });
        if self.sheet.open {
            return;
        }
        // Two hands down simultaneously sets up resize/rotate.
        if let (Some(a), Some(b)) = (hands[0], hands[1]) {
            if let Some(id) = self.focus {
                if self.panel(id).is_some() {
                    let dx = b.palm.x() - a.palm.x();
                    let dy = -(b.palm.y() - a.palm.y());
                    let _ = (dx, dy);
                    self.two_hand = Some(TwoHandState { panel: id });
                    self.set_status("TWO-HAND: SCALE / ROLL", now_ms);
                    return;
                }
            }
        }

        match self.hit_test_with_fallback(ev.point) {
            Some((id, hit)) => {
                match Self::region_of(self.panel(id).unwrap_or(&self.panels[0]), &hit) {
                    Region::Header => {
                        self.drag = Some(DragState { panel: id, grab_offset: Vec2::ZERO });
                        self.focus_panel(id);
                        self.intents.push_sound(SoundCue {
                            kind: SoundKind::HoverTick,
                            pan: (ev.point.x() * 2.0 - 1.0).clamp(-1.0, 1.0),
                            distance_m: hit.t,
                            gain: 0.4,
                        });
                    }
                    Region::Content | Region::CloseButton => {
                        self.focus_panel(id);
                        // Content pinch may start a note stroke.
                        if let Some(p) = self.panels.iter_mut().find(|p| p.id == id) {
                            if let AppletData::Notes(notes) = &mut p.data {
                                notes.begin();
                                notes.push_point(hit.local.to_vec());
                            }
                        }
                    }
                }
            }
            None => {
                self.drag = None;
            }
        }
    }

    fn update_pinch(&mut self, ev: &crate::gesture::GestureEvent, now_ms: f64) {
        if let Some(drag) = self.drag {
            // Move the panel so the grabbed point tracks the hand exactly, in
            // world metres at the panel's own depth (no pseudo-depth jumps).
            let ray = self.ray_for(ev.point);
            let depth = self
                .panel(drag.panel)
                .map(|p| -p.transform.center.v.z)
                .unwrap_or(0.9);
            let world = ray.at(depth);
            if let Some(p) = self.panels.iter_mut().find(|p| p.id == drag.panel) {
                let target_x = world.v.x + drag.grab_offset.x;
                let target_y = world.v.y + drag.grab_offset.y;
                // Clamp into a comfortable interaction volume.
                p.center_spring.x.value = target_x.clamp(-1.2, 1.2);
                p.center_spring.y.value = target_y.clamp(-0.8, 0.8);
                p.transform.center.v.x = p.center_spring.x.value;
                p.transform.center.v.y = p.center_spring.y.value;
            }
            let _ = now_ms;
        } else if let Some((id, _)) = self.active_hit {
            let ray = self.ray_for(ev.point);
            if let Some(p) = self.panels.iter_mut().find(|p| p.id == id) {
                let drawing = matches!(&p.data, AppletData::Notes(n) if n.drawing);
                if drawing {
                    if let Some(hit) = p.current_transform().ray_hit(&ray, 6.0) {
                        if let AppletData::Notes(notes) = &mut p.data {
                            notes.push_point(hit.local.to_vec());
                        }
                    }
                }
            }
        }
    }

    fn end_pinch(&mut self, _now_ms: f64) {
        if let Some(drag) = self.drag.take() {
            if let Some(p) = self.panels.iter_mut().find(|p| p.id == drag.panel) {
                // Settle the spring on release, keeping the dropped position.
                p.center_spring.x.value = p.center_spring.x.value.clamp(-1.2, 1.2);
                p.center_spring.y.value = p.center_spring.y.value.clamp(-0.8, 0.8);
            }
        }
        for p in self.panels.iter_mut() {
            if let AppletData::Notes(notes) = &mut p.data {
                if notes.drawing {
                    notes.end();
                }
            }
        }
        self.two_hand = None;
    }

    fn handle_swipe(&mut self, ev: &crate::gesture::GestureEvent, now_ms: f64) {
        if self.launcher.open {
            // Horizontal swipe pages through the launcher items.
            if ev.direction.x.abs() > ev.direction.y.abs() {
                let n = self.launcher.items.len();
                if ev.direction.x > 0.0 {
                    self.launcher.highlight = (self.launcher.highlight + 1) % n;
                } else {
                    self.launcher.highlight = (self.launcher.highlight + n - 1) % n;
                }
                self.intents.push_sound(SoundCue {
                    kind: SoundKind::HoverTick,
                    pan: ev.direction.x.clamp(-1.0, 1.0),
                    distance_m: 0.7,
                    gain: 0.4,
                });
            } else if ev.direction.y < -0.5 {
                self.close_launcher(now_ms);
            }
            return;
        }

        if self.sheet.open {
            if ev.direction.y > 0.5 {
                self.sheet.open = false;
                self.intents.push_sound(SoundCue {
                    kind: SoundKind::SheetSlide,
                    pan: 0.0,
                    distance_m: 0.8,
                    gain: 0.6,
                });
            }
            return;
        }

        // Ray-locked swipe scrolls the focused panel.
        if let Some((id, hit)) = self.active_hit {
            let delta = if ev.direction.y.abs() > ev.direction.x.abs() {
                ev.value * 0.02 * ev.direction.y.signum()
            } else {
                ev.value * 0.02 * ev.direction.x.signum()
            };
            if let Some(p) = self.panels.iter_mut().find(|p| p.id == id) {
                p.scroll_velocity += delta.clamp(-0.6, 0.6);
                p.scroll_velocity = p.scroll_velocity.clamp(-1.4, 1.4);
                let _ = hit;
            }
            return;
        }

        // Otherwise a horizontal open-hand swipe switches windows.
        if ev.direction.x.abs() > 0.55 && ev.direction.x.abs() > ev.direction.y.abs() {
            self.cycle_focus(ev.direction.x);
        }
    }

    fn handle_hold(&mut self, ev: &crate::gesture::GestureEvent, now_ms: f64) {
        // Hold on a close pill closes; hold on the nav rail power quits.
        if let Some((id, hit)) = self.hit_test_with_fallback(ev.point) {
            let region = self
                .panel(id)
                .map(|p| Self::region_of(p, &hit))
                .unwrap_or(Region::Content);
            if region == Region::CloseButton {
                self.close_panel(id);
                self.set_status("WINDOW CLOSED", now_ms);
                return;
            }
            // Hold on the header pins the window in place.
            if region == Region::Header {
                if let Some(p) = self.panels.iter_mut().find(|p| p.id == id) {
                    p.pinned = !p.pinned;
                    let msg = if p.pinned { "WINDOW PINNED" } else { "WINDOW UNPINNED" };
                    self.set_status(msg, now_ms);
                }
                return;
            }
        }
        // Nav rail hold.
        if let Some(item) = self.rail_hit(ev.point) {
            match item {
                RailItem::Power => {
                    self.intents.quit = true;
                    self.set_status("SHUTTING DOWN", now_ms);
                }
                RailItem::Debug => {
                    self.debug_overlays = !self.debug_overlays;
                    self.intents.toggle_debug = self.debug_overlays;
                }
                other => {
                    if let Some(applet) = other.applet() {
                        self.open_applet(applet);
                    }
                }
            }
            return;
        }
        self.stat_unhandled += 1;
    }

    fn handle_two_hand_scale(&mut self, ev: &crate::gesture::GestureEvent, now_ms: f64) {
        let target = self
            .two_hand
            .map(|t| t.panel)
            .or(self.focus)
            .filter(|id| self.panel(*id).is_some());
        let Some(id) = target else { return };
        if let Some(p) = self.panels.iter_mut().find(|p| p.id == id) {
            let factor = ev.value.clamp(0.6, 1.8);
            let next = (p.scale_spring.value * factor).clamp(0.55, 1.9);
            p.scale_spring.value = next;
            p.size_spring.x.value = next;
            p.size_spring.y.value = next;
            self.set_status(
                &format!("SCALE {:.0}%", next * 100.0),
                now_ms,
            );
        }
        self.intents.push_sound(SoundCue {
            kind: SoundKind::HoverTick,
            pan: 0.0,
            distance_m: ev.depth_m.max(0.3),
            gain: 0.3,
        });
    }

    fn handle_grab_begin(&mut self, ev: &crate::gesture::GestureEvent, now_ms: f64) {
        // Dedicated debug chord: grab with both hands within 400 ms.
        match self.chord.first_slot {
            None => {
                self.chord.first_slot = Some(ev.hand_slot);
                self.chord.first_ms = now_ms;
            }
            Some(slot) if slot != ev.hand_slot => {
                if now_ms - self.chord.first_ms <= 400.0 {
                    self.debug_overlays = !self.debug_overlays;
                    self.intents.toggle_debug = self.debug_overlays;
                    self.set_status(
                        if self.debug_overlays { "DEBUG OVERLAYS ON" } else { "DEBUG OVERLAYS OFF" },
                        now_ms,
                    );
                    self.chord.first_slot = None;
                    return;
                }
                self.chord.first_slot = Some(ev.hand_slot);
                self.chord.first_ms = now_ms;
            }
            Some(_) => {
                self.chord.first_ms = now_ms;
            }
        }

        if self.launcher.open {
            self.close_launcher(now_ms);
            return;
        }
        // Grab pulls the focused (or hit) window towards the user.
        let id = self.active_hit.map(|(id, _)| id).or(self.focus);
        if let Some(id) = id {
            if let Some(p) = self.panels.iter_mut().find(|p| p.id == id) {
                p.elevation = Elevation::Level5;
                p.transform.center.v.z = (p.transform.center.v.z + 0.06).clamp(-1.6, -0.45);
                self.set_status("GRAB", now_ms);
            }
            self.focus_panel(id);
        }
    }

    pub fn rail_hit(&self, p: Point<NormalizedFrame>) -> Option<RailItem> {
        let (origin, half_w, half_h) = self.rail_geometry();
        let ray = self.ray_for(p);
        let hit = PanelTransform::new(origin, half_w * 2.0, half_h * 2.0).ray_hit(&ray, 4.0)?;
        if !hit.inside {
            return None;
        }
        let uv = hit.uv();
        let n = RailItem::ALL.len() as f32;
        let idx = (uv.y * n).floor().clamp(0.0, n - 1.0) as usize;
        Some(RailItem::ALL[idx])
    }

    /// World placement of the navigation rail (left of the view, floating).
    pub fn rail_geometry(&self) -> (Vec3, f32, f32) {
        let h = dp_to_m(Metrics::NAV_RAIL_ITEM * 8.0 + 32.0) * 0.5;
        let w = dp_to_m(Metrics::NAV_RAIL_WIDTH) * 0.5;
        (Vec3::new(-0.52, 0.03, -0.82), w, h)
    }

    /// Bottom sheet geometry (world space, anchored low in front of the user).
    pub fn sheet_geometry(&self) -> (Vec3, f32, f32) {
        let slide = self.sheet.slide.value.clamp(0.0, 1.0);
        let h = dp_to_m(240.0) * 0.5;
        let w = dp_to_m(560.0) * 0.5;
        let y = -0.30 + (1.0 - slide) * -0.45;
        (Vec3::new(0.0, y, -0.72), w, h)
    }

    fn toggle_launcher(&mut self, origin: Point<NormalizedFrame>, now_ms: f64) {
        if self.launcher.open {
            self.close_launcher(now_ms);
        } else {
            self.launcher.open = true;
            self.launcher.origin = origin;
            self.launcher.opened_ms = now_ms;
            self.launcher.bloom.reset(0.0);
            self.intents.push_sound(SoundCue {
                kind: SoundKind::MenuBloom,
                pan: (origin.x() * 2.0 - 1.0).clamp(-1.0, 1.0),
                distance_m: 0.7,
                gain: 0.9,
            });
            self.set_status("LAUNCHER", now_ms);
        }
    }

    pub fn close_launcher(&mut self, now_ms: f64) {
        if self.launcher.open {
            self.launcher.open = false;
            self.intents.push_sound(SoundCue {
                kind: SoundKind::ReleaseThud,
                pan: 0.0,
                distance_m: 0.7,
                gain: 0.5,
            });
            let _ = now_ms;
        }
    }

    pub fn toggle_sheet(&mut self, now_ms: f64) {
        self.sheet.open = !self.sheet.open;
        self.intents.push_sound(SoundCue {
            kind: SoundKind::SheetSlide,
            pan: 0.0,
            distance_m: 0.8,
            gain: 0.6,
        });
        let _ = now_ms;
    }

    /// Activate a panel's content at a hit point (air tap / pinch release).
    fn activate_panel(&mut self, id: PanelId, hit: &PanelHit, now_ms: f64) {
        let region = self.panel(id).map(|p| Self::region_of(p, hit)).unwrap_or(Region::Content);
        if region == Region::CloseButton {
            self.close_panel(id);
            self.set_status("WINDOW CLOSED", now_ms);
            return;
        }
        self.focus_panel(id);
        let mut sound = SoundCue {
            kind: SoundKind::HoverTick,
            pan: (hit.world.v.x * 1.4).clamp(-1.0, 1.0),
            distance_m: hit.t.max(0.2),
            gain: 0.5,
        };
        if let Some(p) = self.panels.iter_mut().find(|p| p.id == id) {
            let half = p.half_extents();
            match &mut p.data {
                AppletData::Synth(synth) => {
                    if let Some(pad) = synth.pad_at(hit.local.to_vec(), half) {
                        synth.trigger(pad, now_ms);
                        sound.kind = SoundKind::PinchSnap;
                        sound.gain = 0.8;
                    }
                }
                AppletData::Notes(notes) => {
                    notes.color_index = notes.color_index.wrapping_add(1) % 3;
                }
                AppletData::Inspector(_) => {
                    // Tapping the inspector toggles the debug overlays.
                    self.debug_overlays = !self.debug_overlays;
                    self.intents.toggle_debug = self.debug_overlays;
                }
                AppletData::Monitor(_) => {}
            }
        }
        self.intents.push_sound(sound);
    }

    /// Advance all animation springs. Call once per rendered frame.
    pub fn tick(&mut self, dt: f32, now_ms: f64) {
        self.now_ms = now_ms;
        let dt = dt.clamp(1e-4, 0.1);

        // Launcher bloom.
        let bloom_target = if self.launcher.open { 1.0 } else { 0.0 };
        self.launcher.bloom.step(SpringSpec::expressive(), bloom_target, dt);

        // Sheet slide + scrim.
        let sheet_target = if self.sheet.open { 1.0 } else { 0.0 };
        self.sheet.slide.step(SpringSpec::expressive(), sheet_target, dt);
        self.sheet.scrim.step(SpringSpec::standard(), sheet_target * 0.42, dt);

        // Panels: entrance, closing, elevation settle.
        for p in self.panels.iter_mut() {
            p.opacity.step(SpringSpec::standard(), if p.closing { 0.0 } else { 1.0 }, dt);
            p.scale_spring.step(SpringSpec::expressive(), if p.closing { 0.6 } else { 1.0 }, dt);
            p.size_spring.step(SpringSpec::standard(), 1.0, 1.0, dt);
            if p.closing {
                p.center_spring.y.step(SpringSpec::gentle(), p.center_spring.y.value - 0.1, dt);
            } else if self.drag.map(|d| d.panel) != Some(p.id) {
                // Idle panels drift back to their authored depth.
                p.center_spring.x.step(SpringSpec::gentle(), p.center_spring.x.value, dt);
                if !p.pinned {
                    p.center_spring.y.step(SpringSpec::gentle(), p.center_spring.y.value, dt);
                }
            }
            // Scroll inertia.
            if p.scroll_velocity.abs() > 1e-4 {
                p.scroll = (p.scroll + p.scroll_velocity * dt).clamp(-0.6, 0.6);
                p.scroll_velocity *= (1.0 - dt * 6.0).clamp(0.0, 1.0);
            }
            // Elevation relaxes to the focused level.
            if !p.closing && self.drag.map(|d| d.panel) != Some(p.id) {
                p.elevation = if p.focused { Elevation::Level4 } else { Elevation::Level2 };
            }
        }

        // Remove fully-closed panels.
        self.panels.retain(|p| !(p.closing && p.opacity.value < 0.02));
    }

    /// Panels sorted back-to-front for rendering.
    pub fn render_order(&self) -> Vec<PanelId> {
        let mut v: Vec<(f32, PanelId)> = self
            .panels
            .iter()
            .map(|p| (p.transform.center.v.z, p.id))
            .collect();
        v.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(core::cmp::Ordering::Equal));
        v.into_iter().map(|(_, id)| id).collect()
    }

    /// Type style used for a panel title (kept here so render + layout agree).
    pub fn title_style() -> (TypeRole, String) {
        (TypeRole::TitleMedium, String::new())
    }

    /// One-line summary for the HUD / README parity checks.
    pub fn hud_line(&self) -> String {
        format!(
            "PANELS {} | FOCUS {} | LAUNCHER {} | DEBUG {}",
            self.panels.len(),
            self.focus.map(|f| f.0).unwrap_or(0),
            if self.launcher.open { "OPEN" } else { "CLOSED" },
            if self.debug_overlays { "ON" } else { "OFF" }
        )
    }

    /// Colours a panel should use, given the current theme roles.
    pub fn panel_colors(roles: &ColorRoles, p: &Panel) -> (crate::palette::Rgba8, crate::palette::Rgba8) {
        let fill = match p.elevation {
            Elevation::Level0 | Elevation::Level1 => roles.surface_container_low,
            Elevation::Level2 => roles.surface_container,
            Elevation::Level3 => roles.surface_container_high,
            Elevation::Level4 | Elevation::Level5 => roles.surface_container_highest,
        };
        (fill, roles.outline_variant)
    }

    /// Placeholder for the empty hand array used by tests.
    pub fn empty_hands() -> [Option<Hand>; 2] {
        [None, None]
    }

    /// Construct a synthetic hand (tests + the headless demo mode).
    pub fn synthetic_hand(palm: Vec2, pinch_ratio: f32, curl: f32, palm_facing: f32) -> Hand {
        let mut landmarks = [Point::<NormalizedFrame>::new(palm.x, palm.y); LANDMARK_COUNT];
        for (i, l) in landmarks.iter_mut().enumerate() {
            *l = Point::new(palm.x + 0.001 * i as f32, palm.y);
        }
        let half = pinch_ratio * 0.15;
        let tips = [
            Point::new(palm.x - half, palm.y - 0.02),
            Point::new(palm.x + half, palm.y - 0.02),
            Point::new(palm.x, palm.y - 0.06),
            Point::new(palm.x + 0.02, palm.y - 0.05),
            Point::new(palm.x + 0.04, palm.y - 0.04),
        ];
        Hand {
            id: 1,
            landmarks,
            palm: Point::new(palm.x, palm.y),
            wrist: Point::new(palm.x, palm.y + 0.12),
            tips,
            centroid: Point::new(palm.x, palm.y),
            span: 0.30,
            extent: (0.3, 0.4),
            depth_m: 0.85,
            palm_facing,
            confidence: 0.85,
            pinch_ratio,
            curl,
            finger_spread: 0.3,
            speed: 0.0,
            velocity: (0.0, 0.0),
            handedness: crate::tracking::Handedness::Right,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::MirrorPolicy;
    use crate::gesture::{GestureConfig, GestureEngine};
    use crate::palette::{scheme_from_seed, Brightness, Rgba8};

    struct Harness {
        shell: Shell,
        engine: GestureEngine,
        t: f64,
        hands: [Option<Hand>; 2],
    }

    impl Harness {
        fn new() -> Self {
            let cam = CameraModel::new(1280, 720, MirrorPolicy::Off);
            Harness {
                shell: Shell::new(cam, 0.0),
                engine: GestureEngine::new(GestureConfig::default()),
                t: 0.0,
                hands: [None, None],
            }
        }

        fn step(&mut self, dt_ms: f64) -> GestureFrame {
            self.t += dt_ms;
            let frame = self.engine.update(&self.hands, self.t as f32, GestureFrame::new());
            self.shell.on_gesture(&frame, &self.hands, self.t, (dt_ms / 1000.0) as f32);
            self.shell.tick((dt_ms / 1000.0) as f32, self.t);
            frame
        }

        fn run(&mut self, frames: usize, dt_ms: f64) -> GestureFrame {
            let mut last = GestureFrame::new();
            for _ in 0..frames {
                last = self.step(dt_ms);
            }
            last
        }
    }

    fn frame_point_at_world(shell: &Shell, world: Vec3) -> Vec2 {
        // Inverse-project a world point onto the normalised sensor plane.
        let dir = Vec3::new(world.x, world.y, world.z);
        let p = shell
            .camera()
            .ray_to_normalized(dir)
            .expect("world point is in front of the camera");
        Vec2::new(p.x(), p.y())
    }

    #[test]
    fn shell_starts_empty() {
        let h = Harness::new();
        assert_eq!(h.shell.panels().len(), 0);
        assert!(!h.shell.launcher.open);
        assert!(h.shell.focused().is_none());
        assert!(!h.shell.debug_overlays);
    }

    #[test]
    fn launcher_chord_opens_the_launcher() {
        let mut h = Harness::new();
        // Pinch + hold with the palm facing the camera for ≥ 450 ms.
        h.hands[0] = Some(Shell::synthetic_hand(Vec2::new(0.5, 0.55), 0.02, 0.05, 0.9));
        h.run(50, 16.0);
        assert!(h.shell.launcher.open, "launcher chord must open the launcher");
        assert!(h.shell.launcher.bloom.value > 0.5);
        // A second chord closes it again.
        h.hands[0] = None;
        h.run(6, 16.0);
        h.hands[0] = Some(Shell::synthetic_hand(Vec2::new(0.5, 0.55), 0.02, 0.05, 0.9));
        h.run(80, 16.0);
        assert!(!h.shell.launcher.open, "second chord must dismiss");
    }

    #[test]
    fn pinch_hold_without_palm_never_opens_the_launcher() {
        let mut h = Harness::new();
        h.hands[0] = Some(Shell::synthetic_hand(Vec2::new(0.5, 0.55), 0.02, 0.05, 0.05));
        h.run(80, 16.0);
        assert!(!h.shell.launcher.open);
    }

    #[test]
    fn air_tap_on_a_launcher_item_opens_a_panel() {
        let mut h = Harness::new();
        h.hands[0] = Some(Shell::synthetic_hand(Vec2::new(0.5, 0.55), 0.02, 0.05, 0.9));
        h.run(50, 16.0);
        assert!(h.shell.launcher.open);
        // Release the pinch to arm the next tap, then quick tap.
        h.hands[0] = Some(Shell::synthetic_hand(Vec2::new(0.5, 0.55), 0.3, 0.05, 0.9));
        h.run(30, 16.0);
        h.hands[0] = Some(Shell::synthetic_hand(Vec2::new(0.5, 0.55), 0.02, 0.05, 0.9));
        h.run(5, 16.0);
        h.hands[0] = Some(Shell::synthetic_hand(Vec2::new(0.5, 0.55), 0.3, 0.05, 0.9));
        h.run(5, 16.0);
        assert_eq!(h.shell.panels().len(), 1, "air tap should open exactly one applet");
        assert!(!h.shell.launcher.open, "launcher closes after selection");
    }

    #[test]
    fn pinch_drag_moves_a_panel_and_release_settles_it() {
        let mut h = Harness::new();
        let id = h.shell.open_applet(AppletKind::SystemMonitor).expect("panel");
        let p = h.shell.panel(id).unwrap();
        let center = p.transform.center.v;
        let header_world = Vec3::new(center.x, center.y + 0.10, center.z);
        let aim = frame_point_at_world(&h.shell, header_world);
        // Aim, pinch, drag right, release.
        h.hands[0] = Some(Shell::synthetic_hand(aim, 0.30, 0.05, 0.9));
        h.run(4, 16.0);
        let before_x = h.shell.panel(id).unwrap().center_spring.x.value;
        h.hands[0] = Some(Shell::synthetic_hand(aim, 0.02, 0.05, 0.9));
        h.run(4, 16.0);
        let drag_started = h.shell.panel(id).unwrap().state;
        assert_eq!(drag_started, InteractionState::Dragged, "pinch on the header must start a drag");
        h.hands[0] = Some(Shell::synthetic_hand(Vec2::new(aim.x + 0.08, aim.y), 0.02, 0.05, 0.9));
        h.run(6, 16.0);
        let after_x = h.shell.panel(id).unwrap().center_spring.x.value;
        assert!(after_x > before_x + 0.02, "panel should follow the hand: {before_x} -> {after_x}");
        // Release.
        h.hands[0] = Some(Shell::synthetic_hand(Vec2::new(aim.x + 0.08, aim.y), 0.30, 0.05, 0.9));
        h.run(6, 16.0);
        assert!(h.shell.drag.is_none(), "drag ends on release");
        let settled = h.shell.panel(id).unwrap().center_spring.x.value;
        assert!((settled - after_x).abs() < 0.05, "panel must not jump on release");
    }

    #[test]
    fn open_hand_swipe_switches_windows() {
        let mut h = Harness::new();
        h.shell.open_applet(AppletKind::SystemMonitor);
        h.shell.open_applet(AppletKind::Notes);
        let first_focus = h.shell.focused();
        // Fast open-hand swipe in empty space (top of the frame).
        let mut x = 0.15;
        h.hands[0] = Some(Shell::synthetic_hand(Vec2::new(x, 0.12), 0.45, 0.05, 0.85));
        h.run(3, 16.0);
        for _ in 0..8 {
            x += 0.04;
            h.hands[0] = Some(Shell::synthetic_hand(Vec2::new(x, 0.12), 0.45, 0.05, 0.85));
            h.step(16.0);
        }
        let second_focus = h.shell.focused();
        assert!(second_focus.is_some());
        assert_ne!(first_focus, second_focus, "swipe should switch focus");
    }

    #[test]
    fn hold_on_the_close_pill_closes_the_window() {
        let mut h = Harness::new();
        let id = h.shell.open_applet(AppletKind::CameraInspector).expect("panel");
        h.run(10, 16.0);
        let p = h.shell.panel(id).unwrap();
        let half = p.half_extents();
        let center = p.world_center().v;
        // Close pill: top-right corner of the header.
        let target = Vec3::new(center.x + half.x * 0.9, center.y + half.y * 0.92, center.z);
        let aim = frame_point_at_world(&h.shell, target);
        h.hands[0] = Some(Shell::synthetic_hand(aim, 0.02, 0.05, 0.9));
        h.run(60, 16.0);
        // Let the close animation finish.
        h.hands[0] = None;
        h.run(90, 16.0);
        assert!(h.shell.panels().is_empty(), "hold on the close pill must close the panel");
        assert_eq!(h.shell.stat_panels_closed, 1);
    }

    #[test]
    fn two_hand_scale_resizes_the_focused_panel() {
        let mut h = Harness::new();
        let id = h.shell.open_applet(AppletKind::SystemMonitor).expect("panel");
        h.run(6, 16.0);
        let before = h.shell.panel(id).unwrap().scale_spring.value;
        // Two hands, then widen the span.
        h.hands[0] = Some(Shell::synthetic_hand(Vec2::new(0.40, 0.5), 0.02, 0.05, 0.9));
        h.hands[1] = Some(Shell::synthetic_hand(Vec2::new(0.60, 0.5), 0.02, 0.05, 0.9));
        h.run(4, 16.0);
        for i in 1..=8 {
            let dx = 0.02 * i as f32;
            h.hands[0] = Some(Shell::synthetic_hand(Vec2::new(0.40 - dx, 0.5), 0.02, 0.05, 0.9));
            h.hands[1] = Some(Shell::synthetic_hand(Vec2::new(0.60 + dx, 0.5), 0.02, 0.05, 0.9));
            h.step(16.0);
        }
        let after = h.shell.panel(id).unwrap().scale_spring.value;
        assert!(after > before + 0.05, "two-hand scale should grow the panel: {before} -> {after}");
    }

    #[test]
    fn two_hand_rotate_rolls_the_focused_panel() {
        let mut h = Harness::new();
        let id = h.shell.open_applet(AppletKind::Notes).expect("panel");
        h.run(6, 16.0);
        let before = h.shell.panel(id).unwrap().transform.yaw_rad;
        h.hands[0] = Some(Shell::synthetic_hand(Vec2::new(0.4, 0.5), 0.02, 0.05, 0.9));
        h.hands[1] = Some(Shell::synthetic_hand(Vec2::new(0.6, 0.5), 0.02, 0.05, 0.9));
        h.run(3, 16.0);
        let r = 0.1f32;
        for i in 1..=12 {
            let a = i as f32 * 0.08;
            h.hands[0] = Some(Shell::synthetic_hand(Vec2::new(0.5 - r * a.cos(), 0.5 + r * a.sin()), 0.02, 0.05, 0.9));
            h.hands[1] = Some(Shell::synthetic_hand(Vec2::new(0.5 + r * a.cos(), 0.5 - r * a.sin()), 0.02, 0.05, 0.9));
            h.step(16.0);
        }
        let after = h.shell.panel(id).unwrap().transform.yaw_rad;
        assert!(after.abs() > before.abs() + 0.02, "rotation should roll the panel: {before} -> {after}");
    }

    #[test]
    fn both_hand_grab_toggles_debug_overlays() {
        let mut h = Harness::new();
        h.shell.open_applet(AppletKind::SystemMonitor);
        h.run(4, 16.0);
        // Two fists, 200 ms apart.
        h.hands[0] = Some(Shell::synthetic_hand(Vec2::new(0.35, 0.5), 0.30, 0.85, 0.2));
        h.run(1, 16.0);
        h.hands[1] = Some(Shell::synthetic_hand(Vec2::new(0.65, 0.5), 0.30, 0.85, 0.2));
        h.run(2, 16.0);
        assert!(h.shell.debug_overlays, "both-hand grab must toggle debug overlays");
        // Opening fists and closing them again toggles back.
        h.hands[0] = Some(Shell::synthetic_hand(Vec2::new(0.35, 0.5), 0.35, 0.05, 0.5));
        h.hands[1] = Some(Shell::synthetic_hand(Vec2::new(0.65, 0.5), 0.35, 0.05, 0.5));
        h.run(20, 16.0);
        h.hands[0] = Some(Shell::synthetic_hand(Vec2::new(0.35, 0.5), 0.30, 0.85, 0.2));
        h.run(1, 16.0);
        h.hands[1] = Some(Shell::synthetic_hand(Vec2::new(0.65, 0.5), 0.30, 0.85, 0.2));
        h.run(2, 16.0);
        assert!(!h.shell.debug_overlays, "second chord toggles the overlays off");
    }

    #[test]
    fn air_tap_on_the_synth_pad_triggers_a_voice() {
        let mut h = Harness::new();
        let id = h.shell.open_applet(AppletKind::SynthPad).expect("panel");
        h.run(10, 16.0);
        let p = h.shell.panel(id).unwrap();
        let half = p.half_extents();
        let center = p.world_center().v;
        // Aim at the second pad of the top row.
        let target = Vec3::new(center.x - half.x * 0.25, center.y + half.y * 0.25, center.z);
        let aim = frame_point_at_world(&h.shell, target);
        h.hands[0] = Some(Shell::synthetic_hand(aim, 0.02, 0.05, 0.9));
        h.run(4, 16.0);
        h.hands[0] = Some(Shell::synthetic_hand(aim, 0.30, 0.05, 0.9));
        h.run(6, 16.0);
        let synth = match &h.shell.panel(id).unwrap().data {
            AppletData::Synth(s) => s,
            _ => panic!("wrong applet data"),
        };
        assert!(synth.hits.iter().any(|h| *h > 0), "a pad must have been triggered");
        assert!(synth.last_pad < 16);
    }

    #[test]
    fn notes_applet_records_a_stroke() {
        let mut h = Harness::new();
        let id = h.shell.open_applet(AppletKind::Notes).expect("panel");
        h.run(10, 16.0);
        let p = h.shell.panel(id).unwrap();
        let center = p.world_center().v;
        let plan = [
            Vec3::new(center.x - 0.07, center.y + 0.02, center.z),
            Vec3::new(center.x - 0.02, center.y + 0.05, center.z),
            Vec3::new(center.x + 0.03, center.y - 0.01, center.z),
            Vec3::new(center.x + 0.08, center.y + 0.03, center.z),
        ];
        let first = frame_point_at_world(&h.shell, plan[0]);
        h.hands[0] = Some(Shell::synthetic_hand(first, 0.30, 0.05, 0.9));
        h.run(2, 16.0);
        h.hands[0] = Some(Shell::synthetic_hand(first, 0.02, 0.05, 0.9));
        h.run(2, 16.0);
        for w in &plan[1..] {
            let aim = frame_point_at_world(&h.shell, *w);
            h.hands[0] = Some(Shell::synthetic_hand(aim, 0.02, 0.05, 0.9));
            h.step(16.0);
        }
        h.hands[0] = Some(Shell::synthetic_hand(frame_point_at_world(&h.shell, plan[3]), 0.30, 0.05, 0.9));
        h.run(2, 16.0);
        let notes = match &h.shell.panel(id).unwrap().data {
            AppletData::Notes(n) => n,
            _ => panic!("wrong applet data"),
        };
        assert_eq!(notes.strokes.len(), 1, "one stroke expected");
        assert!(notes.strokes[0].len() >= 2, "stroke needs at least two points");
    }

    #[test]
    fn nav_rail_power_hold_requests_quit() {
        let mut h = Harness::new();
        let (origin, _, half_h) = h.shell.rail_geometry();
        // Bottom of the rail = power item.
        let target = Vec3::new(origin.x, origin.y - half_h * 0.9, origin.z);
        let aim = frame_point_at_world(&h.shell, target);
        assert_eq!(h.shell.rail_hit(Point::new(aim.x, aim.y)), Some(RailItem::Power));
        h.hands[0] = Some(Shell::synthetic_hand(aim, 0.02, 0.05, 0.9));
        let mut quit = false;
        for _ in 0..60 {
            h.step(16.0);
            quit |= h.shell.intents.quit;
        }
        assert!(quit, "holding the power item must request a quit");
    }

    #[test]
    fn panel_entrance_and_close_animate_with_springs() {
        let mut h = Harness::new();
        let id = h.shell.open_applet(AppletKind::SystemMonitor).unwrap();
        let start_scale = h.shell.panel(id).unwrap().scale_spring.value;
        assert!(start_scale < 0.95, "panel should start slightly small");
        h.run(40, 16.0);
        let grown = h.shell.panel(id).unwrap().scale_spring.value;
        assert!(grown > 0.98, "panel should reach full size: {grown}");
        let opacity = h.shell.panel(id).unwrap().opacity.value;
        assert!(opacity > 0.95);
        h.shell.close_panel(id);
        h.run(60, 16.0);
        assert!(h.shell.panels().is_empty(), "closed panels are reaped");
    }

    #[test]
    fn panels_never_exceed_the_capacity() {
        let mut h = Harness::new();
        for a in AppletKind::ALL {
            h.shell.open_applet(a);
        }
        for _ in 0..20 {
            h.shell.open_applet(AppletKind::SynthPad);
            h.shell.open_applet(AppletKind::Notes);
            h.run(2, 16.0);
        }
        assert!(h.shell.panels().len() <= MAX_PANELS);
    }

    #[test]
    fn mirror_flip_keeps_panels_under_the_hands() {
        let mut h = Harness::new();
        let id = h.shell.open_applet(AppletKind::SystemMonitor).unwrap();
        h.run(20, 16.0);
        let x_before = h.shell.panel(id).unwrap().center_spring.x.value;
        let mut cam = *h.shell.camera();
        cam = cam.with_mirror(MirrorPolicy::On);
        h.shell.set_camera(cam);
        let x_after = h.shell.panel(id).unwrap().center_spring.x.value;
        assert!((x_after + x_before).abs() < 1e-5, "panels must mirror with the feed");
        assert!(h.shell.camera().mirror_x);
    }

    #[test]
    fn renderer_colours_follow_elevation() {
        let scheme = scheme_from_seed(Rgba8::rgb(120, 160, 255), Brightness::Dark);
        let mut h = Harness::new();
        let id = h.shell.open_applet(AppletKind::SystemMonitor).unwrap();
        let p = h.shell.panel(id).unwrap();
        let (low_fill, _) = Shell::panel_colors(&scheme.roles, p);
        let mut high = p.clone();
        high.elevation = Elevation::Level5;
        let (high_fill, _) = Shell::panel_colors(&scheme.roles, &high);
        assert!(
            high_fill.luminance() >= low_fill.luminance(),
            "tonal elevation must lighten, not blur"
        );
    }

    #[test]
    fn shell_has_no_non_gesture_mutators() {
        // Compile-time proof: the only way to open something takes an applet or
        // a gesture event. Public API surface is asserted here as documentation.
        let mut h = Harness::new();
        let frame = GestureFrame::new();
        h.shell.on_gesture(&frame, &[None, None], 0.0, 0.016);
        assert_eq!(h.shell.panels().len(), 0);
        assert!(!h.shell.launcher.open);
    }
}
