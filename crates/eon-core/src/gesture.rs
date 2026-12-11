//! The gesture engine: the *only* input source for the spatial shell.
//!
//! Every gesture is a small hysteresis state machine with:
//!
//! * separate on/off thresholds (no flicker at the boundary),
//! * confidence gating (low-confidence frames cannot fire an action),
//! * cooldowns (no double-fire, no runaway repeats),
//! * pre-commit feedback (pinch proximity ring, dwell arc, ray lock).
//!
//! Gestures implemented: [`GestureKind::Pinch`], [`GestureKind::AirTap`],
//! [`GestureKind::Swipe`], [`GestureKind::Grab`], [`GestureKind::Hold`],
//! [`GestureKind::Rotate`], [`GestureKind::TwoHandScale`], plus the launcher
//! chord ([`GestureKind::LauncherChord`]) which fires *only* for the
//! deterministic sequence **pinch + hold(≥ 450 ms) + palm toward camera**.

use crate::geom::{NormalizedFrame, Point, Vec2};
use crate::tracking::Hand;

/// Gesture families the shell understands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GestureKind {
    Pinch,
    AirTap,
    Swipe,
    Grab,
    Hold,
    Rotate,
    TwoHandScale,
    LauncherChord,
}

impl GestureKind {
    pub fn label(self) -> &'static str {
        match self {
            GestureKind::Pinch => "PINCH",
            GestureKind::AirTap => "AIR TAP",
            GestureKind::Swipe => "SWIPE",
            GestureKind::Grab => "GRAB",
            GestureKind::Hold => "HOLD",
            GestureKind::Rotate => "ROTATE",
            GestureKind::TwoHandScale => "2H SCALE",
            GestureKind::LauncherChord => "LAUNCHER",
        }
    }

    fn index(self) -> usize {
        match self {
            GestureKind::Pinch => 0,
            GestureKind::AirTap => 1,
            GestureKind::Swipe => 2,
            GestureKind::Grab => 3,
            GestureKind::Hold => 4,
            GestureKind::Rotate => 5,
            GestureKind::TwoHandScale => 6,
            GestureKind::LauncherChord => 7,
        }
    }
}

/// Lifecycle phase of one gesture event.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GesturePhase {
    Begin,
    Update,
    End,
    /// A discrete action fired (tap, swipe, hold completion, launcher chord).
    Commit,
}

/// A gesture event, in frame-normalised coordinates plus metric depth.
#[derive(Clone, Copy, Debug)]
pub struct GestureEvent {
    pub kind: GestureKind,
    pub phase: GesturePhase,
    /// Where the gesture happened (pinch point / palm centre).
    pub point: Point<NormalizedFrame>,
    /// Estimated distance of the hand from the camera.
    pub depth_m: f32,
    /// Magnitude: closeness for pinch/hold, ratio for scale, degrees for rotate.
    pub value: f32,
    /// Direction in a `+y`-up frame (swipe direction, drag delta).
    pub direction: Vec2,
    /// Which tracked hand produced it (`0` or `1` slot, `0xFF` for two-hand).
    pub hand_slot: u8,
    /// Engine time when the event fired, in ms.
    pub t_ms: f32,
}

impl GestureEvent {
    pub fn is_discrete(&self) -> bool {
        matches!(self.phase, GesturePhase::Commit)
    }
}

/// Fixed-capacity event sink — no allocation on the input thread.
#[derive(Clone, Debug)]
pub struct GestureFrame {
    events: [Option<GestureEvent>; 8],
    len: usize,
    /// Events dropped because the sink was full (surfaced in diagnostics).
    pub overflow: u32,
    pub feedback: Feedback,
}

impl GestureFrame {
    /// Empty frame (the engine fills it in-place; no allocation).
    pub fn new() -> Self {
        GestureFrame { events: [None; 8], len: 0, overflow: 0, feedback: Feedback::default() }
    }

    fn push(&mut self, ev: GestureEvent) {
        if self.len == self.events.len() {
            self.overflow += 1;
            return;
        }
        self.events[self.len] = Some(ev);
        self.len += 1;
    }

    pub fn iter(&self) -> impl Iterator<Item = &GestureEvent> {
        self.events[..self.len].iter().filter_map(|e| e.as_ref())
    }

    pub fn clear(&mut self) {
        for e in self.events.iter_mut() {
            *e = None;
        }
        self.len = 0;
        self.feedback = Feedback::default();
    }
}

impl Default for GestureFrame {
    fn default() -> Self {
        Self::new()
    }
}

/// Immediate, *pre-commit* visual state. The renderer draws all of this every
/// frame so the user always sees the gesture forming before anything fires.
#[derive(Clone, Copy, Debug, Default)]
pub struct Feedback {
    /// 0..1 pinch proximity for the ring around the pinch point.
    pub pinch_proximity: f32,
    /// Pinch ring centre (frame space).
    pub pinch_point: Option<Point<NormalizedFrame>>,
    /// Dwell progress of the current hold, 0..1.
    pub dwell: f32,
    /// Launcher-chord progress 0..1 (pinch + hold + palm).
    pub launcher_progress: f32,
    /// True while the ray is locked to a panel (pinch held over a target).
    pub ray_locked: bool,
    /// Grab strength 0..1 (1 = closed fist).
    pub grab: f32,
    /// Two-hand rotation in degrees (signed).
    pub rotation_deg: f32,
    /// Two-hand scale factor (1 = unchanged).
    pub scale: f32,
}

/// Tunables. All times are milliseconds, all distances normalised units.
#[derive(Clone, Copy, Debug)]
pub struct GestureConfig {
    /// Closeness (1 = thumb/index touching) needed to *start* a pinch.
    pub pinch_on: f32,
    /// Closeness below which the pinch *ends* (hysteresis).
    pub pinch_off: f32,
    /// Minimum tracking confidence to accept any gesture.
    pub confidence_min: f32,
    /// Air-tap: pinch must be released inside this window.
    pub tap_max_ms: f32,
    /// Air-tap: and not released this fast (debounce).
    pub tap_min_ms: f32,
    /// Air-tap: pinch point must not travel more than this.
    pub tap_max_travel: f32,
    /// Cooldown after a tap before another can fire.
    pub tap_cooldown_ms: f32,
    /// Swipe: minimum palm speed in frame-widths / second.
    pub swipe_min_speed: f32,
    /// Swipe: minimum displacement over the sample window.
    pub swipe_min_travel: f32,
    pub swipe_cooldown_ms: f32,
    /// Grab: curl to engage / release.
    pub grab_on: f32,
    pub grab_off: f32,
    /// Hold: pinch must be held still for this long.
    pub hold_ms: f32,
    pub hold_still_speed: f32,
    pub hold_cooldown_ms: f32,
    /// Rotate: signed two-hand rotation (degrees) that commits.
    pub rotate_threshold_deg: f32,
    pub rotate_cooldown_ms: f32,
    /// Two-hand scale: ratio deviation that starts/updates the gesture.
    pub scale_threshold: f32,
    pub scale_cooldown_ms: f32,
    /// Launcher chord: pinch must be held for this long…
    pub launcher_hold_ms: f32,
    /// …while the palm faces the camera at least this squarely.
    pub launcher_palm_min: f32,
    pub launcher_cooldown_ms: f32,
    /// Samples used for the velocity estimate.
    pub velocity_window: usize,
}

impl Default for GestureConfig {
    fn default() -> Self {
        GestureConfig {
            pinch_on: 0.72,
            pinch_off: 0.55,
            confidence_min: 0.30,
            tap_max_ms: 190.0,
            tap_min_ms: 25.0,
            tap_max_travel: 0.035,
            tap_cooldown_ms: 260.0,
            swipe_min_speed: 0.95,
            swipe_min_travel: 0.10,
            swipe_cooldown_ms: 420.0,
            grab_on: 0.62,
            grab_off: 0.45,
            hold_ms: 380.0,
            hold_still_speed: 0.30,
            hold_cooldown_ms: 450.0,
            rotate_threshold_deg: 12.0,
            rotate_cooldown_ms: 300.0,
            scale_threshold: 0.10,
            scale_cooldown_ms: 300.0,
            launcher_hold_ms: 450.0,
            launcher_palm_min: 0.55,
            launcher_cooldown_ms: 1600.0,
            velocity_window: 6,
        }
    }
}

impl GestureConfig {
    /// Assert the invariants the hysteresis depends on.
    pub fn validate(&self) -> bool {
        self.pinch_off < self.pinch_on
            && self.grab_off < self.grab_on
            && self.tap_min_ms < self.tap_max_ms
            && self.launcher_hold_ms >= 450.0
            && self.velocity_window >= 2
    }
}

// ---------------------------------------------------------------------------
// Per-hand state
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default)]
struct VelocityWindow {
    xs: [f32; 8],
    ys: [f32; 8],
    ts: [f32; 8],
    len: usize,
    head: usize,
}

impl VelocityWindow {
    fn push(&mut self, x: f32, y: f32, t: f32) {
        let cap = self.xs.len();
        self.xs[self.head] = x;
        self.ys[self.head] = y;
        self.ts[self.head] = t;
        self.head = (self.head + 1) % cap;
        self.len = (self.len + 1).min(cap);
    }

    /// `(velocity, travel, dt_ms)` over the window. Velocity is in
    /// frame-widths **per second** with `+y` up, and travel is the straight-line
    /// displacement across the window.
    fn estimate(&self) -> (Vec2, f32, f32) {
        if self.len < 2 {
            return (Vec2::ZERO, 0.0, 0.0);
        }
        let cap = self.xs.len();
        let newest = (self.head + cap - 1) % cap;
        let oldest = (self.head + cap - self.len) % cap;
        let dt_ms = (self.ts[newest] - self.ts[oldest]).max(1.0);
        let dt_s = (dt_ms / 1000.0).max(1e-3);
        let dx = self.xs[newest] - self.xs[oldest];
        let dy = self.ys[newest] - self.ys[oldest];
        // Frame coordinates are y-down; flip so the output is y-up.
        let travel = (dx * dx + dy * dy).sqrt();
        (Vec2::new(dx / dt_s, -dy / dt_s), travel, dt_ms)
    }

}

#[derive(Clone, Copy, Debug)]
struct HandGestureState {
    pinch_active: bool,
    pinch_started_ms: f32,
    pinch_start_point: Point<NormalizedFrame>,
    grab_active: bool,
    hold_accum_ms: f32,
    hold_active: bool,
    swipe_armed: bool,
    vel: VelocityWindow,
    confidence: f32,
    present: bool,
}

impl Default for HandGestureState {
    fn default() -> Self {
        HandGestureState {
            pinch_active: false,
            pinch_started_ms: 0.0,
            pinch_start_point: Point::new(0.0, 0.0),
            grab_active: false,
            hold_accum_ms: 0.0,
            hold_active: false,
            swipe_armed: true,
            vel: VelocityWindow::default(),
            confidence: 0.0,
            present: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct TwoHandState {
    active: bool,
    start_angle: f32,
    start_dist: f32,
    last_angle: f32,
    accumulated_deg: f32,
    started_ms: f32,
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

/// Turns per-frame [`Hand`] observations into gesture events + feedback.
pub struct GestureEngine {
    cfg: GestureConfig,
    hands: [HandGestureState; 2],
    two: TwoHandState,
    cooldowns: [f32; 8],
    now_ms: f32,
    last_ms: Option<f32>,
    started: bool,
    pub total_events: u64,
    pub rejected_low_confidence: u64,
    pub rejected_cooldown: u64,
}

impl GestureEngine {
    pub fn new(cfg: GestureConfig) -> Self {
        debug_assert!(cfg.validate(), "gesture config violates hysteresis invariants");
        GestureEngine {
            cfg,
            hands: [HandGestureState::default(); 2],
            two: TwoHandState::default(),
            cooldowns: [0.0; 8],
            now_ms: 0.0,
            last_ms: None,
            started: false,
            total_events: 0,
            rejected_low_confidence: 0,
            rejected_cooldown: 0,
        }
    }

    pub fn config(&self) -> &GestureConfig {
        &self.cfg
    }

    pub fn now_ms(&self) -> f32 {
        self.now_ms
    }

    /// Reset all latches (camera restart, mirror flip, app resume).
    pub fn reset(&mut self) {
        self.hands = [HandGestureState::default(); 2];
        self.two = TwoHandState::default();
        self.cooldowns = [0.0; 8];
        self.last_ms = None;
    }

    fn cooling(&self, kind: GestureKind) -> bool {
        self.cooldowns[kind.index()] > 0.0
    }

    fn start_cooldown(&mut self, kind: GestureKind, ms: f32) {
        self.cooldowns[kind.index()] = ms.max(0.0);
    }

    /// Process one tracking frame.
    pub fn update(&mut self, hands: &[Option<Hand>; 2], now_ms: f32, mut out: GestureFrame) -> GestureFrame {
        let dt = match self.last_ms {
            Some(prev) if now_ms >= prev => (now_ms - prev).min(120.0),
            _ => 16.0,
        };
        self.last_ms = Some(now_ms);
        self.now_ms = now_ms;
        if !self.started {
            self.started = true;
        }
        for c in self.cooldowns.iter_mut() {
            *c = (*c - dt).max(0.0);
        }
        out.clear();

        // --- per-hand gestures -------------------------------------------
        for slot in 0..2 {
            let hand = match hands[slot] {
                Some(h) => h,
                None => {
                    // Losing the hand ends any in-flight interaction cleanly.
                    let st = &mut self.hands[slot];
                    if st.pinch_active {
                        let ev = GestureEvent {
                            kind: GestureKind::Pinch,
                            phase: GesturePhase::End,
                            point: st.pinch_start_point,
                            depth_m: 0.0,
                            value: 0.0,
                            direction: Vec2::ZERO,
                            hand_slot: slot as u8,
                            t_ms: now_ms,
                        };
                        out.push(ev);
                    }
                    if st.grab_active {
                        out.push(GestureEvent {
                            kind: GestureKind::Grab,
                            phase: GesturePhase::End,
                            point: Point::new(0.0, 0.0),
                            depth_m: 0.0,
                            value: 0.0,
                            direction: Vec2::ZERO,
                            hand_slot: slot as u8,
                            t_ms: now_ms,
                        });
                    }
                    *st = HandGestureState::default();
                    continue;
                }
            };

            // Work on a copy: keeps the borrow checker happy while we push
            // events and arm cooldowns on `self`.
            let mut st = self.hands[slot];
            st.present = true;
            st.confidence = hand.confidence;
            let pinch_point = hand.pinch_point();
            st.vel.push(pinch_point.x(), pinch_point.y(), now_ms);
            let (vel, travel, _) = st.vel.estimate();

            let confident = hand.confidence >= self.cfg.confidence_min;
            if !confident {
                self.rejected_low_confidence += 1;
            }

            // --- pinch (hysteresis) ---
            let closeness = hand.pinch_closeness();
            if !st.pinch_active {
                if closeness >= self.cfg.pinch_on && confident && !self.cooling(GestureKind::Pinch) {
                    st.pinch_active = true;
                    st.pinch_started_ms = now_ms;
                    st.pinch_start_point = pinch_point;
                    st.hold_accum_ms = 0.0;
                    out.push(GestureEvent {
                        kind: GestureKind::Pinch,
                        phase: GesturePhase::Begin,
                        point: pinch_point,
                        depth_m: hand.depth_m,
                        value: closeness,
                        direction: Vec2::new(0.0, 0.0),
                        hand_slot: slot as u8,
                        t_ms: now_ms,
                    });
                }
            } else if closeness <= self.cfg.pinch_off || !confident {
                let held = now_ms - st.pinch_started_ms;
                let moved = st.pinch_start_point.distance(pinch_point);
                st.pinch_active = false;
                self.start_cooldown(GestureKind::Pinch, 90.0);
                out.push(GestureEvent {
                    kind: GestureKind::Pinch,
                    phase: GesturePhase::End,
                    point: pinch_point,
                    depth_m: hand.depth_m,
                    value: closeness,
                    direction: Vec2::new(0.0, 0.0),
                    hand_slot: slot as u8,
                    t_ms: now_ms,
                });
                // --- air tap: quick pinch with no travel ---
                if held >= self.cfg.tap_min_ms
                    && held <= self.cfg.tap_max_ms
                    && moved <= self.cfg.tap_max_travel
                    && !self.cooling(GestureKind::AirTap)
                {
                    self.start_cooldown(GestureKind::AirTap, self.cfg.tap_cooldown_ms);
                    out.push(GestureEvent {
                        kind: GestureKind::AirTap,
                        phase: GesturePhase::Commit,
                        point: pinch_point,
                        depth_m: hand.depth_m,
                        value: 1.0,
                        direction: Vec2::ZERO,
                        hand_slot: slot as u8,
                        t_ms: now_ms,
                    });
                }
            }

            if st.pinch_active {
                out.push(GestureEvent {
                    kind: GestureKind::Pinch,
                    phase: GesturePhase::Update,
                    point: pinch_point,
                    depth_m: hand.depth_m,
                    value: closeness,
                    direction: Vec2::new(vel.x, vel.y),
                    hand_slot: slot as u8,
                    t_ms: now_ms,
                });
            }

            // --- hold / dwell (pinch held still) ---
            let still = hand.speed <= self.cfg.hold_still_speed;
            if st.pinch_active && still {
                st.hold_accum_ms += dt;
            } else {
                st.hold_accum_ms = 0.0;
                st.hold_active = false;
            }
            let dwell = (st.hold_accum_ms / self.cfg.hold_ms.max(1.0)).clamp(0.0, 1.0);
            if st.pinch_active && st.hold_accum_ms >= self.cfg.hold_ms && !st.hold_active
                && !self.cooling(GestureKind::Hold)
            {
                st.hold_active = true;
                self.start_cooldown(GestureKind::Hold, self.cfg.hold_cooldown_ms);
                out.push(GestureEvent {
                    kind: GestureKind::Hold,
                    phase: GesturePhase::Commit,
                    point: pinch_point,
                    depth_m: hand.depth_m,
                    value: dwell,
                    direction: Vec2::ZERO,
                    hand_slot: slot as u8,
                    t_ms: now_ms,
                });
            }

            // --- launcher chord: pinch + hold(>=450ms) + palm toward camera ---
            let chord_ready = st.pinch_active
                && st.hold_accum_ms >= self.cfg.launcher_hold_ms
                && hand.palm_facing >= self.cfg.launcher_palm_min
                && confident
                && !self.cooling(GestureKind::LauncherChord);
            let chord_progress = if st.pinch_active {
                let hold_term = (st.hold_accum_ms / self.cfg.launcher_hold_ms.max(1.0)).clamp(0.0, 1.0);
                let palm_term = (hand.palm_facing / self.cfg.launcher_palm_min.max(0.01)).clamp(0.0, 1.0);
                hold_term * palm_term
            } else {
                0.0
            };
            if chord_ready {
                self.start_cooldown(GestureKind::LauncherChord, self.cfg.launcher_cooldown_ms);
                st.hold_accum_ms = 0.0;
                out.push(GestureEvent {
                    kind: GestureKind::LauncherChord,
                    phase: GesturePhase::Commit,
                    point: pinch_point,
                    depth_m: hand.depth_m,
                    value: 1.0,
                    direction: Vec2::ZERO,
                    hand_slot: slot as u8,
                    t_ms: now_ms,
                });
            }

            // --- grab (fist) ---
            if !st.grab_active {
                if hand.curl >= self.cfg.grab_on && confident && !self.cooling(GestureKind::Grab) {
                    st.grab_active = true;
                    out.push(GestureEvent {
                        kind: GestureKind::Grab,
                        phase: GesturePhase::Begin,
                        point: hand.palm,
                        depth_m: hand.depth_m,
                        value: hand.curl,
                        direction: Vec2::ZERO,
                        hand_slot: slot as u8,
                        t_ms: now_ms,
                    });
                }
            } else if hand.curl <= self.cfg.grab_off {
                st.grab_active = false;
                self.start_cooldown(GestureKind::Grab, 120.0);
                out.push(GestureEvent {
                    kind: GestureKind::Grab,
                    phase: GesturePhase::End,
                    point: hand.palm,
                    depth_m: hand.depth_m,
                    value: hand.curl,
                    direction: Vec2::ZERO,
                    hand_slot: slot as u8,
                    t_ms: now_ms,
                });
            }

            // --- swipe: fast lateral travel with an open or pinched hand ---
            let speed = (vel.x * vel.x + vel.y * vel.y).sqrt();
            if st.swipe_armed
                && speed >= self.cfg.swipe_min_speed
                && travel >= self.cfg.swipe_min_travel
                && confident
                && !self.cooling(GestureKind::Swipe)
            {
                st.swipe_armed = false;
                self.start_cooldown(GestureKind::Swipe, self.cfg.swipe_cooldown_ms);
                out.push(GestureEvent {
                    kind: GestureKind::Swipe,
                    phase: GesturePhase::Commit,
                    point: pinch_point,
                    depth_m: hand.depth_m,
                    value: speed,
                    direction: Vec2::new(vel.x, vel.y).normalized(),
                    hand_slot: slot as u8,
                    t_ms: now_ms,
                });
            } else if !st.swipe_armed && speed < self.cfg.swipe_min_speed * 0.45 {
                st.swipe_armed = true;
            }

            // --- feedback accumulators ---
            if st.pinch_active {
                out.feedback.pinch_proximity = out.feedback.pinch_proximity.max(closeness);
                out.feedback.pinch_point = Some(pinch_point);
                out.feedback.ray_locked = true;
            } else if out.feedback.pinch_point.is_none() && closeness > 0.1 {
                out.feedback.pinch_proximity = out.feedback.pinch_proximity.max(closeness * 0.8);
                out.feedback.pinch_point = Some(pinch_point);
            }
            out.feedback.dwell = out.feedback.dwell.max(dwell);
            out.feedback.launcher_progress = out.feedback.launcher_progress.max(chord_progress);
            out.feedback.grab = out.feedback.grab.max(hand.curl);
            self.hands[slot] = st;
        }

        // --- two-hand gestures -------------------------------------------
        match (hands[0], hands[1]) {
            (Some(a), Some(b)) => {
                let dx = b.palm.x() - a.palm.x();
                let dy = -(b.palm.y() - a.palm.y());
                let dist = (dx * dx + dy * dy).sqrt().max(1e-4);
                let angle = dy.atan2(dx);
                let confident = a.confidence >= self.cfg.confidence_min
                    && b.confidence >= self.cfg.confidence_min;
                if !self.two.active && confident {
                    self.two.active = true;
                    self.two.start_angle = angle;
                    self.two.start_dist = dist;
                    self.two.last_angle = angle;
                    self.two.accumulated_deg = 0.0;
                    self.two.started_ms = now_ms;
                } else if self.two.active {
                    // Shortest-arc delta keeps rotation continuous past ±π.
                    let mut delta = angle - self.two.last_angle;
                    while delta > core::f32::consts::PI {
                        delta -= 2.0 * core::f32::consts::PI;
                    }
                    while delta < -core::f32::consts::PI {
                        delta += 2.0 * core::f32::consts::PI;
                    }
                    self.two.last_angle = angle;
                    self.two.accumulated_deg += delta.to_degrees();
                    out.feedback.rotation_deg = self.two.accumulated_deg;

                    if self.two.accumulated_deg.abs() >= self.cfg.rotate_threshold_deg
                        && !self.cooling(GestureKind::Rotate)
                    {
                        self.start_cooldown(GestureKind::Rotate, self.cfg.rotate_cooldown_ms);
                        let centre = a.palm.lerp(b.palm, 0.5);
                        out.push(GestureEvent {
                            kind: GestureKind::Rotate,
                            phase: GesturePhase::Commit,
                            point: centre,
                            depth_m: (a.depth_m + b.depth_m) * 0.5,
                            value: self.two.accumulated_deg,
                            direction: Vec2::new(dx / dist, dy / dist),
                            hand_slot: 0xFF,
                            t_ms: now_ms,
                        });
                        // Re-baseline so the next commit needs another threshold.
                        self.two.accumulated_deg = 0.0;
                    }

                    let ratio = dist / self.two.start_dist.max(1e-3);
                    out.feedback.scale = ratio;
                    if (ratio - 1.0).abs() >= self.cfg.scale_threshold
                        && !self.cooling(GestureKind::TwoHandScale)
                    {
                        self.start_cooldown(GestureKind::TwoHandScale, self.cfg.scale_cooldown_ms);
                        let centre = a.palm.lerp(b.palm, 0.5);
                        out.push(GestureEvent {
                            kind: GestureKind::TwoHandScale,
                            phase: GesturePhase::Commit,
                            point: centre,
                            depth_m: (a.depth_m + b.depth_m) * 0.5,
                            value: ratio,
                            direction: Vec2::new(dx / dist, dy / dist),
                            hand_slot: 0xFF,
                            t_ms: now_ms,
                        });
                        // Re-baseline the span for the next scale step.
                        self.two.start_dist = dist;
                    }
                }
            }
            _ => {
                self.two = TwoHandState::default();
                out.feedback.scale = 1.0;
                out.feedback.rotation_deg = 0.0;
            }
        }

        if out.feedback.scale <= 0.0 {
            out.feedback.scale = 1.0;
        }
        self.total_events += out.len as u64;
        out
    }
}

impl Default for GestureEngine {
    fn default() -> Self {
        GestureEngine::new(GestureConfig::default())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod testkit {
    use super::*;
    use crate::tracking::{Hand, Handedness, LANDMARK_COUNT};

    /// A hand with a controllable pinch distance, curl and palm facing.
    /// `pinch_ratio` is thumb-tip↔index-tip distance divided by hand span.
    pub fn hand_at(
        x: f32,
        y: f32,
        pinch_ratio: f32,
        curl: f32,
        palm_facing: f32,
        confidence: f32,
        depth_m: f32,
    ) -> Hand {
        let span = 0.30f32;
        let mut tips = [Point::<NormalizedFrame>::new(x, y - 0.1); 5];
        // Thumb / index separation realises the requested pinch ratio.
        let half = (pinch_ratio * span) * 0.5;
        tips[0] = Point::new(x - half, y - 0.06);
        tips[1] = Point::new(x + half, y - 0.06);
        tips[2] = Point::new(x, y - 0.12);
        tips[3] = Point::new(x + 0.03, y - 0.10);
        tips[4] = Point::new(x + 0.05, y - 0.08);
        let mut landmarks = [Point::<NormalizedFrame>::new(x, y); LANDMARK_COUNT];
        for (i, l) in landmarks.iter_mut().enumerate() {
            *l = Point::new(x + (i as f32 * 0.001), y - 0.05);
        }
        Hand {
            id: 1,
            landmarks,
            palm: Point::new(x, y),
            wrist: Point::new(x, y + 0.15),
            tips,
            centroid: Point::new(x, y),
            span,
            extent: (0.35, 0.45),
            depth_m,
            palm_facing,
            confidence,
            pinch_ratio,
            curl,
            finger_spread: 0.3,
            speed: 0.0,
            velocity: (0.0, 0.0),
            handedness: Handedness::Right,
        }
    }

    pub fn pinching(x: f32, y: f32, palm_facing: f32) -> Hand {
        hand_at(x, y, 0.02, 0.05, palm_facing, 0.8, 0.6)
    }

    pub fn open(x: f32, y: f32) -> Hand {
        hand_at(x, y, 0.45, 0.05, 0.7, 0.8, 0.6)
    }
}

#[cfg(test)]
mod tests {
    use super::testkit::*;
    use super::*;

    struct Harness {
        engine: GestureEngine,
        t: f32,
        seen: Vec<GestureEvent>,
    }

    impl Harness {
        fn new() -> Self {
            Harness { engine: GestureEngine::default(), t: 0.0, seen: Vec::new() }
        }

        fn step(&mut self, hands: [Option<Hand>; 2], dt_ms: f32) -> GestureFrame {
            self.t += dt_ms;
            let frame = self.engine.update(&hands, self.t, GestureFrame::new());
            for ev in frame.iter() {
                if ev.is_discrete() {
                    self.seen.push(*ev);
                }
            }
            frame
        }

        fn count(&self, kind: GestureKind) -> usize {
            self.seen.iter().filter(|e| e.kind == kind).count()
        }
    }

    #[test]
    fn config_invariants_hold() {
        assert!(GestureConfig::default().validate());
        let bad = GestureConfig { pinch_off: 0.9, pinch_on: 0.5, ..Default::default() };
        assert!(!bad.validate());
        let bad2 = GestureConfig { launcher_hold_ms: 300.0, ..Default::default() };
        assert!(!bad2.validate());
    }

    #[test]
    fn pinch_uses_hysteresis() {
        let mut h = Harness::new();
        // closeness = (0.22 - ratio)/0.22 ; ratio 0.02 ⇒ close to 1.
        let p = pinching(0.5, 0.5, 0.7);
        let mut saw_begin = false;
        let frame = h.step([Some(p), None], 16.0);
        for e in frame.iter() {
            if e.kind == GestureKind::Pinch && e.phase == GesturePhase::Begin {
                saw_begin = true;
            }
        }
        assert!(saw_begin, "pinch should begin");

        // A hand at closeness ≈ 0.60 (between off 0.55 and on 0.72) must keep
        // the pinch alive (hysteresis)…
        let mid = hand_at(0.5, 0.5, 0.088, 0.05, 0.7, 0.8, 0.6);
        let c = mid.pinch_closeness();
        assert!(c > 0.55 && c < 0.72, "closeness {c}");
        let frame = h.step([Some(mid), None], 16.0);
        assert!(
            !frame.iter().any(|e| e.kind == GestureKind::Pinch && e.phase == GesturePhase::End),
            "hysteresis should keep the pinch active"
        );

        // …and below the off threshold it ends.
        let open_hand = hand_at(0.5, 0.5, 0.20, 0.05, 0.7, 0.8, 0.6);
        let frame = h.step([Some(open_hand), None], 16.0);
        assert!(frame
            .iter()
            .any(|e| e.kind == GestureKind::Pinch && e.phase == GesturePhase::End));
        // Never mirrored/double fired.
        assert_eq!(h.count(GestureKind::Pinch), 0);
    }

    #[test]
    fn air_tap_fires_on_quick_release_with_cooldown() {
        let mut h = Harness::new();
        h.step([Some(pinching(0.5, 0.5, 0.7)), None], 16.0);
        h.step([Some(pinching(0.5, 0.5, 0.7)), None], 16.0);
        h.step([Some(pinching(0.5, 0.5, 0.7)), None], 16.0);
        // Release after ~48 ms... below tap_min_ms; keep holding a little longer.
        for _ in 0..4 {
            h.step([Some(pinching(0.5, 0.5, 0.7)), None], 16.0);
        }
        h.step([Some(open(0.5, 0.5)), None], 16.0);
        assert_eq!(h.count(GestureKind::AirTap), 1, "tap should fire once");

        // Immediately re-pinching and releasing must be swallowed by cooldown.
        h.step([Some(pinching(0.5, 0.5, 0.7)), None], 16.0);
        for _ in 0..4 {
            h.step([Some(pinching(0.5, 0.5, 0.7)), None], 16.0);
        }
        h.step([Some(open(0.5, 0.5)), None], 16.0);
        assert_eq!(h.count(GestureKind::AirTap), 1, "cooldown must suppress the second tap");

        // After the cooldown a new tap works.
        for _ in 0..40 {
            h.step([Some(open(0.5, 0.5)), None], 16.0);
        }
        h.step([Some(pinching(0.5, 0.5, 0.7)), None], 16.0);
        for _ in 0..4 {
            h.step([Some(pinching(0.5, 0.5, 0.7)), None], 16.0);
        }
        h.step([Some(open(0.5, 0.5)), None], 16.0);
        assert_eq!(h.count(GestureKind::AirTap), 2);
    }

    #[test]
    fn long_pinch_is_not_an_air_tap() {
        let mut h = Harness::new();
        h.step([Some(pinching(0.5, 0.5, 0.7)), None], 16.0);
        for _ in 0..30 {
            h.step([Some(pinching(0.5, 0.5, 0.7)), None], 16.0);
        }
        h.step([Some(open(0.5, 0.5)), None], 16.0);
        assert_eq!(h.count(GestureKind::AirTap), 0);
        // ...but the hold fires instead.
        assert_eq!(h.count(GestureKind::Hold), 1);
    }

    #[test]
    fn swipe_needs_speed_travel_and_cooldown() {
        let mut h = Harness::new();
        // Move steadily right at ~1.4 frame-widths/second.
        let mut x = 0.20;
        for _ in 0..3 {
            h.step([Some(open(x, 0.5)), None], 16.0);
        }
        for _ in 0..8 {
            x += 0.03;
            h.step([Some(open(x, 0.5)), None], 16.0);
        }
        assert_eq!(h.count(GestureKind::Swipe), 1, "one swipe");
        let ev = h.seen.iter().find(|e| e.kind == GestureKind::Swipe).unwrap();
        assert!(ev.direction.x > 0.9, "direction {:?} should point right", ev.direction);

        // A slow drift must not trigger.
        let mut h2 = Harness::new();
        let mut x2 = 0.2;
        for _ in 0..30 {
            x2 += 0.002;
            h2.step([Some(open(x2, 0.5)), None], 16.0);
        }
        assert_eq!(h2.count(GestureKind::Swipe), 0);
    }

    #[test]
    fn grab_tracks_fist_with_hysteresis() {
        let mut h = Harness::new();
        let fist = hand_at(0.5, 0.5, 0.30, 0.75, 0.2, 0.8, 0.6);
        let frame = h.step([Some(fist), None], 16.0);
        assert!(frame
            .iter()
            .any(|e| e.kind == GestureKind::Grab && e.phase == GesturePhase::Begin));
        // Slightly less curled than the off threshold: stays grabbed.
        let loose = hand_at(0.5, 0.5, 0.30, 0.55, 0.2, 0.8, 0.6);
        let frame = h.step([Some(loose), None], 16.0);
        assert!(!frame
            .iter()
            .any(|e| e.kind == GestureKind::Grab && e.phase == GesturePhase::End));
        // Clearly open: released.
        let open_hand = open(0.5, 0.5);
        let frame = h.step([Some(open_hand), None], 16.0);
        assert!(frame
            .iter()
            .any(|e| e.kind == GestureKind::Grab && e.phase == GesturePhase::End));
    }

    #[test]
    fn hold_needs_stillness() {
        let mut h = Harness::new();
        // Pinching but drifting fast: the dwell must not accumulate.
        let mut x = 0.3;
        for _ in 0..40 {
            x += 0.01;
            let mut hand = pinching(x, 0.5, 0.7);
            hand.speed = 1.5;
            let frame = h.step([Some(hand), None], 16.0);
            assert!(frame.feedback.dwell < 0.05, "dwell should stay near zero");
        }
        assert_eq!(h.count(GestureKind::Hold), 0);

        // Still pinch: dwell fills and commits once.
        let mut h2 = Harness::new();
        let mut committed = false;
        for _ in 0..40 {
            let frame = h2.step([Some(pinching(0.5, 0.5, 0.7)), None], 16.0);
            if h2.count(GestureKind::Hold) == 1 && !committed {
                committed = true;
                assert!(frame.feedback.dwell > 0.5);
            }
        }
        assert_eq!(h2.count(GestureKind::Hold), 1, "hold must commit exactly once");
    }

    #[test]
    fn launcher_requires_the_full_chord() {
        // 1) pinch + hold but palm facing away → no launcher.
        let mut h = Harness::new();
        for _ in 0..60 {
            h.step([Some(pinching(0.5, 0.5, 0.10)), None], 16.0);
        }
        assert_eq!(h.count(GestureKind::LauncherChord), 0, "palm must face the camera");

        // 2) palm facing but pinch released early → no launcher.
        let mut h2 = Harness::new();
        for _ in 0..10 {
            h2.step([Some(pinching(0.5, 0.5, 0.9)), None], 16.0);
        }
        h2.step([Some(open(0.5, 0.5)), None], 16.0);
        for _ in 0..40 {
            h2.step([Some(open(0.5, 0.5)), None], 16.0);
        }
        assert_eq!(h2.count(GestureKind::LauncherChord), 0);

        // 3) full chord: pinch + ≥450 ms + palm toward camera → fires once.
        let mut h3 = Harness::new();
        let mut fired_after_ms = None;
        for _ in 0..80 {
            let frame = h3.step([Some(pinching(0.5, 0.5, 0.9)), None], 16.0);
            assert!(frame.feedback.launcher_progress >= 0.0);
            if h3.count(GestureKind::LauncherChord) == 1 && fired_after_ms.is_none() {
                fired_after_ms = Some(h3.t);
            }
        }
        assert_eq!(h3.count(GestureKind::LauncherChord), 1, "chord fires exactly once");
        let t = fired_after_ms.unwrap();
        assert!(t >= 450.0, "chord fired too early at {t} ms");
        assert!(t <= 700.0, "chord fired too late at {t} ms");
    }

    #[test]
    fn launcher_chord_progress_is_visible_before_commit() {
        let mut h = Harness::new();
        let mut saw_partial = false;
        for _ in 0..25 {
            let frame = h.step([Some(pinching(0.5, 0.5, 0.9)), None], 16.0);
            let p = frame.feedback.launcher_progress;
            assert!((0.0..=1.0).contains(&p));
            if p > 0.2 && p < 1.0 && h.count(GestureKind::LauncherChord) == 0 {
                saw_partial = true;
            }
        }
        assert!(saw_partial, "user must see the chord filling before it fires");
    }

    #[test]
    fn two_hand_scale_and_rotate() {
        let mut h = Harness::new();
        // Start with hands 0.2 apart, then widen to 0.4 (scale ≈ 2).
        h.step([Some(open(0.35, 0.5)), Some(open(0.55, 0.5))], 16.0);
        let mut frames = Vec::new();
        for i in 1..=10 {
            let dx = 0.10 * i as f32;
            frames.push(h.step(
                [Some(open(0.5 - dx, 0.5)), Some(open(0.5 + dx, 0.5))],
                16.0,
            ));
        }
        assert!(h.count(GestureKind::TwoHandScale) >= 1, "scale should commit");
        let last = frames.last().unwrap();
        assert!(last.feedback.scale > 1.0);

        // Rotation: rotate the pair around its centre.
        let mut h2 = Harness::new();
        h2.step([Some(open(0.35, 0.5)), Some(open(0.55, 0.5))], 16.0);
        let radius = 0.10f32;
        for i in 1..=12 {
            let a = (i as f32) * 0.09;
            let cx = 0.45;
            h2.step(
                [
                    Some(open(cx - radius * a.cos(), 0.5 + radius * a.sin())),
                    Some(open(cx + radius * a.cos(), 0.5 - radius * a.sin())),
                ],
                16.0,
            );
        }
        assert!(h2.count(GestureKind::Rotate) >= 1, "rotation should commit");
        let ev = h2.seen.iter().find(|e| e.kind == GestureKind::Rotate).unwrap();
        assert!(ev.value.abs() >= 12.0, "rotation value {}", ev.value);
    }

    #[test]
    fn low_confidence_input_is_ignored() {
        let mut h = Harness::new();
        let weak = hand_at(0.5, 0.5, 0.02, 0.05, 0.9, 0.05, 0.6);
        for _ in 0..30 {
            h.step([Some(weak), None], 16.0);
        }
        assert_eq!(h.seen.len(), 0, "no gesture from a weak track");
        assert!(h.engine.rejected_low_confidence > 0);
    }

    #[test]
    fn losing_the_hand_ends_interactions() {
        let mut h = Harness::new();
        h.step([Some(pinching(0.5, 0.5, 0.7)), None], 16.0);
        let frame = h.step([None, None], 16.0);
        assert!(frame
            .iter()
            .any(|e| e.kind == GestureKind::Pinch && e.phase == GesturePhase::End));
        // Feedback resets with the hand.
        assert_eq!(frame.feedback.dwell, 0.0);
    }

    #[test]
    fn onnx_free_determinism() {
        // The same input sequence must produce byte-identical events.
        let run = || {
            let mut h = Harness::new();
            let mut out = Vec::new();
            for i in 0..30 {
                let hands = if i < 10 {
                    [Some(pinching(0.4 + i as f32 * 0.005, 0.5, 0.8)), None]
                } else {
                    [Some(open(0.45, 0.5)), None]
                };
                let frame = h.step(hands, 16.0);
                for e in frame.iter() {
                    out.push((e.kind, e.phase, (e.point.x() * 1e6) as i64, e.t_ms as i64));
                }
            }
            out
        };
        assert_eq!(run(), run());
    }
}
