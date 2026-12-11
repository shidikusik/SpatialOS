//! Continuous runtime invariants.
//!
//! Every frame the app feeds [`Vitals`] in; [`Diagnostics::check`] returns a
//! [`Badge`] that the renderer paints in-world. Faults are *surfaced*, never
//! fatal: a broken transform or a stale frame degrades the badge and drops the
//! offending frame, but the shell keeps running so the user can still reach the
//! settings sheet and re-open the camera.

use crate::geom::Affine2;

/// Severity of a diagnostic finding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    /// Everything within spec.
    Ok,
    /// Degraded but usable (e.g. frame pacing above target).
    Warn,
    /// An invariant is broken; the affected feature is bypassed.
    Fault,
}

impl Severity {
    pub fn label(self) -> &'static str {
        match self {
            Severity::Ok => "NOMINAL",
            Severity::Warn => "DEGRADED",
            Severity::Fault => "FAULT",
        }
    }
    /// Blink phase threshold for the badge (faults pulse).
    pub fn pulses(self) -> bool {
        matches!(self, Severity::Fault)
    }
}

/// One named invariant result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Invariant {
    FrameFreshness,
    TransformInvertible,
    MirrorParity,
    TrackingConfidence,
    FramePacing,
    DepthRange,
    RayFiniteness,
    AudioQueue,
    PaletteContrast,
}

impl Invariant {
    pub fn label(self) -> &'static str {
        match self {
            Invariant::FrameFreshness => "FRAME FRESHNESS",
            Invariant::TransformInvertible => "TRANSFORM DET",
            Invariant::MirrorParity => "MIRROR PARITY",
            Invariant::TrackingConfidence => "TRACK CONFIDENCE",
            Invariant::FramePacing => "FRAME PACING",
            Invariant::DepthRange => "DEPTH RANGE",
            Invariant::RayFiniteness => "RAY FINITE",
            Invariant::AudioQueue => "AUDIO QUEUE",
            Invariant::PaletteContrast => "PALETTE CONTRAST",
        }
    }
}

/// A single finding.
#[derive(Clone, Copy, Debug)]
pub struct Finding {
    pub invariant: Invariant,
    pub severity: Severity,
    /// Short human-readable explanation shown in the inspector.
    pub detail: &'static str,
}

/// Everything the diagnostics layer needs to judge one frame.
#[derive(Clone, Copy, Debug)]
pub struct Vitals {
    /// Age of the frame currently displayed, ms.
    pub frame_age_ms: f32,
    /// Configured maximum frame age, ms.
    pub max_frame_age_ms: f32,
    /// The full camera→NDC→world→panel transform chain, as composed.
    pub chain_det: f32,
    /// Mirror flags that must all agree: renderer, tracker, camera model.
    pub mirror_render: bool,
    pub mirror_tracker: bool,
    pub mirror_camera: bool,
    /// Mean tracking confidence this frame (0 when no hand).
    pub tracking_confidence: f32,
    pub hands_present: u8,
    /// Smoothed frame time and the target frame time, both ms.
    pub frame_ms: f32,
    pub target_ms: f32,
    /// Estimated hand depth, metres.
    pub depth_m: f32,
    /// Cursor world position (checked for finiteness).
    pub cursor: (f32, f32, f32),
    /// Audio queue depth and dropped count.
    pub audio_queue: usize,
    pub audio_dropped: usize,
    /// Worst text-contrast ratio in the current palette.
    pub min_contrast: f32,
    /// Pipeline label for the badge ("STREAMING", "FAULTED: …").
    pub pipeline: &'static str,
}

impl Default for Vitals {
    fn default() -> Self {
        Vitals {
            frame_age_ms: 0.0,
            max_frame_age_ms: 250.0,
            chain_det: 1.0,
            mirror_render: false,
            mirror_tracker: false,
            mirror_camera: false,
            tracking_confidence: 0.0,
            hands_present: 0,
            frame_ms: 8.33,
            target_ms: 8.33,
            depth_m: 0.9,
            cursor: (0.0, 0.0, -0.9),
            audio_queue: 0,
            audio_dropped: 0,
            min_contrast: 7.0,
            pipeline: "STREAMING",
        }
    }
}

/// The in-world status badge.
#[derive(Clone, Copy, Debug)]
pub struct Badge {
    pub severity: Severity,
    pub headline: &'static str,
    pub detail: &'static str,
    /// Number of findings at or above `Warn`.
    pub count: u8,
    /// True when the app should bypass processing this frame.
    pub drop_frame: bool,
}

impl Default for Badge {
    fn default() -> Self {
        Badge {
            severity: Severity::Ok,
            headline: "NOMINAL",
            detail: "ALL INVARIANTS HOLD",
            count: 0,
            drop_frame: false,
        }
    }
}

impl Badge {
    /// `0..1` blink phase for fault pulsing.
    pub fn blink(&self, now_ms: f64) -> f32 {
        if !self.severity.pulses() {
            return 1.0;
        }
        let phase = (now_ms as f32 / 420.0).rem_euclid(1.0);
        (0.45 + 0.55 * (phase * core::f32::consts::TAU).sin().abs()).clamp(0.0, 1.0)
    }

    pub fn color_index(&self) -> u8 {
        match self.severity {
            Severity::Ok => 0,
            Severity::Warn => 1,
            Severity::Fault => 2,
        }
    }
}

/// Rolling diagnostics collector.
#[derive(Clone, Debug)]
pub struct Diagnostics {
    findings: [Option<Finding>; 8],
    len: usize,
    badge: Badge,
    pub frames_checked: u64,
    pub faults: u64,
    pub warnings: u64,
    pub dropped_frames: u64,
    last_fault_ms: f64,
    /// Minimum observed transform determinant (must never reach 0).
    pub min_observed_det: f32,
}

impl Default for Diagnostics {
    fn default() -> Self {
        Diagnostics {
            findings: [None; 8],
            len: 0,
            badge: Badge::default(),
            frames_checked: 0,
            faults: 0,
            warnings: 0,
            dropped_frames: 0,
            last_fault_ms: f64::NEG_INFINITY,
            min_observed_det: f32::INFINITY,
        }
    }
}

impl Diagnostics {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn findings(&self) -> impl Iterator<Item = &Finding> {
        self.findings[..self.len].iter().filter_map(|f| f.as_ref())
    }

    pub fn badge(&self) -> &Badge {
        &self.badge
    }

    pub fn last_fault_ms(&self) -> f64 {
        self.last_fault_ms
    }

    fn push(&mut self, f: Finding) {
        if self.len < self.findings.len() {
            self.findings[self.len] = Some(f);
            self.len += 1;
        } else if let Some(slot) = self.findings.iter_mut().find(|s| {
            s.map(|x| x.severity < f.severity).unwrap_or(true)
        }) {
            *slot = Some(f);
        }
    }

    fn report(&mut self, invariant: Invariant, severity: Severity, detail: &'static str) {
        if severity == Severity::Ok {
            return;
        }
        self.push(Finding { invariant, severity, detail });
        match severity {
            Severity::Fault => self.faults += 1,
            Severity::Warn => self.warnings += 1,
            Severity::Ok => {}
        }
    }

    /// Evaluate every invariant. Cheap: branches only, no allocation.
    pub fn check(&mut self, v: &Vitals, now_ms: f64) -> Badge {
        self.len = 0;
        self.frames_checked += 1;
        self.min_observed_det = self.min_observed_det.min(v.chain_det.abs());

        // 1. Frame freshness — the single most important gate.
        let stale = !v.frame_age_ms.is_finite() || v.frame_age_ms > v.max_frame_age_ms;
        if stale {
            self.report(Invariant::FrameFreshness, Severity::Fault, "FRAME STALE - DROPPED");
        }

        // 2. Transform invertibility.
        let det = v.chain_det;
        if !det.is_finite() || det.abs() < 1e-6 {
            self.report(Invariant::TransformInvertible, Severity::Fault, "SINGULAR TRANSFORM");
        }

        // 3. Mirror parity: all three consumers must agree, always.
        if v.mirror_render != v.mirror_tracker || v.mirror_tracker != v.mirror_camera {
            self.report(Invariant::MirrorParity, Severity::Fault, "MIRROR FLAG MISMATCH");
        }

        // 4. Tracking confidence.
        if v.hands_present > 0 && v.tracking_confidence < 0.25 {
            self.report(Invariant::TrackingConfidence, Severity::Warn, "LOW TRACK CONFIDENCE");
        }

        // 5. Frame pacing.
        if v.frame_ms > v.target_ms * 1.45 {
            self.report(Invariant::FramePacing, Severity::Warn, "FRAME PACING ABOVE TARGET");
        }

        // 6. Depth range.
        if !v.depth_m.is_finite() || v.depth_m < 0.05 || v.depth_m > 4.0 {
            self.report(Invariant::DepthRange, Severity::Warn, "DEPTH OUT OF RANGE");
        }

        // 7. Ray finiteness.
        let (cx, cy, cz) = v.cursor;
        if !cx.is_finite() || !cy.is_finite() || !cz.is_finite() || cz > 0.0 {
            self.report(Invariant::RayFiniteness, Severity::Fault, "RAY BEHIND CAMERA");
        }

        // 8. Audio queue health.
        if v.audio_queue > 24 || v.audio_dropped > 0 {
            self.report(Invariant::AudioQueue, Severity::Warn, "AUDIO QUEUE PRESSURE");
        }

        // 9. Palette contrast (accessibility is an invariant, not a nicety).
        if v.min_contrast < 4.5 {
            self.report(Invariant::PaletteContrast, Severity::Fault, "CONTRAST BELOW 4.5:1");
        }

        let fault = self.findings().any(|f| f.severity == Severity::Fault);
        let warn = self.findings().any(|f| f.severity == Severity::Warn);
        let count = self.len.min(255) as u8;
        let severity = if fault {
            Severity::Fault
        } else if warn {
            Severity::Warn
        } else {
            Severity::Ok
        };
        if fault {
            self.last_fault_ms = now_ms;
        }
        let (headline, detail) = match severity {
            Severity::Ok => ("NOMINAL", "ALL INVARIANTS HOLD"),
            Severity::Warn => {
                let f = self.findings().next().copied();
                ("DEGRADED", f.map(|f| f.invariant.label()).unwrap_or("CHECK INSPECTOR"))
            }
            Severity::Fault => {
                let f = self
                    .findings()
                    .find(|f| f.severity == Severity::Fault)
                    .copied();
                ("FAULT", f.map(|f| f.detail).unwrap_or("SEE INSPECTOR"))
            }
        };
        let drop = stale || fault_deferred(v);
        if drop {
            self.dropped_frames += 1;
        }
        self.badge = Badge { severity, headline, detail, count, drop_frame: drop };
        self.badge
    }

    /// Reset timers after a camera restart.
    pub fn reset_badge(&mut self) {
        self.len = 0;
        self.badge = Badge::default();
    }
}

/// A frame is dropped when the transform chain cannot be inverted.
fn fault_deferred(v: &Vitals) -> bool {
    !v.chain_det.is_finite() || v.chain_det.abs() < 1e-6
}

/// Verify a composed affine chain end-to-end (used at start-up and in tests):
/// the chain and its inverse must round-trip within `eps`.
pub fn verify_chain(chain: &Affine2, samples: &[(f32, f32)], eps: f32) -> bool {
    let Some(inv) = chain.inverse() else { return false };
    for &(x, y) in samples {
        let p = crate::geom::Vec2::new(x, y);
        let q = chain.apply(p);
        let r = inv.apply(q);
        if (r.x - p.x).abs() > eps || (r.y - p.y).abs() > eps {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nominal_vitals_produce_a_clean_badge() {
        let mut d = Diagnostics::new();
        let badge = d.check(&Vitals::default(), 0.0);
        assert_eq!(badge.severity, Severity::Ok);
        assert_eq!(badge.count, 0);
        assert!(!badge.drop_frame);
        assert_eq!(d.faults, 0);
        assert_eq!(badge.blink(1234.0), 1.0);
    }

    #[test]
    fn stale_frames_fault_and_drop() {
        let mut d = Diagnostics::new();
        let v = Vitals { frame_age_ms: 900.0, ..Default::default() };
        let badge = d.check(&v, 500.0);
        assert_eq!(badge.severity, Severity::Fault);
        assert!(badge.drop_frame);
        assert_eq!(d.dropped_frames, 1);
        assert!(d.findings().any(|f| f.invariant == Invariant::FrameFreshness));
        assert!(badge.blink(600.0) >= 0.45 && badge.blink(600.0) <= 1.0);
    }

    #[test]
    fn singular_transforms_are_caught() {
        let mut d = Diagnostics::new();
        let v = Vitals { chain_det: 0.0, ..Default::default() };
        let badge = d.check(&v, 0.0);
        assert_eq!(badge.severity, Severity::Fault);
        assert!(badge.drop_frame);
        assert!(d.findings().any(|f| f.invariant == Invariant::TransformInvertible));
        assert_eq!(d.min_observed_det, 0.0);
    }

    #[test]
    fn mirror_mismatch_is_a_fault() {
        let mut d = Diagnostics::new();
        let v = Vitals { mirror_render: true, mirror_tracker: false, ..Default::default() };
        let badge = d.check(&v, 0.0);
        assert_eq!(badge.severity, Severity::Fault);
        assert!(d.findings().any(|f| f.invariant == Invariant::MirrorParity));
    }

    #[test]
    fn warnings_do_not_drop_frames() {
        let mut d = Diagnostics::new();
        let v = Vitals {
            frame_ms: 20.0,
            hands_present: 1,
            tracking_confidence: 0.1,
            depth_m: 6.0,
            ..Default::default()
        };
        let badge = d.check(&v, 0.0);
        assert_eq!(badge.severity, Severity::Warn);
        assert!(!badge.drop_frame);
        assert!(badge.count >= 2);
        assert_eq!(d.dropped_frames, 0);
    }

    #[test]
    fn contrast_and_audio_are_invariants() {
        let mut d = Diagnostics::new();
        let v = Vitals { min_contrast: 3.1, audio_queue: 40, audio_dropped: 2, ..Default::default() };
        let badge = d.check(&v, 0.0);
        assert_eq!(badge.severity, Severity::Fault);
        assert!(d.findings().any(|f| f.invariant == Invariant::PaletteContrast));
        assert!(d.findings().any(|f| f.invariant == Invariant::AudioQueue));
    }

    #[test]
    fn non_finite_rays_are_caught() {
        let mut d = Diagnostics::new();
        let v = Vitals { cursor: (f32::NAN, 0.0, -0.9), ..Default::default() };
        let badge = d.check(&v, 0.0);
        assert_eq!(badge.severity, Severity::Fault);
        // A cursor behind the camera too.
        let mut d2 = Diagnostics::new();
        let v2 = Vitals { cursor: (0.0, 0.0, 0.5), ..Default::default() };
        assert_eq!(d2.check(&v2, 0.0).severity, Severity::Fault);
    }

    #[test]
    fn findings_are_bounded() {
        let mut d = Diagnostics::new();
        let v = Vitals {
            frame_age_ms: 999.0,
            chain_det: 0.0,
            mirror_render: true,
            frame_ms: 40.0,
            hands_present: 1,
            tracking_confidence: 0.0,
            depth_m: 9.0,
            cursor: (0.0, 0.0, 3.0),
            audio_queue: 99,
            audio_dropped: 9,
            min_contrast: 1.0,
            ..Default::default()
        };
        d.check(&v, 0.0);
        assert!(d.findings().count() <= 8);
        assert!(d.faults >= 4);
    }

    #[test]
    fn chain_verification_roundtrips() {
        let chain = Affine2 { a: 2.0, b: 0.1, c: -0.4, d: 1.6, tx: 3.0, ty: -2.0 };
        let samples = [(0.0, 0.0), (10.0, 20.0), (-5.0, 7.5)];
        assert!(verify_chain(&chain, &samples, 1e-4));
        let singular = Affine2 { a: 0.0, b: 0.0, c: 0.0, d: 0.0, tx: 1.0, ty: 1.0 };
        assert!(!verify_chain(&singular, &samples, 1e-4));
    }
}
