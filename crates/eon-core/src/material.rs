//! Material You (Material Design 3) design tokens for a *spatial* shell:
//! shape, typography, state layers, elevation, motion springs, signed-distance
//! geometry and the component metrics every panel is built from.
//!
//! All lengths are expressed in Material's density-independent points (`dp`) and
//! converted to metres with [`dp_to_m`]. At the default `1 dp = 1.2 mm`, a
//! 24 dp headline reads comfortably on a panel floating 0.9 m away.
//!
//! The SDF helpers here are the *CPU mirror* of the WGSL in
//! `crates/eon-app/shaders/panel.wgsl`: the hit-testing and the pixels use the
//! same maths, so a pill button's hit volume matches its painted shape exactly.

use crate::palette::Rgba8;

/// 1 dp in metres at the shell's nominal viewing distance.
pub const DP_TO_M: f32 = 0.0012;

#[inline]
pub fn dp_to_m(dp: f32) -> f32 {
    dp * DP_TO_M
}

#[inline]
pub fn m_to_dp(m: f32) -> f32 {
    m / DP_TO_M
}

// ---------------------------------------------------------------------------
// Shape tokens
// ---------------------------------------------------------------------------

/// M3 shape scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    None,
    ExtraSmall,
    Small,
    Medium,
    Large,
    ExtraLarge,
    /// Fully rounded (pill): radius = min(w, h) / 2.
    Full,
}

impl Shape {
    /// Corner radius in dp (M3 baseline scale).
    pub fn radius_dp(self) -> f32 {
        match self {
            Shape::None => 0.0,
            Shape::ExtraSmall => 4.0,
            Shape::Small => 8.0,
            Shape::Medium => 12.0,
            Shape::Large => 16.0,
            Shape::ExtraLarge => 28.0,
            Shape::Full => 1000.0,
        }
    }

    pub fn radius_m(self) -> f32 {
        dp_to_m(self.radius_dp())
    }

    /// Effective corner radius for a concrete box (pills clamp to the short side).
    pub fn radius_for(self, w: f32, h: f32) -> f32 {
        match self {
            Shape::Full => w.min(h) * 0.5,
            other => other.radius_m().min(w.min(h) * 0.5),
        }
    }

    /// The M3 component defaults, surfaced so panels never hardcode radii.
    pub fn nav_rail() -> Shape {
        Shape::Large
    }
    pub fn filled_button() -> Shape {
        Shape::Full
    }
    pub fn card() -> Shape {
        Shape::Medium
    }
    pub fn chip() -> Shape {
        Shape::Small
    }
    pub fn sheet() -> Shape {
        Shape::ExtraLarge
    }
    pub fn slider_track() -> Shape {
        Shape::Full
    }
}

// ---------------------------------------------------------------------------
// Signed distance fields (CPU mirror of panel.wgsl)
// ---------------------------------------------------------------------------

/// Signed distance to a rounded box centred on the origin.
/// Negative inside, positive outside, in the same units as the inputs.
#[inline]
pub fn sd_rounded_box(px: f32, py: f32, half_w: f32, half_h: f32, radius: f32) -> f32 {
    let r = radius.min(half_w.min(half_h)).max(0.0);
    let qx = px.abs() - (half_w - r);
    let qy = py.abs() - (half_h - r);
    let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
    let inside = qx.max(qy).min(0.0);
    outside + inside - r
}

/// Signed distance to a circle.
#[inline]
pub fn sd_circle(px: f32, py: f32, radius: f32) -> f32 {
    (px * px + py * py).sqrt() - radius
}

/// Signed distance to an annulus (ring) of `radius` and `thickness`.
#[inline]
pub fn sd_ring(px: f32, py: f32, radius: f32, thickness: f32) -> f32 {
    let d = (px * px + py * py).sqrt() - radius;
    d.abs() - thickness * 0.5
}

/// Signed distance to a circular arc from `start` to `end` radians (y-up).
pub fn sd_arc(px: f32, py: f32, radius: f32, start: f32, end: f32, thickness: f32) -> f32 {
    use core::f32::consts::PI;
    let mut a = py.atan2(px);
    let s = start;
    let mut e = end;
    // Normalise so the arc is the short way round from s to e.
    while e < s {
        e += 2.0 * PI;
    }
    while a < s {
        a += 2.0 * PI;
    }
    if a <= e {
        let d = (px * px + py * py).sqrt() - radius;
        d.abs() - thickness * 0.5
    } else {
        // Outside the sweep: distance to the nearer end cap.
        let p0 = (s.cos() * radius, s.sin() * radius);
        let p1 = (e.cos() * radius, e.sin() * radius);
        let d0 = ((px - p0.0).powi(2) + (py - p0.1).powi(2)).sqrt();
        let d1 = ((px - p1.0).powi(2) + (py - p1.1).powi(2)).sqrt();
        d0.min(d1) - thickness * 0.5
    }
}

/// Anti-aliased coverage from a signed distance, matching the WGSL smoothing.
#[inline]
pub fn sdf_coverage(distance: f32, aa_width: f32) -> f32 {
    let w = aa_width.max(1e-6);
    (0.5 - distance / w).clamp(0.0, 1.0)
}

/// Whether a point is inside a rounded panel (used for hit-testing volumes).
#[inline]
pub fn point_in_rounded_box(p: (f32, f32), half: (f32, f32), radius: f32) -> bool {
    sd_rounded_box(p.0, p.1, half.0, half.1, radius) <= 0.0
}

// ---------------------------------------------------------------------------
// Typography
// ---------------------------------------------------------------------------

/// M3 type roles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypeRole {
    DisplayLarge,
    DisplayMedium,
    DisplaySmall,
    HeadlineLarge,
    HeadlineMedium,
    HeadlineSmall,
    TitleLarge,
    TitleMedium,
    TitleSmall,
    BodyLarge,
    BodyMedium,
    BodySmall,
    LabelLarge,
    LabelMedium,
    LabelSmall,
}

/// Stroke weight of the embedded display face.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weight {
    Regular,
    Medium,
    Bold,
}

impl Weight {
    /// Stroke width in dp relative to the font size.
    pub fn stroke_ratio(self) -> f32 {
        match self {
            Weight::Regular => 0.075,
            Weight::Medium => 0.098,
            Weight::Bold => 0.128,
        }
    }
}

/// Fully resolved type style.
#[derive(Clone, Copy, Debug)]
pub struct TypeStyle {
    pub size_dp: f32,
    pub line_height_dp: f32,
    pub tracking_dp: f32,
    pub weight: Weight,
    pub role: TypeRole,
}

impl TypeStyle {
    pub fn size_m(&self) -> f32 {
        dp_to_m(self.size_dp)
    }
    pub fn line_height_m(&self) -> f32 {
        dp_to_m(self.line_height_dp)
    }
    pub fn stroke_m(&self) -> f32 {
        dp_to_m(self.size_dp * self.weight.stroke_ratio())
    }
    /// Whether numerals should be tabular (fixed advance) — true for every role
    /// that shows live telemetry.
    pub fn tabular(&self) -> bool {
        matches!(
            self.role,
            TypeRole::LabelLarge
                | TypeRole::LabelMedium
                | TypeRole::LabelSmall
                | TypeRole::BodyMedium
                | TypeRole::BodySmall
                | TypeRole::TitleSmall
        )
    }
}

/// M3 baseline type scale (size / line-height / tracking, in dp).
pub fn type_style(role: TypeRole) -> TypeStyle {
    let (size, lh, tr, weight) = match role {
        TypeRole::DisplayLarge => (57.0, 64.0, -0.25, Weight::Regular),
        TypeRole::DisplayMedium => (45.0, 52.0, 0.0, Weight::Regular),
        TypeRole::DisplaySmall => (36.0, 44.0, 0.0, Weight::Regular),
        TypeRole::HeadlineLarge => (32.0, 40.0, 0.0, Weight::Regular),
        TypeRole::HeadlineMedium => (28.0, 36.0, 0.0, Weight::Regular),
        TypeRole::HeadlineSmall => (24.0, 32.0, 0.0, Weight::Regular),
        TypeRole::TitleLarge => (22.0, 28.0, 0.0, Weight::Medium),
        TypeRole::TitleMedium => (16.0, 24.0, 0.15, Weight::Medium),
        TypeRole::TitleSmall => (14.0, 20.0, 0.1, Weight::Medium),
        TypeRole::BodyLarge => (16.0, 24.0, 0.5, Weight::Regular),
        TypeRole::BodyMedium => (14.0, 20.0, 0.25, Weight::Regular),
        TypeRole::BodySmall => (12.0, 16.0, 0.4, Weight::Regular),
        TypeRole::LabelLarge => (14.0, 20.0, 0.1, Weight::Medium),
        TypeRole::LabelMedium => (12.0, 16.0, 0.5, Weight::Medium),
        TypeRole::LabelSmall => (11.0, 16.0, 0.5, Weight::Medium),
    };
    TypeStyle { size_dp: size, line_height_dp: lh, tracking_dp: tr, weight, role }
}

// ---------------------------------------------------------------------------
// State layers & elevation
// ---------------------------------------------------------------------------

/// Interaction state of a surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InteractionState {
    Enabled,
    Hovered,
    Focused,
    Pressed,
    Dragged,
    Disabled,
}

impl InteractionState {
    /// M3 state-layer opacity on top of the surface colour.
    pub fn layer_opacity(self) -> f32 {
        match self {
            InteractionState::Enabled => 0.0,
            InteractionState::Hovered => 0.08,
            InteractionState::Focused => 0.10,
            InteractionState::Pressed => 0.10,
            InteractionState::Dragged => 0.16,
            InteractionState::Disabled => 0.38, // content opacity, no layer
        }
    }

    /// Content (text/icon) opacity for disabled states.
    pub fn content_opacity(self) -> f32 {
        match self {
            InteractionState::Disabled => 0.38,
            _ => 1.0,
        }
    }

    pub fn is_active(self) -> bool {
        matches!(
            self,
            InteractionState::Hovered
                | InteractionState::Focused
                | InteractionState::Pressed
                | InteractionState::Dragged
        )
    }
}

/// M3 elevation levels. Elevation is expressed as *tone*, not as a blurred
/// shadow: over a camera feed, haze destroys legibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elevation {
    Level0,
    Level1,
    Level2,
    Level3,
    Level4,
    Level5,
}

impl Elevation {
    pub fn index(self) -> u8 {
        match self {
            Elevation::Level0 => 0,
            Elevation::Level1 => 1,
            Elevation::Level2 => 2,
            Elevation::Level3 => 3,
            Elevation::Level4 => 4,
            Elevation::Level5 => 5,
        }
    }

    /// How much the surface moves towards the viewer, in metres. Used for the
    /// depth-parallax of a panel and for occlusion ordering.
    pub fn z_offset_m(self) -> f32 {
        dp_to_m(match self {
            Elevation::Level0 => 0.0,
            Elevation::Level1 => 1.0,
            Elevation::Level2 => 3.0,
            Elevation::Level3 => 6.0,
            Elevation::Level4 => 8.0,
            Elevation::Level5 => 12.0,
        })
    }

    /// Hairline outline alpha: crisper at low elevation, softer when raised.
    pub fn outline_alpha(self) -> f32 {
        match self {
            Elevation::Level0 => 0.55,
            Elevation::Level1 => 0.48,
            Elevation::Level2 => 0.42,
            Elevation::Level3 => 0.36,
            Elevation::Level4 => 0.32,
            Elevation::Level5 => 0.28,
        }
    }
}

// ---------------------------------------------------------------------------
// Motion: M3 spring physics
// ---------------------------------------------------------------------------

/// Damped spring parameters. M3 motion is *always* spring-based; linear easing
/// makes spatial movement feel mechanical.
#[derive(Clone, Copy, Debug)]
pub struct SpringSpec {
    pub stiffness: f32,
    pub damping: f32,
    pub mass: f32,
}

impl SpringSpec {
    /// Expressive: launcher bloom, panel entrance, focus rings. Deliberately
    /// overshoots.
    pub const fn expressive() -> Self {
        SpringSpec { stiffness: 420.0, damping: 26.0, mass: 1.0 }
    }
    /// Standard: utility controls (chips, sliders, toggles). No overshoot.
    pub const fn standard() -> Self {
        SpringSpec { stiffness: 340.0, damping: 42.0, mass: 1.0 }
    }
    /// Snappy: state layers and hover ticks.
    pub const fn snappy() -> Self {
        SpringSpec { stiffness: 900.0, damping: 62.0, mass: 1.0 }
    }
    /// Gentle: sheet entrance and large spatial moves.
    pub const fn gentle() -> Self {
        SpringSpec { stiffness: 180.0, damping: 26.0, mass: 1.0 }
    }

    pub fn damping_ratio(&self) -> f32 {
        self.damping / (2.0 * (self.stiffness * self.mass).sqrt())
    }

    pub fn is_underdamped(&self) -> bool {
        self.damping_ratio() < 1.0
    }
}

/// One scalar spring state, integrated with a semi-implicit scheme that is
/// stable for the large frame deltas a spatial shell can hit (app resume,
/// display sleep).
#[derive(Clone, Copy, Debug, Default)]
pub struct Spring {
    pub value: f32,
    pub velocity: f32,
}

impl Spring {
    pub fn new(value: f32) -> Self {
        Spring { value, velocity: 0.0 }
    }

    pub fn reset(&mut self, value: f32) {
        self.value = value;
        self.velocity = 0.0;
    }

    /// Advance towards `target`. `dt` in seconds; clamped internally.
    pub fn step(&mut self, spec: SpringSpec, target: f32, dt: f32) -> f32 {
        let mut remaining = dt.clamp(0.0, 0.25);
        // Sub-step so stiff springs stay stable at low frame rates.
        const SUBSTEP: f32 = 1.0 / 240.0;
        while remaining > 0.0 {
            let step = remaining.min(SUBSTEP);
            let accel = (spec.stiffness * (target - self.value) - spec.damping * self.velocity)
                / spec.mass.max(1e-4);
            self.velocity += accel * step;
            self.value += self.velocity * step;
            remaining -= step;
        }
        if !self.value.is_finite() {
            self.value = target;
            self.velocity = 0.0;
        }
        self.value
    }

    /// `0..1` progress from `from` to `to` (for state-layer interpolation).
    pub fn progress(&self, from: f32, to: f32) -> f32 {
        let span = to - from;
        if span.abs() < 1e-6 {
            1.0
        } else {
            ((self.value - from) / span).clamp(0.0, 1.0)
        }
    }

    pub fn settled(&self, target: f32, eps: f32) -> bool {
        (self.value - target).abs() < eps && self.velocity.abs() < eps * 4.0
    }
}

/// A 2D spring pair for panel position / drag follow.
#[derive(Clone, Copy, Debug, Default)]
pub struct Spring2 {
    pub x: Spring,
    pub y: Spring,
}

impl Spring2 {
    pub fn new(x: f32, y: f32) -> Self {
        Spring2 { x: Spring::new(x), y: Spring::new(y) }
    }
    pub fn step(&mut self, spec: SpringSpec, tx: f32, ty: f32, dt: f32) -> (f32, f32) {
        (self.x.step(spec, tx, dt), self.y.step(spec, ty, dt))
    }
    pub fn reset(&mut self, x: f32, y: f32) {
        self.x.reset(x);
        self.y.reset(y);
    }
}

/// Motion duration helpers for the few cases where a spring is not appropriate
/// (e.g. deterministic debug-overlay fades).
pub fn duration_ms(spec: SpringSpec) -> f32 {
    // 4 time-constants of a critically damped spring ≈ visually settled.
    let omega = (spec.stiffness / spec.mass.max(1e-4)).sqrt();
    (4.0 / omega.max(1e-3)) * 1000.0
}

// ---------------------------------------------------------------------------
// Component metrics (spatial hit volumes included)
// ---------------------------------------------------------------------------

/// Generous hit volumes: the spec asks for comfortable targets in 3D, where
/// pointing precision is lower than with a mouse.
#[derive(Clone, Copy, Debug)]
pub struct HitVolume {
    /// Extra padding around the painted shape, in dp.
    pub padding_dp: f32,
    /// Extra depth in front of / behind the panel, in dp.
    pub depth_dp: f32,
}

impl HitVolume {
    pub const COMFORTABLE: HitVolume = HitVolume { padding_dp: 8.0, depth_dp: 40.0 };
    pub const LARGE: HitVolume = HitVolume { padding_dp: 14.0, depth_dp: 60.0 };

    pub fn padding_m(self) -> f32 {
        dp_to_m(self.padding_dp)
    }
    pub fn depth_m(self) -> f32 {
        dp_to_m(self.depth_dp)
    }

    /// Expand half extents by the padding.
    pub fn expand(self, half_w: f32, half_h: f32) -> (f32, f32) {
        let p = self.padding_m();
        (half_w + p, half_h + p)
    }
}

/// Layout metrics for the shell's floating components, all in dp.
pub struct Metrics;

impl Metrics {
    pub const NAV_RAIL_WIDTH: f32 = 88.0;
    pub const NAV_RAIL_ITEM: f32 = 64.0;
    pub const PILL_HEIGHT: f32 = 56.0;
    pub const PILL_MIN_WIDTH: f32 = 112.0;
    pub const CHIP_HEIGHT: f32 = 40.0;
    pub const SLIDER_HEIGHT: f32 = 44.0;
    pub const SLIDER_THUMB: f32 = 20.0;
    pub const SHEET_HANDLE_HEIGHT: f32 = 32.0;
    pub const CARD_PADDING: f32 = 20.0;
    pub const PANEL_TITLE_HEIGHT: f32 = 56.0;
    pub const PANEL_MIN_W: f32 = 260.0;
    pub const PANEL_MIN_H: f32 = 180.0;
    pub const PANEL_DEFAULT_W: f32 = 380.0;
    pub const PANEL_DEFAULT_H: f32 = 300.0;
    pub const PANEL_RESIZE_MIN: f32 = 200.0;
    pub const LAUNCHER_ITEM: f32 = 96.0;

    pub fn nav_rail_width_m() -> f32 {
        dp_to_m(Self::NAV_RAIL_WIDTH)
    }
    pub fn pill_height_m() -> f32 {
        dp_to_m(Self::PILL_HEIGHT)
    }
    pub fn panel_default_size_m() -> (f32, f32) {
        (dp_to_m(Self::PANEL_DEFAULT_W), dp_to_m(Self::PANEL_DEFAULT_H))
    }
}

/// The adaptive scrim that guarantees contrast over a changing camera image.
///
/// Panels sit on top of live passthrough, so the background behind a panel can
/// be anything from a white wall to a dark room. The scrim is a tonal wash
/// *behind* the surface whose opacity is derived from the local background
/// luminance, keeping interactive boundaries at ≥ 3:1.
#[derive(Clone, Copy, Debug)]
pub struct Scrim {
    pub color: Rgba8,
    pub opacity: f32,
    /// Blur-ish falloff radius in dp (painted as a soft SDF halo, not a real
    /// blur pass — keeps the pipeline single-pass and cheap).
    pub feather_dp: f32,
}

impl Scrim {
    /// Derive a scrim for a background of the given luminance.
    pub fn for_background(surface: Rgba8, background_luminance: f32) -> Scrim {
        // Dark surfaces need a *darkening* scrim over bright backgrounds, and a
        // slight lightening wash over very dark ones (so the panel edge reads).
        let (color, opacity) = if background_luminance > 0.35 {
            (Rgba8::BLACK, (0.30 + 0.35 * background_luminance).clamp(0.30, 0.62))
        } else {
            (surface, (0.10 + 0.25 * (0.35 - background_luminance)).clamp(0.10, 0.30))
        };
        Scrim { color, opacity, feather_dp: 24.0 }
    }

    pub fn feather_m(&self) -> f32 {
        dp_to_m(self.feather_dp)
    }

    /// Effective opacity after the SDF falloff at distance `d` metres.
    pub fn opacity_at(&self, d: f32) -> f32 {
        let f = self.feather_m().max(1e-4);
        (self.opacity * (1.0 - (d / f).clamp(0.0, 1.0))).clamp(0.0, 1.0)
    }
}

/// Tonal surface resolution: which M3 role a component uses at a given
/// elevation, plus the hairline outline colour.
#[derive(Clone, Copy, Debug)]
pub struct SurfaceStyle {
    pub fill: Rgba8,
    pub outline: Rgba8,
    pub outline_alpha: f32,
    pub shadow_alpha: f32,
}

impl SurfaceStyle {
    pub fn new(fill: Rgba8, outline: Rgba8, elevation: Elevation) -> Self {
        SurfaceStyle {
            fill,
            outline,
            outline_alpha: elevation.outline_alpha(),
            shadow_alpha: 0.0, // tonal elevation only: no drop shadows
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_scale_is_monotonic_and_matches_m3() {
        let shapes = [
            Shape::None,
            Shape::ExtraSmall,
            Shape::Small,
            Shape::Medium,
            Shape::Large,
            Shape::ExtraLarge,
        ];
        let mut prev = -1.0;
        for s in shapes {
            let r = s.radius_dp();
            assert!(r > prev, "{s:?} radius {r} not above {prev}");
            prev = r;
        }
        assert_eq!(Shape::ExtraSmall.radius_dp(), 4.0);
        assert_eq!(Shape::Small.radius_dp(), 8.0);
        assert_eq!(Shape::Medium.radius_dp(), 12.0);
        assert_eq!(Shape::Large.radius_dp(), 16.0);
        assert_eq!(Shape::ExtraLarge.radius_dp(), 28.0);
        // Pills clamp to the short side.
        let r = Shape::Full.radius_for(0.08, 0.03);
        assert!((r - 0.015).abs() < 1e-6, "pill radius {r}");
    }

    #[test]
    fn sdf_boxes_report_inside_and_outside() {
        // 100×60 box, 12 corner radius.
        assert!(sd_rounded_box(0.0, 0.0, 50.0, 30.0, 12.0) < 0.0);
        assert!(sd_rounded_box(49.0, 0.0, 50.0, 30.0, 12.0) < 0.0);
        assert!(sd_rounded_box(60.0, 0.0, 50.0, 30.0, 12.0) > 0.0);
        assert!(sd_rounded_box(0.0, 40.0, 50.0, 30.0, 12.0) > 0.0);
        // Corner rounding removes the very corner.
        assert!(sd_rounded_box(50.0, 30.0, 50.0, 30.0, 12.0) > 0.0);
        // Distance magnitude is right on the straight edge.
        let d = sd_rounded_box(55.0, 0.0, 50.0, 30.0, 12.0);
        assert!((d - 5.0).abs() < 1e-4, "distance {d}");
        assert!(point_in_rounded_box((10.0, 10.0), (50.0, 30.0), 12.0));
        assert!(!point_in_rounded_box((90.0, 10.0), (50.0, 30.0), 12.0));
    }

    #[test]
    fn sdf_coverage_is_a_smooth_step() {
        assert_eq!(sdf_coverage(-2.0, 1.0), 1.0);
        assert_eq!(sdf_coverage(2.0, 1.0), 0.0);
        let mid = sdf_coverage(0.0, 1.0);
        assert!((mid - 0.5).abs() < 1e-6);
        // Monotone across the edge.
        let mut prev = 1.0;
        for i in -10..=10 {
            let c = sdf_coverage(i as f32 * 0.2, 1.0);
            assert!(c <= prev + 1e-6);
            prev = c;
        }
    }

    #[test]
    fn ring_and_arc_hit_the_right_places() {
        // Ring of radius 50, thickness 4: the band's mid-line is 2 units
        // inside the shape, its outer edge is 0, the centre is far away.
        let mid = sd_ring(50.0, 0.0, 50.0, 4.0);
        assert!((mid + 2.0).abs() < 1e-4, "band midline {mid}");
        let edge = sd_ring(52.0, 0.0, 50.0, 4.0);
        assert!(edge.abs() < 1e-4, "band edge {edge}");
        assert!(sd_ring(0.0, 0.0, 50.0, 4.0) > 40.0);
        // A quarter arc from 0 to π/2 (y-up): inside the sweep at 45°.
        let r = 40.0;
        let a = core::f32::consts::FRAC_PI_4;
        let on_arc = sd_arc(a.cos() * r, a.sin() * r, r, 0.0, core::f32::consts::FRAC_PI_2, 6.0);
        assert!(on_arc <= 0.0 && on_arc > -4.0, "on arc should be inside the stroke: {on_arc}");
        // Opposite side is far away.
        let off = sd_arc(-r, 0.0, r, 0.0, core::f32::consts::FRAC_PI_2, 6.0);
        assert!(off > 10.0, "off arc {off}");
    }

    #[test]
    fn type_scale_orders_correctly() {
        let roles = [
            TypeRole::DisplayLarge,
            TypeRole::DisplayMedium,
            TypeRole::DisplaySmall,
            TypeRole::HeadlineLarge,
            TypeRole::HeadlineMedium,
            TypeRole::HeadlineSmall,
            TypeRole::TitleLarge,
            TypeRole::TitleMedium,
            TypeRole::TitleSmall,
            TypeRole::BodyLarge,
            TypeRole::BodyMedium,
            TypeRole::BodySmall,
            TypeRole::LabelLarge,
            TypeRole::LabelMedium,
            TypeRole::LabelSmall,
        ];
        // Within each hierarchical group the scale descends; across groups the
        // M3 ladder also never inverts (display ≥ headline ≥ title ≥ body ≥ label).
        let groups: [&[TypeRole]; 5] = [
            &[TypeRole::DisplayLarge, TypeRole::DisplayMedium, TypeRole::DisplaySmall],
            &[TypeRole::HeadlineLarge, TypeRole::HeadlineMedium, TypeRole::HeadlineSmall],
            &[TypeRole::TitleLarge, TypeRole::TitleMedium, TypeRole::TitleSmall],
            &[TypeRole::BodyLarge, TypeRole::BodyMedium, TypeRole::BodySmall],
            &[TypeRole::LabelLarge, TypeRole::LabelMedium, TypeRole::LabelSmall],
        ];
        for g in groups {
            let mut prev = f32::MAX;
            for &r in g {
                let s = type_style(r);
                assert!(s.size_dp < prev, "{r:?} not descending within its group");
                assert!(s.line_height_dp >= s.size_dp, "{r:?} line height too tight");
                assert!(s.size_m() > 0.0 && s.stroke_m() > 0.0);
                prev = s.size_dp;
            }
        }
        // Groups themselves are ordered by their largest role (M3 baseline:
        // display 57/45/36 > headline 32/28/24 > title 22/16/14, with body and
        // label sizes below the display group).
        assert!(type_style(TypeRole::DisplayLarge).size_dp > type_style(TypeRole::HeadlineLarge).size_dp);
        assert!(type_style(TypeRole::HeadlineLarge).size_dp > type_style(TypeRole::TitleLarge).size_dp);
        assert!(type_style(TypeRole::TitleLarge).size_dp > type_style(TypeRole::LabelLarge).size_dp);
        for r in roles {
            let s = type_style(r);
            assert!(s.size_dp >= 11.0, "{r:?} too small to read at 1 m");
        }
        // Telemetry-tuned roles use tabular figures.
        assert!(type_style(TypeRole::LabelMedium).tabular());
        assert!(!type_style(TypeRole::DisplayLarge).tabular());
    }

    #[test]
    fn state_layer_opacities_match_m3() {
        assert_eq!(InteractionState::Enabled.layer_opacity(), 0.0);
        assert_eq!(InteractionState::Hovered.layer_opacity(), 0.08);
        assert_eq!(InteractionState::Focused.layer_opacity(), 0.10);
        assert_eq!(InteractionState::Pressed.layer_opacity(), 0.10);
        assert_eq!(InteractionState::Dragged.layer_opacity(), 0.16);
        assert_eq!(InteractionState::Disabled.content_opacity(), 0.38);
        assert!(!InteractionState::Enabled.is_active());
        assert!(InteractionState::Dragged.is_active());
    }

    #[test]
    fn elevation_offsets_and_outlines_are_ordered() {
        let levels = [
            Elevation::Level0,
            Elevation::Level1,
            Elevation::Level2,
            Elevation::Level3,
            Elevation::Level4,
            Elevation::Level5,
        ];
        let mut z = -1.0;
        let mut a = 1.0;
        for l in levels {
            assert!(l.z_offset_m() > z);
            assert!(l.outline_alpha() < a);
            z = l.z_offset_m();
            a = l.outline_alpha();
        }
        assert_eq!(Elevation::Level0.z_offset_m(), 0.0);
    }

    #[test]
    fn springs_converge_and_respect_their_character() {
        // Standard: no overshoot.
        let mut s = Spring::new(0.0);
        let spec = SpringSpec::standard();
        assert!(spec.damping_ratio() >= 1.0);
        let mut max_v: f32 = 0.0;
        for _ in 0..240 {
            let v = s.step(spec, 1.0, 1.0 / 120.0);
            max_v = max_v.max(v);
        }
        assert!(s.settled(1.0, 0.01), "standard spring did not settle: {:?}", s);
        assert!(max_v <= 1.02, "standard spring overshot to {max_v}");

        // Expressive: overshoots by design.
        let mut e = Spring::new(0.0);
        let es = SpringSpec::expressive();
        assert!(es.is_underdamped());
        let mut peak: f32 = 0.0;
        for _ in 0..240 {
            peak = peak.max(e.step(es, 1.0, 1.0 / 120.0));
        }
        assert!(peak > 1.02, "expressive spring should overshoot, peak {peak}");
        assert!(e.settled(1.0, 0.02), "expressive spring did not settle: {:?}", e);
    }

    #[test]
    fn springs_are_stable_at_large_dt() {
        for spec in [SpringSpec::expressive(), SpringSpec::standard(), SpringSpec::snappy()] {
            let mut s = Spring::new(0.0);
            for _ in 0..20 {
                let v = s.step(spec, 1.0, 0.25); // 4 fps, worst case
                assert!(v.is_finite() && v < 4.0, "unstable at large dt: {v}");
            }
            assert!(s.settled(1.0, 0.05), "did not settle: {:?}", s);
        }
        // NaN safety.
        let mut s = Spring::new(0.0);
        s.velocity = f32::NAN;
        let v = s.step(SpringSpec::standard(), 1.0, 0.016);
        assert!(v.is_finite());
    }

    #[test]
    fn duration_helper_is_sane() {
        for spec in [SpringSpec::expressive(), SpringSpec::standard(), SpringSpec::gentle()] {
            let d = duration_ms(spec);
            assert!(d > 80.0 && d < 1500.0, "duration {d}");
        }
    }

    #[test]
    fn hit_volumes_expand_painted_shapes() {
        let (w, h) = HitVolume::COMFORTABLE.expand(0.05, 0.02);
        assert!(w > 0.05 && h > 0.02);
        assert!(HitVolume::LARGE.padding_m() > HitVolume::COMFORTABLE.padding_m());
        assert!(HitVolume::LARGE.depth_m() > 0.0);
    }

    #[test]
    fn scrim_adapts_to_bright_and_dark_backgrounds() {
        let surface = Rgba8::rgb(30, 30, 34);
        let bright = Scrim::for_background(surface, 0.85);
        let dark = Scrim::for_background(surface, 0.02);
        assert!(bright.opacity > dark.opacity);
        assert_eq!(bright.color, Rgba8::BLACK);
        // Feather falls off monotonically.
        let mut prev = bright.opacity;
        for i in 1..=10 {
            let v = bright.opacity_at(i as f32 * 0.002);
            assert!(v <= prev + 1e-6);
            prev = v;
        }
        assert_eq!(bright.opacity_at(10.0), 0.0);
    }

    #[test]
    fn metrics_convert_to_world_metres() {
        assert!((dp_to_m(1000.0) - 1.2).abs() < 1e-5);
        assert!((m_to_dp(dp_to_m(250.0)) - 250.0).abs() < 1e-3);
        let (w, h) = Metrics::panel_default_size_m();
        assert!(w > 0.3 && w < 0.6, "panel width {w}");
        assert!(h > 0.2 && h < 0.5, "panel height {h}");
        assert!(Metrics::pill_height_m() > 0.04);
    }

    #[test]
    fn surfaces_use_tonal_elevation_without_drop_shadows() {
        let fill = Rgba8::rgb(40, 40, 44);
        let outline = Rgba8::rgb(90, 90, 96);
        for level in [
            Elevation::Level0,
            Elevation::Level1,
            Elevation::Level2,
            Elevation::Level3,
            Elevation::Level4,
            Elevation::Level5,
        ] {
            let s = SurfaceStyle::new(fill, outline, level);
            assert_eq!(s.shadow_alpha, 0.0, "no blurred drop shadows allowed");
            assert!(s.outline_alpha > 0.2, "hairline outline must stay visible");
        }
    }
}
