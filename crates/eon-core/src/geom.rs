//! Typed coordinate spaces and the single invertible transform chain used by the
//! Eon OS Spatial Shell.
//!
//! ```text
//!  ┌────────────┐  camera_px_to_normalized   ┌──────────────────┐
//!  │ CameraPx   │ ─────────────────────────► │ NormalizedFrame  │
//!  └────────────┘   (scale + mirror_x)       └──────────────────┘
//!                                                   │        ▲
//!                     normalized_to_display_ndc    │        │  camera_ray_to_normalized
//!                                                   ▼        │
//!  ┌────────────┐                            ┌──────────────┐ │
//!  │ PanelLocal │ ◄───────────────────────── │  DisplayNdc  │ │
//!  └────────────┘   panel.world_to_panel      └──────────────┘ │
//!        ▲                                          │          │
//!        │                                          │ ndc_to_ray
//!        │            ┌────────────────┐            ▼          │
//!        └────────────┤  WorldSpace    │◄────────────┘          │
//!                     └────────────────┘◄──────────────────────┘
//! ```
//!
//! Every space is a distinct Rust type, so swapping two spaces is a *compile*
//! error rather than a runtime bug. Every transform is an affine map with an
//! exact inverse (verified by `det != 0`), which is what lets the same
//! `mirror_x: bool` propagate identically through video compositing, landmark
//! coordinates, raycasting and debug overlays.
//!
//! Convention summary (single source of truth, do not re-derive elsewhere):
//!
//! * [`CameraPx`] — native sensor pixel grid. Origin top-left, `+y` down,
//!   *never* mirrored. This is what the capture backend hands us.
//! * [`NormalizedFrame`] — `[0,1]²`, origin top-left, `+y` down, mirroring
//!   already applied. All CV / landmark maths happens here.
//! * [`DisplayNdc`] — WebGPU NDC: `x ∈ [-1,1]` right, `y ∈ [-1,1]` **up**,
//!   with the passthrough letterboxed (never stretched) inside it.
//! * [`WorldSpace`] — metres, right-handed, camera at the origin looking down
//!   `-z`, `+y` up. Panels live here.
//! * [`PanelLocal`] — metres, panel-centred, `+x` right, `+y` up, `z = 0` on
//!   the panel surface, `+z` towards the viewer.

use core::marker::PhantomData;
use std::ops::{Add, Mul, Neg, Sub};

// ---------------------------------------------------------------------------
// Spaces
// ---------------------------------------------------------------------------

/// Marker: native camera pixel grid (top-left origin, `+y` down, unmirrored).
#[derive(Clone, Copy, Debug)]
pub enum CameraPx {}

/// Marker: normalised frame `[0,1]²` (top-left origin, `+y` down, mirrored per policy).
#[derive(Clone, Copy, Debug)]
pub enum NormalizedFrame {}

/// Marker: WebGPU normalised device coordinates (`+y` up).
#[derive(Clone, Copy, Debug)]
pub enum DisplayNdc {}

/// Marker: world space in metres (camera at origin looking down `-z`).
#[derive(Clone, Copy, Debug)]
pub enum WorldSpace {}

/// Marker: panel-local space in metres (panel-centred, `+y` up).
#[derive(Clone, Copy, Debug)]
pub enum PanelLocal {}

/// A type that names a coordinate space.
pub trait Space: 'static {
    const NAME: &'static str;
}

impl Space for CameraPx {
    const NAME: &'static str = "CameraPx";
}
impl Space for NormalizedFrame {
    const NAME: &'static str = "NormalizedFrame";
}
impl Space for DisplayNdc {
    const NAME: &'static str = "DisplayNdc";
}
impl Space for WorldSpace {
    const NAME: &'static str = "WorldSpace";
}
impl Space for PanelLocal {
    const NAME: &'static str = "PanelLocal";
}

// ---------------------------------------------------------------------------
// Small vector types
// ---------------------------------------------------------------------------

/// Untyped 2D float vector, only used inside typed wrappers.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub const ZERO: Vec2 = Vec2 { x: 0.0, y: 0.0 };

    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Vec2 { x, y }
    }
    #[inline]
    pub const fn splat(v: f32) -> Self {
        Vec2 { x: v, y: v }
    }
    #[inline]
    pub fn dot(self, o: Vec2) -> f32 {
        self.x * o.x + self.y * o.y
    }
    #[inline]
    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }
    #[inline]
    pub fn length_sq(self) -> f32 {
        self.dot(self)
    }
    #[inline]
    pub fn distance(self, o: Vec2) -> f32 {
        (self - o).length()
    }
    #[inline]
    pub fn normalized(self) -> Vec2 {
        let l = self.length();
        if l > 1e-8 {
            self * (1.0 / l)
        } else {
            Vec2::ZERO
        }
    }
    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }
    #[inline]
    pub fn lerp(self, o: Vec2, t: f32) -> Vec2 {
        self + (o - self) * t
    }
    /// Rotate 90° counter-clockwise in a `+y`-up frame.
    #[inline]
    pub fn perp(self) -> Vec2 {
        Vec2::new(-self.y, self.x)
    }
}

impl Add for Vec2 {
    type Output = Vec2;
    #[inline]
    fn add(self, o: Vec2) -> Vec2 {
        Vec2::new(self.x + o.x, self.y + o.y)
    }
}
impl Sub for Vec2 {
    type Output = Vec2;
    #[inline]
    fn sub(self, o: Vec2) -> Vec2 {
        Vec2::new(self.x - o.x, self.y - o.y)
    }
}
impl Mul<f32> for Vec2 {
    type Output = Vec2;
    #[inline]
    fn mul(self, s: f32) -> Vec2 {
        Vec2::new(self.x * s, self.y * s)
    }
}
impl Mul<Vec2> for f32 {
    type Output = Vec2;
    #[inline]
    fn mul(self, v: Vec2) -> Vec2 {
        v * self
    }
}
impl Neg for Vec2 {
    type Output = Vec2;
    #[inline]
    fn neg(self) -> Vec2 {
        Vec2::new(-self.x, -self.y)
    }
}

/// 3D float vector (used inside [`Point3`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Vec3 = Vec3 { x: 0.0, y: 0.0, z: 0.0 };
    pub const X: Vec3 = Vec3 { x: 1.0, y: 0.0, z: 0.0 };
    pub const Y: Vec3 = Vec3 { x: 0.0, y: 1.0, z: 0.0 };
    pub const Z: Vec3 = Vec3 { x: 0.0, y: 0.0, z: 1.0 };

    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Vec3 { x, y, z }
    }
    #[inline]
    pub const fn splat(v: f32) -> Self {
        Vec3 { x: v, y: v, z: v }
    }
    #[inline]
    pub fn dot(self, o: Vec3) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }
    #[inline]
    pub fn cross(self, o: Vec3) -> Vec3 {
        Vec3::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    #[inline]
    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }
    #[inline]
    pub fn distance(self, o: Vec3) -> f32 {
        (self - o).length()
    }
    #[inline]
    pub fn normalized(self) -> Vec3 {
        let l = self.length();
        if l > 1e-8 {
            self * (1.0 / l)
        } else {
            Vec3::ZERO
        }
    }
    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }
    #[inline]
    pub fn lerp(self, o: Vec3, t: f32) -> Vec3 {
        self + (o - self) * t
    }
    #[inline]
    pub fn xy(self) -> Vec2 {
        Vec2::new(self.x, self.y)
    }
}

impl Add for Vec3 {
    type Output = Vec3;
    #[inline]
    fn add(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}
impl Sub for Vec3 {
    type Output = Vec3;
    #[inline]
    fn sub(self, o: Vec3) -> Vec3 {
        Vec3::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}
impl Mul<f32> for Vec3 {
    type Output = Vec3;
    #[inline]
    fn mul(self, s: f32) -> Vec3 {
        Vec3::new(self.x * s, self.y * s, self.z * s)
    }
}
impl Neg for Vec3 {
    type Output = Vec3;
    #[inline]
    fn neg(self) -> Vec3 {
        Vec3::new(-self.x, -self.y, -self.z)
    }
}

// ---------------------------------------------------------------------------
// Typed points
// ---------------------------------------------------------------------------

/// A 2D point that is statically tagged with the [`Space`] it lives in.
#[repr(transparent)]
pub struct Point<S: Space> {
    pub v: Vec2,
    _s: PhantomData<fn() -> S>,
}

impl<S: Space> Point<S> {
    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Point { v: Vec2::new(x, y), _s: PhantomData }
    }
    #[inline]
    pub const fn from_vec(v: Vec2) -> Self {
        Point { v, _s: PhantomData }
    }
    #[inline]
    pub fn to_vec(self) -> Vec2 {
        self.v
    }
    #[inline]
    pub fn x(self) -> f32 {
        self.v.x
    }
    #[inline]
    pub fn y(self) -> f32 {
        self.v.y
    }
    #[inline]
    pub fn is_finite(self) -> bool {
        self.v.is_finite()
    }
    #[inline]
    pub fn distance(self, o: Self) -> f32 {
        self.v.distance(o.v)
    }
    #[inline]
    pub fn lerp(self, o: Self, t: f32) -> Self {
        Point::from_vec(self.v.lerp(o.v, t))
    }
    #[inline]
    pub fn map(self, f: impl Fn(Vec2) -> Vec2) -> Self {
        Point::from_vec(f(self.v))
    }
}

impl<S: Space> Clone for Point<S> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}
impl<S: Space> Copy for Point<S> {}
impl<S: Space> core::fmt::Debug for Point<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}({:.5}, {:.5})", S::NAME, self.v.x, self.v.y)
    }
}
impl<S: Space> PartialEq for Point<S> {
    fn eq(&self, o: &Self) -> bool {
        self.v == o.v
    }
}
impl<S: Space> Default for Point<S> {
    fn default() -> Self {
        Point::new(0.0, 0.0)
    }
}

/// A 3D point tagged with the [`Space`] it lives in.
#[repr(transparent)]
pub struct Point3<S: Space> {
    pub v: Vec3,
    _s: PhantomData<fn() -> S>,
}

impl<S: Space> Point3<S> {
    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Point3 { v: Vec3::new(x, y, z), _s: PhantomData }
    }
    #[inline]
    pub const fn from_vec(v: Vec3) -> Self {
        Point3 { v, _s: PhantomData }
    }
    #[inline]
    pub fn to_vec(self) -> Vec3 {
        self.v
    }
    #[inline]
    pub fn is_finite(self) -> bool {
        self.v.is_finite()
    }
    #[inline]
    pub fn xy(self) -> Point<S> {
        Point::from_vec(self.v.xy())
    }
    #[inline]
    pub fn distance(self, o: Self) -> f32 {
        self.v.distance(o.v)
    }
    #[inline]
    pub fn lerp(self, o: Self, t: f32) -> Self {
        Point3::from_vec(self.v.lerp(o.v, t))
    }
}

impl<S: Space> Clone for Point3<S> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}
impl<S: Space> Copy for Point3<S> {}
impl<S: Space> core::fmt::Debug for Point3<S> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}({:.4}, {:.4}, {:.4})", S::NAME, self.v.x, self.v.y, self.v.z)
    }
}
impl<S: Space> PartialEq for Point3<S> {
    fn eq(&self, o: &Self) -> bool {
        self.v == o.v
    }
}
impl<S: Space> Default for Point3<S> {
    fn default() -> Self {
        Point3::new(0.0, 0.0, 0.0)
    }
}

// ---------------------------------------------------------------------------
// Affine maps
// ---------------------------------------------------------------------------

/// 2D affine map stored row-major as `[a, b, c, d, tx, ty]`:
/// `x' = a·x + c·y + tx`, `y' = b·x + d·y + ty`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine2 {
    pub a: f32,
    pub b: f32,
    pub c: f32,
    pub d: f32,
    pub tx: f32,
    pub ty: f32,
}

impl Affine2 {
    pub const IDENTITY: Affine2 =
        Affine2 { a: 1.0, b: 0.0, c: 0.0, d: 1.0, tx: 0.0, ty: 0.0 };

    #[inline]
    pub const fn scale_translate(sx: f32, sy: f32, tx: f32, ty: f32) -> Self {
        Affine2 { a: sx, b: 0.0, c: 0.0, d: sy, tx, ty }
    }

    #[inline]
    pub fn determinant(&self) -> f32 {
        self.a * self.d - self.b * self.c
    }

    /// True when the map flips handedness (an odd number of mirrors).
    #[inline]
    pub fn flips_handedness(&self) -> bool {
        self.determinant() < 0.0
    }

    #[inline]
    pub fn apply(&self, p: Vec2) -> Vec2 {
        Vec2::new(
            self.a * p.x + self.c * p.y + self.tx,
            self.b * p.x + self.d * p.y + self.ty,
        )
    }

    /// `self` applied *first*, then `outer`.
    #[inline]
    pub fn then(&self, outer: &Affine2) -> Affine2 {
        // outer ∘ self
        Affine2 {
            a: outer.a * self.a + outer.c * self.b,
            b: outer.b * self.a + outer.d * self.b,
            c: outer.a * self.c + outer.c * self.d,
            d: outer.b * self.c + outer.d * self.d,
            tx: outer.a * self.tx + outer.c * self.ty + outer.tx,
            ty: outer.b * self.tx + outer.d * self.ty + outer.ty,
        }
    }

    /// Exact inverse, `None` when the map is singular (collapsed axis).
    pub fn inverse(&self) -> Option<Affine2> {
        let det = self.determinant();
        if !det.is_finite() || det.abs() < 1e-12 {
            return None;
        }
        let inv = 1.0 / det;
        let a = self.d * inv;
        let b = -self.b * inv;
        let c = -self.c * inv;
        let d = self.a * inv;
        Some(Affine2 {
            a,
            b,
            c,
            d,
            tx: -(a * self.tx + c * self.ty),
            ty: -(b * self.tx + d * self.ty),
        })
    }
}

/// A statically-typed transform from space `A` to space `B`.
///
/// `Transform<A, B>` cannot be applied to a `Point<A>` if `A` is not the source
/// space, and its [`Transform::inverse`] returns `Transform<B, A>` — the chain
/// stays invertible and directionally correct by construction.
#[derive(Clone, Copy, Debug)]
pub struct Transform<A: Space, B: Space> {
    aff: Affine2,
    /// Exact horizontal-mirror parity of this leg. Tracked explicitly (and
    /// XOR-composed) so parity stays correct even though the NDC `y` flip also
    /// makes the determinant negative.
    mirror_x: bool,
    _p: PhantomData<fn(A) -> B>,
}

impl<A: Space, B: Space> Transform<A, B> {
    #[inline]
    pub const fn from_affine(aff: Affine2) -> Self {
        Transform { aff, mirror_x: false, _p: PhantomData }
    }

    /// Tag this leg as containing a horizontal mirror.
    #[inline]
    pub const fn with_mirror(mut self, mirror_x: bool) -> Self {
        self.mirror_x = mirror_x;
        self
    }

    /// `true` when this leg mirrors `x` (odd number of horizontal flips).
    #[inline]
    pub fn mirrors_x(&self) -> bool {
        self.mirror_x
    }

    #[inline]
    pub fn affine(&self) -> Affine2 {
        self.aff
    }

    #[inline]
    pub fn apply(&self, p: Point<A>) -> Point<B> {
        Point::from_vec(self.aff.apply(p.v))
    }

    #[inline]
    pub fn apply_vec(&self, v: Vec2) -> Vec2 {
        self.aff.apply(v)
    }

    /// `det != 0` — this is the runtime invariant the diagnostics layer polls.
    #[inline]
    pub fn is_invertible(&self) -> bool {
        let d = self.aff.determinant();
        d.is_finite() && d.abs() > 1e-12
    }

    #[inline]
    pub fn determinant(&self) -> f32 {
        self.aff.determinant()
    }

    /// Mirror parity of this leg (true when it flips horizontal handedness).
    #[inline]
    pub fn flips_handedness(&self) -> bool {
        self.aff.flips_handedness()
    }

    #[inline]
    pub fn inverse(&self) -> Option<Transform<B, A>> {
        self.aff
            .inverse()
            .map(|aff| Transform::from_affine(aff).with_mirror(self.mirror_x))
    }

    /// `self` first, then `next`: yields a transform `A -> C`.
    #[inline]
    pub fn then<C: Space>(&self, next: &Transform<B, C>) -> Transform<A, C> {
        Transform::from_affine(self.aff.then(&next.aff))
            .with_mirror(self.mirror_x ^ next.mirror_x)
    }
}

impl<A: Space> Transform<A, A> {
    pub const IDENTITY: Transform<A, A> =
        Transform { aff: Affine2::IDENTITY, mirror_x: false, _p: PhantomData };
}

// ---------------------------------------------------------------------------
// Rays & the virtual camera
// ---------------------------------------------------------------------------

/// A world-space ray. `dir` is always unit length.
#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub origin: Point3<WorldSpace>,
    pub dir: Vec3,
}

impl Ray {
    #[inline]
    pub fn new(origin: Point3<WorldSpace>, dir: Vec3) -> Self {
        Ray { origin, dir: dir.normalized() }
    }

    /// Point at parametric distance `t` (metres, since `dir` is unit length).
    #[inline]
    pub fn at(&self, t: f32) -> Point3<WorldSpace> {
        Point3::from_vec(self.origin.v + self.dir * t)
    }
}

/// Rectangular geometry of the passthrough video inside a render target,
/// expressed as an affine map on `DisplayNdc`. Never stretches: the shorter
/// axis is letterboxed/pillarboxed ("contain" fit).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassthroughLayout {
    /// Multiplier applied to NDC `(x, y)`.
    pub scale: Vec2,
    /// NDC offset applied after scaling.
    pub offset: Vec2,
}

impl PassthroughLayout {
    /// Fit a `frame_w × frame_h` source into a `target_w × target_h` target
    /// without changing the source aspect ratio.
    pub fn contain(frame_w: u32, frame_h: u32, target_w: u32, target_h: u32) -> Self {
        if frame_w == 0 || frame_h == 0 || target_w == 0 || target_h == 0 {
            return PassthroughLayout { scale: Vec2::new(1.0, 1.0), offset: Vec2::ZERO };
        }
        let src = frame_w as f32 / frame_h as f32;
        let dst = target_w as f32 / target_h as f32;
        if src >= dst {
            // Source is wider: fit width, letterbox top/bottom.
            let s = dst / src;
            PassthroughLayout { scale: Vec2::new(1.0, s), offset: Vec2::ZERO }
        } else {
            // Source is taller: fit height, pillarbox left/right.
            let s = src / dst;
            PassthroughLayout { scale: Vec2::new(s, 1.0), offset: Vec2::ZERO }
        }
    }

    /// NDC → passthrough-UV (`[0,1]²`, `+y` down) used by the composite shader.
    #[inline]
    pub fn ndc_to_uv(&self, ndc: Vec2) -> Vec2 {
        let s = Vec2::new(ndc.x / self.scale.x.max(1e-6), ndc.y / self.scale.y.max(1e-6));
        Vec2::new(s.x * 0.5 + 0.5, 0.5 - s.y * 0.5)
    }

    /// `true` when `uv` (in `[0,1]²`, `+y` down) lands inside the video rect.
    #[inline]
    pub fn uv_in_bounds(&self, uv: Vec2) -> bool {
        (0.0..=1.0).contains(&uv.x) && (0.0..=1.0).contains(&uv.y)
    }
}

/// Mirroring policy. Mirroring is *never* implicit: the default is
/// [`MirrorPolicy::Off`], and the app has to opt in explicitly (front-facing
/// selfie view) or out (rear/external camera).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MirrorPolicy {
    /// Physically faithful passthrough (rear/external camera).
    #[default]
    Off,
    /// Selfie-style mirror; the shell warns that the view is synthesised.
    On,
}

impl MirrorPolicy {
    #[inline]
    pub fn factor(self) -> f32 {
        match self {
            MirrorPolicy::Off => 1.0,
            MirrorPolicy::On => -1.0,
        }
    }
    #[inline]
    pub fn is_mirroring(self) -> bool {
        matches!(self, MirrorPolicy::On)
    }
    #[inline]
    pub fn toggled(self) -> Self {
        match self {
            MirrorPolicy::Off => MirrorPolicy::On,
            MirrorPolicy::On => MirrorPolicy::Off,
        }
    }
}

/// Which physical camera the capture backend is bound to. Front-facing cameras
/// are *candidates* for explicit mirroring; rear/external ones must stay
/// physically faithful.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Facing {
    Front,
    Rear,
    External,
    Unknown,
}

impl Facing {
    /// Mirrored *only* when the user explicitly asks for a selfie view.
    #[inline]
    pub fn default_mirror(self, user_wants_selfie: bool) -> MirrorPolicy {
        match (self, user_wants_selfie) {
            (Facing::Front, true) => MirrorPolicy::On,
            _ => MirrorPolicy::Off,
        }
    }
}

/// The physical camera model. Owns the authoritative `mirror_x` flag; the
/// renderer, tracker and diagnostics all read this one value.
#[derive(Clone, Copy, Debug)]
pub struct CameraModel {
    pub width: u32,
    pub height: u32,
    pub mirror_x: bool,
    /// Vertical field of view in degrees. The renderer's virtual camera uses the
    /// *same* number, which is what keeps hand motion 1:1 with the cursor.
    pub fov_y_deg: f32,
}

impl CameraModel {
    pub const DEFAULT_FOV_Y: f32 = 55.0;

    pub fn new(width: u32, height: u32, policy: MirrorPolicy) -> Self {
        CameraModel {
            width: width.max(1),
            height: height.max(1),
            mirror_x: policy.is_mirroring(),
            fov_y_deg: Self::DEFAULT_FOV_Y,
        }
    }

    pub fn with_fov(mut self, deg: f32) -> Self {
        self.fov_y_deg = deg.clamp(20.0, 140.0);
        self
    }

    pub fn with_mirror(mut self, policy: MirrorPolicy) -> Self {
        self.mirror_x = policy.is_mirroring();
        self
    }

    #[inline]
    pub fn policy(&self) -> MirrorPolicy {
        if self.mirror_x {
            MirrorPolicy::On
        } else {
            MirrorPolicy::Off
        }
    }

    #[inline]
    pub fn aspect(&self) -> f32 {
        self.width as f32 / self.height.max(1) as f32
    }

    #[inline]
    pub fn tan_half_fov_y(&self) -> f32 {
        (self.fov_y_deg.to_radians() * 0.5).tan()
    }

    /// `CameraPx -> NormalizedFrame`: scale by `1/w, 1/h` and mirror on `x`
    /// when the policy says so (`x' = 1 - x/w`).
    pub fn camera_px_to_normalized(&self) -> Transform<CameraPx, NormalizedFrame> {
        let sx = (if self.mirror_x { -1.0 } else { 1.0 }) / self.width as f32;
        let tx = if self.mirror_x { 1.0 } else { 0.0 };
        Transform::from_affine(Affine2::scale_translate(sx, 1.0 / self.height as f32, tx, 0.0))
            .with_mirror(self.mirror_x)
    }

    /// `NormalizedFrame -> CameraPx` — the exact inverse of the above.
    pub fn normalized_to_camera_px(&self) -> Transform<NormalizedFrame, CameraPx> {
        self.camera_px_to_normalized()
            .inverse()
            .expect("camera normalisation is always invertible (w,h > 0)")
    }

    /// `NormalizedFrame -> DisplayNdc` *for the video quad itself*: no aspect
    /// correction is applied here, the [`PassthroughLayout`] supplies that.
    pub fn normalized_to_ndc_unit(&self) -> Transform<NormalizedFrame, DisplayNdc> {
        // u ∈ [0,1] → x ∈ [-1,1]; v ∈ [0,1] (down) → y ∈ [1,-1] (up)
        Transform::from_affine(Affine2::scale_translate(2.0, -2.0, -1.0, 1.0))
    }

    /// Inverse of [`Self::normalized_to_ndc_unit`].
    pub fn ndc_unit_to_normalized(&self) -> Transform<DisplayNdc, NormalizedFrame> {
        self.normalized_to_ndc_unit()
            .inverse()
            .expect("unit NDC mapping is invertible")
    }

    /// Direction of the world-space ray through a normalised frame point.
    ///
    /// The same `fov_y` and aspect are used by the gesture raycast and by the
    /// renderer's projection matrix, so a hand at `(u, v)` and the rendered
    /// cursor at `(u, v)` are the *same* world direction — no FOV mismatch.
    pub fn normalized_to_ray(&self, p: Point<NormalizedFrame>) -> Ray {
        let nx = p.x() * 2.0 - 1.0;
        let ny = 1.0 - p.y() * 2.0;
        let ty = self.tan_half_fov_y();
        let tx = ty * self.aspect();
        Ray::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(nx * tx, ny * ty, -1.0))
    }

    /// Inverse ray-op: where a world direction lands in the normalised frame.
    /// Returns `None` for rays that point behind the camera.
    pub fn ray_to_normalized(&self, dir: Vec3) -> Option<Point<NormalizedFrame>> {
        if !dir.is_finite() || dir.z >= -1e-6 {
            return None;
        }
        let ty = self.tan_half_fov_y();
        let tx = ty * self.aspect();
        let x = (dir.x / -dir.z) / tx;
        let y = (dir.y / -dir.z) / ty;
        Some(Point::new(x * 0.5 + 0.5, 0.5 - y * 0.5))
    }

    /// Convenience: ray through a raw camera pixel (mirror policy applied).
    pub fn camera_px_to_ray(&self, p: Point<CameraPx>) -> Ray {
        self.normalized_to_ray(self.camera_px_to_normalized().apply(p))
    }

    /// The full, single chain used everywhere:
    /// `CameraPx -> NormalizedFrame -> DisplayNdc (unit)`.
    pub fn camera_px_to_ndc_unit(&self) -> Transform<CameraPx, DisplayNdc> {
        self.camera_px_to_normalized().then(&self.normalized_to_ndc_unit())
    }
}

// ---------------------------------------------------------------------------
// Panel space
// ---------------------------------------------------------------------------

/// A floating panel's placement in world space and its mapping to panel-local
/// space. Panels face the viewer along `+z` (towards the camera) when
/// `yaw = pitch = 0`.
#[derive(Clone, Copy, Debug)]
pub struct PanelTransform {
    pub center: Point3<WorldSpace>,
    pub yaw_rad: f32,
    pub pitch_rad: f32,
    pub width_m: f32,
    pub height_m: f32,
}

impl PanelTransform {
    pub fn new(center_m: Vec3, width_m: f32, height_m: f32) -> Self {
        PanelTransform {
            center: Point3::from_vec(center_m),
            yaw_rad: 0.0,
            pitch_rad: 0.0,
            width_m: width_m.max(0.01),
            height_m: height_m.max(0.01),
        }
    }

    pub fn with_rotation(mut self, yaw_rad: f32, pitch_rad: f32) -> Self {
        self.yaw_rad = yaw_rad;
        self.pitch_rad = pitch_rad;
        self
    }

    /// Orthonormal panel basis: `(right, up, normal)` with `normal` pointing
    /// towards the viewer.
    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let (sy, cy) = (self.yaw_rad.sin(), self.yaw_rad.cos());
        let (sp, cp) = (self.pitch_rad.sin(), self.pitch_rad.cos());
        // Yaw about +y then pitch about the resulting right axis.
        let right = Vec3::new(cy, 0.0, -sy);
        let up0 = Vec3::new(0.0, 1.0, 0.0);
        let fwd0 = Vec3::new(sy, 0.0, cy);
        let up = up0 * cp + fwd0 * sp;
        let normal = right.cross(up).normalized();
        (right, up, normal)
    }

    /// `WorldSpace -> PanelLocal`, as an affine map on the panel plane.
    /// Returns `None` for degenerate panels.
    pub fn world_to_panel_affine(&self) -> Option<Affine2> {
        let (right, up, _) = self.basis();
        // local = ((w - c)·right, (w - c)·up)
        let sx = right.x;
        let sy = up.x;
        let c0 = right.dot(self.center.v);
        let c1 = up.dot(self.center.v);
        let aff = Affine2 {
            a: sx,
            b: right.y,
            c: sy,
            d: up.y,
            tx: -c0,
            ty: -c1,
        };
        // Only valid for planes facing the camera; guard against grazing angles.
        if aff.determinant().abs() < 1e-6 {
            None
        } else {
            Some(aff)
        }
    }

    /// Project a world point onto the panel plane and express it locally.
    pub fn world_to_panel(&self, p: Point3<WorldSpace>) -> Option<Point<PanelLocal>> {
        let (right, up, normal) = self.basis();
        let rel = p.v - self.center.v;
        let planar = rel - normal * rel.dot(normal);
        let x = planar.dot(right);
        let y = planar.dot(up);
        if !x.is_finite() || !y.is_finite() {
            return None;
        }
        Some(Point::new(x, y))
    }

    /// `PanelLocal -> WorldSpace` (z on the panel surface).
    pub fn panel_to_world(&self, p: Point<PanelLocal>) -> Point3<WorldSpace> {
        let (right, up, _) = self.basis();
        Point3::from_vec(self.center.v + right * p.x() + up * p.y())
    }

    #[inline]
    pub fn half_extents(&self) -> Vec2 {
        Vec2::new(self.width_m * 0.5, self.height_m * 0.5)
    }

    /// Ray/panel intersection. `t` is measured along the unit ray.
    pub fn ray_hit(&self, ray: &Ray, max_dist: f32) -> Option<PanelHit> {
        let (_, _, normal) = self.basis();
        let denom = ray.dir.dot(normal);
        if denom.abs() < 1e-6 {
            return None;
        }
        let t = (self.center.v - ray.origin.v).dot(normal) / denom;
        if !(0.02..=max_dist).contains(&t) {
            return None;
        }
        let world = ray.at(t);
        let local = self.world_to_panel(world)?;
        let he = self.half_extents();
        let inside = local.x().abs() <= he.x && local.y().abs() <= he.y;
        Some(PanelHit { t, world, local, inside, half_extents: he })
    }
}

/// Result of a raycast against one panel.
#[derive(Clone, Copy, Debug)]
pub struct PanelHit {
    pub t: f32,
    pub world: Point3<WorldSpace>,
    pub local: Point<PanelLocal>,
    pub inside: bool,
    pub half_extents: Vec2,
}

impl PanelHit {
    /// `[0,1]²` coordinates inside the panel (only meaningful when `inside`).
    pub fn uv(&self) -> Vec2 {
        Vec2::new(
            self.local.x() / (2.0 * self.half_extents.x) + 0.5,
            0.5 - self.local.y() / (2.0 * self.half_extents.y),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32, eps: f32) -> bool {
        (a - b).abs() <= eps
    }

    #[test]
    fn affine_inverse_roundtrip() {
        let aff = Affine2 { a: 2.0, b: 0.3, c: -0.7, d: 1.5, tx: 12.0, ty: -4.0 };
        let inv = aff.inverse().expect("invertible");
        for &(x, y) in &[(0.0, 0.0), (1.0, -1.0), (640.0, 480.0), (-33.5, 91.25)] {
            let p = Vec2::new(x, y);
            let q = inv.apply(aff.apply(p));
            assert!(approx(p.x, q.x, 1e-4) && approx(p.y, q.y, 1e-4), "{p:?} -> {q:?}");
        }
        assert!((aff.then(&inv).a - 1.0).abs() < 1e-5);
        assert!(aff.then(&inv).tx.abs() < 1e-4);
    }

    #[test]
    fn singular_affine_is_rejected() {
        let aff = Affine2 { a: 0.0, b: 0.0, c: 0.0, d: 0.0, tx: 1.0, ty: 1.0 };
        assert_eq!(aff.determinant(), 0.0);
        assert!(aff.inverse().is_none());
    }

    #[test]
    fn camera_px_normalization_and_mirror() {
        let cam = CameraModel::new(1280, 720, MirrorPolicy::Off);
        let fwd = cam.camera_px_to_normalized();
        let p = fwd.apply(Point::<CameraPx>::new(640.0, 360.0));
        assert!(approx(p.x(), 0.5, 1e-6) && approx(p.y(), 0.5, 1e-6));
        // Not mirrored: left edge stays at u = 0.
        assert!(approx(fwd.apply(Point::<CameraPx>::new(0.0, 0.0)).x(), 0.0, 1e-6));

        let mirrored = CameraModel::new(1280, 720, MirrorPolicy::On);
        let m = mirrored.camera_px_to_normalized();
        assert!(approx(m.apply(Point::<CameraPx>::new(0.0, 0.0)).x(), 1.0, 1e-6));
        assert!(approx(m.apply(Point::<CameraPx>::new(1280.0, 0.0)).x(), 0.0, 1e-6));
        assert!(m.flips_handedness());
        assert!(!fwd.flips_handedness());
    }

    #[test]
    fn mirror_parity_is_xor_along_the_chain() {
        for mirror in [false, true] {
            let cam = CameraModel::new(640, 480, if mirror { MirrorPolicy::On } else { MirrorPolicy::Off });
            let chain = cam.camera_px_to_ndc_unit();
            assert_eq!(chain.mirrors_x(), mirror);
            // Raw determinant parity: the NDC y-flip is itself one reflection,
            // so the sign toggles whenever the mirror leg is active.
            assert_eq!(chain.flips_handedness(), !mirror);
            let back = chain.inverse().expect("invertible");
            let px = Point::<CameraPx>::new(123.0, 456.0);
            let rt = back.apply(chain.apply(px));
            assert!(approx(rt.x(), 123.0, 1e-3) && approx(rt.y(), 456.0, 1e-3));
        }
    }

    #[test]
    fn ndc_unit_maps_corners() {
        let cam = CameraModel::new(1920, 1080, MirrorPolicy::Off);
        let t = cam.normalized_to_ndc_unit();
        let tl = t.apply(Point::<NormalizedFrame>::new(0.0, 0.0));
        let br = t.apply(Point::<NormalizedFrame>::new(1.0, 1.0));
        assert!(approx(tl.x(), -1.0, 1e-6) && approx(tl.y(), 1.0, 1e-6));
        assert!(approx(br.x(), 1.0, 1e-6) && approx(br.y(), -1.0, 1e-6));
    }

    #[test]
    fn passthrough_layout_never_stretches() {
        // 16:9 source into 4:3 target: fit width, letterbox vertically.
        let l = PassthroughLayout::contain(1920, 1080, 800, 600);
        assert!(approx(l.scale.x, 1.0, 1e-6));
        assert!(l.scale.y < 1.0);
        // 4:3 source into 21:9 target: fit height, pillarbox horizontally.
        let l2 = PassthroughLayout::contain(640, 480, 2100, 900);
        assert!(approx(l2.scale.y, 1.0, 1e-6));
        assert!(l2.scale.x < 1.0);
        // Degenerate inputs must not panic.
        let l3 = PassthroughLayout::contain(0, 0, 0, 0);
        assert_eq!(l3.scale, Vec2::new(1.0, 1.0));
    }

    #[test]
    fn ray_roundtrip_matches_frame_coordinates() {
        let cam = CameraModel::new(1280, 720, MirrorPolicy::Off).with_fov(60.0);
        for &(u, v) in &[(0.5, 0.5), (0.25, 0.75), (0.9, 0.1)] {
            let p = Point::<NormalizedFrame>::new(u, v);
            let ray = cam.normalized_to_ray(p);
            assert!(approx(ray.dir.length(), 1.0, 1e-5));
            let back = cam.ray_to_normalized(ray.dir).expect("in front of camera");
            assert!(approx(back.x(), u, 1e-4) && approx(back.y(), v, 1e-4), "{back:?}");
        }
        // A ray pointing behind the camera has no frame coordinate.
        assert!(cam.ray_to_normalized(Vec3::new(0.0, 0.0, 1.0)).is_none());
    }

    #[test]
    fn ray_direction_respects_mirror() {
        let cam = CameraModel::new(1280, 720, MirrorPolicy::On);
        // Left side of the *sensor* appears on the right after mirroring.
        let left_px = Point::<CameraPx>::new(0.0, 360.0);
        let ray = cam.camera_px_to_ray(left_px);
        assert!(ray.dir.x > 0.0, "mirrored left sensor column must ray to +x");
    }

    #[test]
    fn panel_hit_testing_in_panel_space() {
        let panel = PanelTransform::new(Vec3::new(0.0, 0.0, -1.0), 0.6, 0.4);
        // Straight ahead: hits the centre.
        let ray = Ray::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0));
        let hit = panel.ray_hit(&ray, 10.0).expect("hit");
        assert!(approx(hit.t, 1.0, 1e-4));
        assert!(hit.inside);
        assert!(approx(hit.local.x(), 0.0, 1e-5) && approx(hit.local.y(), 0.0, 1e-5));
        assert!(approx(hit.uv().x, 0.5, 1e-5));

        // Outside the half extents.
        let ray2 = Ray::new(Point3::new(0.5, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0));
        let hit2 = panel.ray_hit(&ray2, 10.0).expect("plane hit");
        assert!(!hit2.inside, "0.5 m right of a 0.6 m wide panel is outside");

        // Behind the ray → no hit.
        let back = Ray::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
        assert!(panel.ray_hit(&back, 10.0).is_none());

        // Parallel ray → no hit, no panic.
        let parallel = Ray::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0));
        assert!(panel.ray_hit(&parallel, 10.0).is_none());
    }

    #[test]
    fn panel_world_local_roundtrip() {
        let panel = PanelTransform::new(Vec3::new(0.1, 0.2, -0.9), 0.5, 0.3)
            .with_rotation(0.15, -0.1);
        for &(x, y) in &[(0.0, 0.0), (0.2, -0.1), (-0.24, 0.14)] {
            let local = Point::<PanelLocal>::new(x, y);
            let world = panel.panel_to_world(local);
            let back = panel.world_to_panel(world).expect("invertible panel");
            assert!(approx(back.x(), x, 1e-4) && approx(back.y(), y, 1e-4), "{back:?}");
        }
    }

    #[test]
    fn panel_near_grazing_angle_is_degenerate_not_panicking() {
        let panel = PanelTransform::new(Vec3::new(0.0, 0.0, -1.0), 0.5, 0.5)
            .with_rotation(std::f32::consts::FRAC_PI_2, 0.0);
        // Edge-on panel: world_to_panel may fail, but must never panic.
        let _ = panel.world_to_panel(Point3::new(0.0, 0.0, -1.0));
        let ray = Ray::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0));
        let _ = panel.ray_hit(&ray, 10.0);
    }

    #[test]
    fn facing_defaults_are_never_implicitly_mirrored() {
        assert_eq!(Facing::Rear.default_mirror(true), MirrorPolicy::Off);
        assert_eq!(Facing::External.default_mirror(true), MirrorPolicy::Off);
        assert_eq!(Facing::Unknown.default_mirror(true), MirrorPolicy::Off);
        assert_eq!(Facing::Front.default_mirror(false), MirrorPolicy::Off);
        assert_eq!(Facing::Front.default_mirror(true), MirrorPolicy::On);
    }
}
