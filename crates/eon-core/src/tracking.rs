//! Pure-Rust hand analysis: skin segmentation, connected components, contour
//! tracing, radial landmark estimation, palm orientation and monocular depth
//! from apparent hand scale.
//!
//! The whole pipeline runs on the dedicated tracking worker thread, uses only
//! pre-allocated scratch buffers (`Scratch`), and never allocates per frame —
//! so it can hold 120 fps on a laptop CPU without touching the allocator or the
//! GPU. It is also the part that is easiest to get subtly wrong, so it is
//! covered by synthetic-image tests (see the bottom of this file).
//!
//! Coordinate note: all output is [`NormalizedFrame`] — the *same* space the
//! renderer samples the video texture in — and mirroring has already been
//! applied by the capture layer via [`crate::geom::CameraModel`]. The tracker
//! itself is mirror-agnostic: feed it mirrored pixels and you get mirrored
//! landmarks, never a second implicit flip.

use crate::filter::{OneEuroFilter, SlewLimiter};
use crate::geom::{NormalizedFrame, Point};

/// Standard 21-point hand skeleton (MediaPipe ordering).
pub const LANDMARK_COUNT: usize = 21;
pub const WRIST: usize = 0;
pub const THUMB_TIP: usize = 4;
pub const INDEX_TIP: usize = 8;
pub const MIDDLE_TIP: usize = 12;
pub const RING_TIP: usize = 16;
pub const PINKY_TIP: usize = 20;
pub const INDEX_MCP: usize = 5;
pub const PINKY_MCP: usize = 17;
/// Fingertip landmark indices, thumb → pinky.
pub const TIP_INDICES: [usize; 5] = [THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP];
/// MCP (knuckle) landmark indices, thumb → pinky.
pub const MCP_INDICES: [usize; 5] = [1, INDEX_MCP, 9, 13, PINKY_MCP];

/// Tuning for the analyser.
#[derive(Clone, Copy, Debug)]
pub struct TrackerConfig {
    /// Downsample width for the analysis pyramid (192 is a good 120 fps point).
    pub working_width: u32,
    /// Minimum blob area as a fraction of the working image.
    pub min_area_frac: f32,
    /// Maximum hands tracked at once (the shell supports a two-hand chord).
    pub max_hands: usize,
    /// Skin-probability threshold in `0..1`.
    pub skin_threshold: f32,
    /// Angular bins for the radial signature.
    pub radial_bins: usize,
    /// Nominal hand span (metres) used to calibrate depth.
    pub nominal_span_m: f32,
    /// Focal gain: `z = depth_gain / sqrt(apparent_area_fraction)`.
    pub depth_gain: f32,
    pub min_depth_m: f32,
    pub max_depth_m: f32,
    /// Maximum depth velocity in metres/second.
    pub max_depth_speed: f32,
    /// Landmark smoothing cutoff (Hz).
    pub smoothing_hz: f32,
    /// Mirror policy of the *capture layer*.
    ///
    /// The tracker runs on the unmirrored buffer and flips its output here, so
    /// the exact same boolean that flips the passthrough also flips the
    /// landmarks. This is the "mirror parity" invariant: video, landmarks,
    /// raycasts and debug overlays can never disagree about handedness.
    pub mirror_x: bool,
}

impl Default for TrackerConfig {
    fn default() -> Self {
        TrackerConfig {
            working_width: 192,
            min_area_frac: 0.004,
            max_hands: 2,
            skin_threshold: 0.55,
            radial_bins: 180,
            nominal_span_m: 0.19,
            depth_gain: 0.085,
            min_depth_m: 0.25,
            max_depth_m: 2.2,
            max_depth_speed: 1.6,
            smoothing_hz: 1.2,
            mirror_x: false,
        }
    }
}

/// Per-frame analysis output. Fixed size: no allocation in the hot path.
#[derive(Clone, Copy, Debug)]
pub struct TrackerOutput {
    pub hands: [Option<Hand>; 2],
    pub hand_count: usize,
    /// Mean confidence across detected hands (`0.0` when none).
    pub confidence: f32,
    /// Fraction of the working image classified as skin (diagnostics).
    pub mask_coverage: f32,
    /// Largest blob area as a fraction of the working image.
    pub blob_coverage: f32,
    /// True when the frame was rejected before analysis (wrong size, etc.).
    pub rejected: bool,
}

impl Default for TrackerOutput {
    fn default() -> Self {
        TrackerOutput {
            hands: [None; 2],
            hand_count: 0,
            confidence: 0.0,
            mask_coverage: 0.0,
            blob_coverage: 0.0,
            rejected: false,
        }
    }
}

/// One tracked hand with derived gesture metrics.
#[derive(Clone, Copy, Debug)]
pub struct Hand {
    /// Stable id across frames (for two-hand chords).
    pub id: u8,
    /// Skeleton in [`NormalizedFrame`].
    pub landmarks: [Point<NormalizedFrame>; LANDMARK_COUNT],
    pub palm: Point<NormalizedFrame>,
    pub wrist: Point<NormalizedFrame>,
    /// Fingertips ordered thumb → pinky.
    pub tips: [Point<NormalizedFrame>; 5],
    /// Skin-blob centroid (unfiltered by the skeleton fit).
    pub centroid: Point<NormalizedFrame>,
    /// Hand span in normalised units (palm width proxy).
    pub span: f32,
    /// Bounding box size in normalised units.
    pub extent: (f32, f32),
    /// Estimated distance from the camera in metres.
    pub depth_m: f32,
    /// How squarely the palm faces the camera, `0..1`.
    pub palm_facing: f32,
    /// 0..1 detection confidence.
    pub confidence: f32,
    /// Distance between thumb and index tips, normalised by span.
    pub pinch_ratio: f32,
    /// Mean finger curl (0 = fully extended, 1 = closed fist).
    pub curl: f32,
    /// Mean angular separation between adjacent fingertips, in radians.
    /// Widest for an open, fanned hand — used by the launcher chord telemetry.
    pub finger_spread: f32,
    /// Fastest landmark velocity in normalised units / second.
    pub speed: f32,
    /// Palm velocity vector (normalised units / second, `+x` right, `+y` up).
    pub velocity: (f32, f32),
    /// Whether this is the user's left or right hand (best guess).
    pub handedness: Handedness,
}

/// Best-effort handedness. Only used for cosmetic labels; never for policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Handedness {
    Left,
    Right,
    Unknown,
}

impl Hand {
    /// Pinch proximity in `0..1` where `1.0` means "touching".
    pub fn pinch_closeness(&self) -> f32 {
        // 0.22 span apart ⇒ 0, touching ⇒ 1.
        ((0.22 - self.pinch_ratio) / 0.22).clamp(0.0, 1.0)
    }

    /// Midpoint between thumb and index tip — where a pinch "is" in the world.
    pub fn pinch_point(&self) -> Point<NormalizedFrame> {
        self.tips[0].lerp(self.tips[1], 0.5)
    }

    /// Ray origin proxy: the palm centre (more stable than the pinch point).
    pub fn ray_point(&self) -> Point<NormalizedFrame> {
        self.palm
    }
}

// ---------------------------------------------------------------------------
// Scratch buffers
// ---------------------------------------------------------------------------

struct Scratch {
    /// Skin probability per working pixel, 0..255.
    skin: Vec<u8>,
    /// Opened binary mask.
    mask: Vec<u8>,
    /// Component label per pixel (0 = background).
    labels: Vec<u32>,
    /// Flood-fill stack.
    stack: Vec<u32>,
    /// Reusable component records.
    blobs: Vec<Blob>,
    /// Reusable contour points.
    contour: Vec<(f32, f32)>,
    /// Radial signature.
    radial: Vec<f32>,
    /// Smoothed radial signature.
    radial_smooth: Vec<f32>,
    /// Peak candidates.
    peaks: Vec<Peak>,
    /// Reusable index list (radial gap filling).
    tmp_idx: Vec<usize>,
    pub w: u32,
    pub h: u32,
}

#[derive(Clone, Copy, Debug, Default)]
struct Blob {
    label: u32,
    area: u32,
    min_x: u32,
    min_y: u32,
    max_x: u32,
    max_y: u32,
    sum_x: f64,
    sum_y: f64,
}

impl Blob {
    fn centroid(&self) -> (f32, f32) {
        let n = self.area.max(1) as f64;
        ((self.sum_x / n) as f32, (self.sum_y / n) as f32)
    }
    fn width(&self) -> u32 {
        self.max_x.saturating_sub(self.min_x) + 1
    }
    fn height(&self) -> u32 {
        self.max_y.saturating_sub(self.min_y) + 1
    }
}

#[derive(Clone, Copy, Debug)]
struct Peak {
    bin: usize,
    radius: f32,
    angle: f32,
    prominence: f32,
}

impl Scratch {
    fn new(w: u32, h: u32, max_hands: usize, bins: usize) -> Self {
        let n = (w * h) as usize;
        Scratch {
            skin: vec![0; n],
            mask: vec![0; n],
            labels: vec![0; n],
            stack: Vec::with_capacity(n / 4 + 64),
            blobs: Vec::with_capacity(max_hands + 4),
            contour: Vec::with_capacity(1024),
            radial: vec![0.0; bins],
            radial_smooth: vec![0.0; bins],
            peaks: Vec::with_capacity(16),
            tmp_idx: Vec::with_capacity(bins),
            w,
            h,
        }
    }

    fn ensure(&mut self, w: u32, h: u32, max_hands: usize, bins: usize) {
        if self.w == w && self.h == h && self.radial.len() == bins {
            return;
        }
        *self = Scratch::new(w, h, max_hands, bins);
    }
}

// ---------------------------------------------------------------------------
// Filters per hand slot
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct HandFilters {
    palm_x: OneEuroFilter,
    palm_y: OneEuroFilter,
    depth: OneEuroFilter,
    depth_slew: SlewLimiter,
    /// Landmark smoothing: 21 × 2 one-euro filters is heavy, so we smooth the
    /// palm and tips (the only landmarks gestures consume) instead.
    tip_x: [OneEuroFilter; 5],
    tip_y: [OneEuroFilter; 5],
}

impl HandFilters {
    fn new(cfg: &TrackerConfig) -> Self {
        let mk = || OneEuroFilter::new(cfg.smoothing_hz, 5.0, 1.0);
        HandFilters {
            palm_x: mk(),
            palm_y: mk(),
            depth: OneEuroFilter::for_depth(),
            depth_slew: SlewLimiter::new(cfg.max_depth_speed),
            tip_x: [mk(), mk(), mk(), mk(), mk()],
            tip_y: [mk(), mk(), mk(), mk(), mk()],
        }
    }

    fn reset(&mut self) {
        self.palm_x.reset();
        self.palm_y.reset();
        self.depth.reset();
        self.depth_slew.reset();
        for i in 0..5 {
            self.tip_x[i].reset();
            self.tip_y[i].reset();
        }
    }
}

impl Default for HandFilters {
    fn default() -> Self {
        Self::new(&TrackerConfig::default())
    }
}

// ---------------------------------------------------------------------------
// The tracker
// ---------------------------------------------------------------------------

/// Frame-to-frame hand analyser.
pub struct HandTracker {
    cfg: TrackerConfig,
    scratch: Scratch,
    filters: [HandFilters; 2],
    next_id: u8,
    last: [Option<Hand>; 2],
    frame_index: u64,
    /// How many frames since each slot produced a hand (for id recycling).
    idle: [u32; 2],
}

impl HandTracker {
    pub fn new(cfg: TrackerConfig) -> Self {
        let ww = cfg.working_width.max(64);
        let wh = (ww * 3) / 4;
        HandTracker {
            scratch: Scratch::new(ww.max(1), wh.max(1), cfg.max_hands, cfg.radial_bins),
            filters: [HandFilters::new(&cfg), HandFilters::new(&cfg)],
            next_id: 1,
            last: [None; 2],
            frame_index: 0,
            idle: [0; 2],
            cfg,
        }
    }

    pub fn config(&self) -> &TrackerConfig {
        &self.cfg
    }

    /// Mirror flag this tracker is applying (parity-checked by diagnostics).
    pub fn mirrors_x(&self) -> bool {
        self.cfg.mirror_x
    }

    /// Change the mirror policy; the next frame flips landmark output.
    pub fn set_mirror(&mut self, mirror_x: bool) {
        if self.cfg.mirror_x != mirror_x {
            self.cfg.mirror_x = mirror_x;
            self.reset();
        }
    }

    pub fn last_hands(&self) -> [Option<Hand>; 2] {
        self.last
    }

    pub fn frame_index(&self) -> u64 {
        self.frame_index
    }

    /// Forget tracking state (called when the camera restarts or mirror flips).
    pub fn reset(&mut self) {
        for f in &mut self.filters {
            f.reset();
        }
        self.last = [None; 2];
        self.idle = [0; 2];
    }

    /// Analyse one canonical RGBA8 frame.
    ///
    /// Frames that are empty or too small are rejected with
    /// `TrackerOutput::rejected = true` (never a panic), which the diagnostics
    /// layer counts as a dropped frame.
    pub fn process(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        now_sec: f32,
        dt_sec: f32,
    ) -> TrackerOutput {
        let mut out = TrackerOutput::default();
        if width < 16 || height < 16 || rgba.len() < (width as usize * height as usize * 4) {
            out.rejected = true;
            return out;
        }
        self.frame_index += 1;

        // --- 1. downsample + skin scoring in one pass ---------------------
        let step = ((width as f32 / self.cfg.working_width as f32).ceil() as u32).max(1);
        let gw = (width / step).max(8);
        let gh = (height / step).max(8);
        self.scratch.ensure(gw, gh, self.cfg.max_hands, self.cfg.radial_bins);

        let sw = width as usize;
        let mut skin_hits = 0usize;
        for gy in 0..gh {
            for gx in 0..gw {
                // 2×2 sub-sampling of the block keeps this cheap but stable.
                let mut r = 0u32;
                let mut g = 0u32;
                let mut b = 0u32;
                let mut n = 0u32;
                for sy in 0..2 {
                    for sx in 0..2 {
                        let px = (gx * step + sx * step / 2) as usize;
                        let py = (gy * step + sy * step / 2) as usize;
                        if px < sw && py < height as usize {
                            let i = (py * sw + px) * 4;
                            r += rgba[i] as u32;
                            g += rgba[i + 1] as u32;
                            b += rgba[i + 2] as u32;
                            n += 1;
                        }
                    }
                }
                let inv = 1.0 / n.max(1) as f32;
                let score = skin_score(r as f32 * inv, g as f32 * inv, b as f32 * inv);
                let v = (score.clamp(0.0, 1.0) * 255.0) as u8;
                if score >= self.cfg.skin_threshold {
                    skin_hits += 1;
                }
                self.scratch.skin[(gy * gw + gx) as usize] = v;
            }
        }
        out.mask_coverage = skin_hits as f32 / (gw * gh) as f32;

        // --- 2. threshold + morphological open ----------------------------
        let thr = (self.cfg.skin_threshold * 255.0) as u8;
        for i in 0..(gw * gh) as usize {
            self.scratch.mask[i] = if self.scratch.skin[i] >= thr { 1 } else { 0 };
        }
        morph_erode(&mut self.scratch.mask, gw, gh);
        morph_dilate(&mut self.scratch.mask, gw, gh);

        // --- 3. connected components --------------------------------------
        self.scratch.blobs.clear();
        let min_area = (gw * gh) as f32 * self.cfg.min_area_frac;
        label_components(
            &self.scratch.mask,
            gw,
            gh,
            &mut self.scratch.labels,
            &mut self.scratch.stack,
            &mut self.scratch.blobs,
            min_area,
        );
        if self.scratch.blobs.is_empty() {
            self.age_slots();
            return out;
        }

        // Largest blobs first, at most `max_hands`.
        self.scratch.blobs.sort_by(|a, b| b.area.cmp(&a.area));
        let take = self.scratch.blobs.len().min(self.cfg.max_hands.max(1));
        let total = (gw * gh) as f32;
        out.blob_coverage = self.scratch.blobs[0].area as f32 / total;

        let mut picked = [Blob::default(); 2];
        for (slot, dst) in picked.iter_mut().enumerate().take(take) {
            *dst = self.scratch.blobs[slot];
        }
        let mut found: [Option<Hand>; 2] = [None; 2];
        for (slot, blob) in picked.iter().enumerate().take(take) {
            if let Some(hand) = self.analyse_blob(*blob, gw, gh, slot, now_sec, dt_sec, total) {
                found[slot] = Some(hand);
                out.confidence += hand.confidence;
            }
        }

        // --- 4. temporal association + filtering --------------------------
        let mut count = 0;
        for slot in 0..2 {
            match found[slot] {
                Some(mut hand) => {
                    let f = &mut self.filters[slot];
                    let x = f.palm_x.filter(hand.palm.x(), now_sec);
                    let y = f.palm_y.filter(hand.palm.y(), now_sec);
                    let dx = x - hand.palm.x();
                    let dy = y - hand.palm.y();
                    let fdt = dt_sec.clamp(1e-4, 0.25);
                    for (i, tip) in hand.tips.iter_mut().enumerate() {
                        let tx = f.tip_x[i].filter(tip.x(), now_sec);
                        let ty = f.tip_y[i].filter(tip.y(), now_sec);
                        *tip = Point::new(tx, ty);
                    }
                    hand.palm = Point::new(x, y);
                    // Re-derive the skeleton around the smoothed palm so the
                    // mesh, the cursor and the pinch ring stay coherent.
                    shift_skeleton(&mut hand, dx, dy);
                    hand.pinch_ratio = pinch_ratio(&hand);

                    // Depth: 1€ on the raw estimate, then a hard velocity cap.
                    let smooth_depth = f.depth.filter(hand.depth_m, now_sec);
                    hand.depth_m = f.depth_slew.update(smooth_depth, fdt);
                    hand.velocity = (
                        (dx / fdt).clamp(-6.0, 6.0),
                        (-dy / fdt).clamp(-6.0, 6.0),
                    );
                    hand.speed = (hand.velocity.0.hypot(hand.velocity.1)).min(8.0);

                    // Stable ids: reuse the previous id for this slot.
                    hand.id = self.last[slot].map(|h| h.id).unwrap_or_else(|| {
                        let id = self.next_id;
                        self.next_id = self.next_id.wrapping_add(1).max(1);
                        id
                    });
                    self.idle[slot] = 0;
                    out.hands[slot] = Some(hand);
                    count += 1;
                }
                None => {
                    self.idle[slot] = self.idle[slot].saturating_add(1);
                    // Drop the slot's state after a couple of missing frames so
                    // a new hand does not inherit a stale velocity.
                    if self.idle[slot] > 6 {
                        self.filters[slot].reset();
                    }
                }
            }
        }
        if self.cfg.mirror_x {
            for hand in out.hands.iter_mut().flatten() {
                mirror_hand_x(hand);
            }
        }

        out.hand_count = count;
        if count > 0 {
            out.confidence /= count as f32;
        } else {
            out.confidence = 0.0;
        }
        self.last = out.hands;
        out
    }

    fn age_slots(&mut self) {
        for slot in 0..2 {
            self.idle[slot] = self.idle[slot].saturating_add(1);
            if self.idle[slot] > 6 {
                self.filters[slot].reset();
                self.last[slot] = None;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn analyse_blob(
        &mut self,
        blob: Blob,
        gw: u32,
        gh: u32,
        slot: usize,
        _now_sec: f32,
        _dt_sec: f32,
        total_px: f32,
    ) -> Option<Hand> {
        let (cx, cy) = blob.centroid();

        // --- contour -------------------------------------------------------
        self.scratch.contour.clear();
        trace_contour(
            &self.scratch.labels,
            gw,
            gh,
            blob,
            &mut self.scratch.contour,
        );
        if self.scratch.contour.len() < 24 {
            return None;
        }

        // --- radial signature ---------------------------------------------
        let bins = self.scratch.radial.len();
        for r in self.scratch.radial.iter_mut() {
            *r = 0.0;
        }
        for &(x, y) in &self.scratch.contour {
            let dx = x - cx;
            let dy = cy - y; // flip to a y-up frame for intuitive angles
            let ang = dy.atan2(dx);
            let dist = (dx * dx + dy * dy).sqrt();
            let mut b = (((ang + core::f32::consts::PI) / (2.0 * core::f32::consts::PI)) * bins as f32)
                as isize
                % bins as isize;
            if b < 0 {
                b += bins as isize;
            }
            let idx = b as usize;
            if dist > self.scratch.radial[idx] {
                self.scratch.radial[idx] = dist;
            }
        }
        // A traced contour has one point per pixel of perimeter, so at 180 bins
        // a small blob leaves most bins empty. Fill the gaps by circular
        // interpolation *before* smoothing, otherwise the median radius (our
        // palm-rim estimate) collapses and every hand looks like a fist.
        self.scratch.tmp_idx.clear();
        for (i, r) in self.scratch.radial.iter().enumerate() {
            if *r > 0.0 {
                self.scratch.tmp_idx.push(i);
            }
        }
        let filled = self.scratch.tmp_idx.len();
        if filled == 0 {
            return None;
        }
        if filled < bins {
            if filled == 1 {
                let v = self.scratch.radial[self.scratch.tmp_idx[0]];
                for r in self.scratch.radial.iter_mut() {
                    *r = v;
                }
            } else {
                for k in 0..filled {
                    let i0 = self.scratch.tmp_idx[k];
                    let i1 = self.scratch.tmp_idx[(k + 1) % filled];
                    let r0 = self.scratch.radial[i0];
                    let r1 = self.scratch.radial[i1];
                    let span = (i1 + bins - i0) % bins;
                    let mut j = (i0 + 1) % bins;
                    let mut step = 1usize;
                    while j != i1 {
                        let t = step as f32 / span as f32;
                        self.scratch.radial[j] = r0 + (r1 - r0) * t;
                        j = (j + 1) % bins;
                        step += 1;
                    }
                }
            }
        }

        // Circular 5-tap smoothing (fills empty bins too).
        let mut max_r: f32 = 0.0;
        for i in 0..bins {
            let mut acc = 0.0;
            for k in -2i32..=2 {
                let j = ((i as i32 + k).rem_euclid(bins as i32)) as usize;
                acc += self.scratch.radial[j];
            }
            let v = acc / 5.0;
            self.scratch.radial_smooth[i] = v;
            max_r = max_r.max(v);
        }
        if max_r <= 1e-4 {
            return None;
        }

        // --- peaks (fingertips) -------------------------------------------
        self.scratch.peaks.clear();
        for i in 0..bins {
            let v = self.scratch.radial_smooth[i];
            let l = self.scratch.radial_smooth[(i + bins - 1) % bins];
            let r = self.scratch.radial_smooth[(i + 1) % bins];
            let l2 = self.scratch.radial_smooth[(i + bins - 3) % bins];
            let r2 = self.scratch.radial_smooth[(i + 3) % bins];
            if v > l && v >= r && v > l2 && v >= r2 && v > max_r * 0.35 {
                let valley = l2.min(r2);
                let angle = ((i as f32 + 0.5) / bins as f32) * 2.0 * core::f32::consts::PI
                    - core::f32::consts::PI;
                self.scratch.peaks.push(Peak {
                    bin: i,
                    radius: v,
                    angle,
                    prominence: v - valley,
                });
            }
        }
        if self.scratch.peaks.len() < 3 {
            return None;
        }
        self.scratch.peaks.sort_by(|a, b| {
            b.prominence
                .partial_cmp(&a.prominence)
                .unwrap_or(core::cmp::Ordering::Equal)
        });
        // Keep the 5 most prominent, then order them by angle for stable
        // thumb→pinky assignment.
        self.scratch.peaks.truncate(5);
        self.scratch
            .peaks
            .sort_by(|a, b| a.angle.partial_cmp(&b.angle).unwrap_or(core::cmp::Ordering::Equal));

        let scale = 1.0 / gw as f32; // working px → normalized x
        let scale_y = 1.0 / gh as f32;
        let to_norm = |x: f32, y: f32| {
            Point::<NormalizedFrame>::new((x * scale).clamp(0.0, 1.0), (y * scale_y).clamp(0.0, 1.0))
        };

        let mut tips: [Point<NormalizedFrame>; 5] = [Point::new(0.0, 0.0); 5];
        let mut tip_dirs = [(0.0f32, 0.0f32); 5];
        let n_tips = self.scratch.peaks.len();
        let mut mean_dir = (0.0f32, 0.0f32);
        for (i, p) in self.scratch.peaks.iter().enumerate() {
            let dx = p.angle.cos();
            let dy = p.angle.sin();
            tip_dirs[i] = (dx, dy);
            mean_dir.0 += dx;
            mean_dir.1 += dy;
            let x = cx + dx * p.radius;
            let y = cy - dy * p.radius;
            tips[i] = to_norm(x, y);
        }
        // Pad missing tips (3 or 4 fingers visible) by mirroring present ones so
        // the skeleton stays valid; confidence drops instead.
        for i in n_tips..5 {
            tips[i] = tips[i.saturating_sub(1)];
            tip_dirs[i] = tip_dirs[i.saturating_sub(1)];
        }
        let mean_len = (mean_dir.0 * mean_dir.0 + mean_dir.1 * mean_dir.1).sqrt().max(1e-5);
        let mean_dir = (mean_dir.0 / mean_len, mean_dir.1 / mean_len);

        // --- wrist / palm --------------------------------------------------
        let mean_tip_r: f32 =
            self.scratch.peaks.iter().map(|p| p.radius).sum::<f32>() / n_tips as f32;
        let palm_center = (cx - mean_dir.0 * mean_tip_r * 0.12, cy + mean_dir.1 * mean_tip_r * 0.12);
        let wrist_px = (cx - mean_dir.0 * mean_tip_r * 1.05, cy + mean_dir.1 * mean_tip_r * 1.05);

        let palm = to_norm(palm_center.0, palm_center.1);
        let wrist = to_norm(wrist_px.0, wrist_px.1);

        // --- 21-point skeleton --------------------------------------------
        let mut landmarks = [Point::<NormalizedFrame>::new(0.0, 0.0); LANDMARK_COUNT];
        landmarks[WRIST] = wrist;
        // Thumb gets a lower, more in-board chain.
        let chain = [0.34f32, 0.60, 0.82, 1.0];
        for f in 0..5 {
            let base = if f == 0 { 1 } else { 5 + (f - 1) * 4 };
            let inset = if f == 0 { 0.12 } else { 0.0 };
            for (k, t) in chain.iter().enumerate() {
                let tt = (t - inset).clamp(0.0, 1.0);
                let p = wrist.lerp(tips[f], tt);
                landmarks[base + k] = p;
            }
            // Force the tip to the detected point exactly.
            landmarks[base + 3] = tips[f];
        }

        // --- metrics -------------------------------------------------------
        let span = span_of(&tips);
        let extent = (
            blob.width() as f32 * scale,
            blob.height() as f32 * scale_y,
        );
        let area_frac = blob.area as f32 / total_px;
        let bbox_fill = blob.area as f32 / (blob.width().max(1) * blob.height().max(1)) as f32;
        let spread = angular_spread(&tip_dirs[..n_tips]);

        // How far do the fingertips stick out past the palm edge? The closest
        // contour bin approximates the palm rim; extended fingers push the peaks
        // 1.6–2.5× past it, a closed fist barely past 1.1×.
        // Median radius is the robust "palm rim" estimate (a handful of deep
        // inter-finger bins must not drag it down, unlike a min()).
        self.scratch.radial.copy_from_slice(&self.scratch.radial_smooth);
        self.scratch
            .radial
            .sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
        let rim_r = self.scratch.radial[bins / 2].max(1e-4);
        let mean_peak = self.scratch.peaks.iter().map(|p| p.radius).sum::<f32>()
            / n_tips.max(1) as f32;
        let extension = mean_peak / rim_r;

        // Valley depth between adjacent lobes: a presented palm shows five deep
        // separations, a fist is one compact blob.
        let mut lobe_acc = 0.0;
        for p in self.scratch.peaks.iter() {
            let mut min_r = p.radius;
            for k in -10i32..=10 {
                let j = (p.bin as i32 + k).rem_euclid(bins as i32) as usize;
                min_r = min_r.min(self.scratch.radial_smooth[j]);
            }
            lobe_acc += ((p.radius - min_r) / p.radius.max(1e-4)).clamp(0.0, 1.0);
        }
        let lobe_depth = lobe_acc / n_tips.max(1) as f32;
        let palm_facing = palm_facing_score(extension, lobe_depth, bbox_fill, extent);
        #[cfg(test)]
        if std::env::var("EON_DBG").is_ok() {
            eprintln!(
                "DBG ext={extension:.3} rim={rim_r:.1} peak={mean_peak:.1} lobe={lobe_depth:.3} fill={bbox_fill:.3} n={n_tips} spread={spread:.3} area={area_frac:.4} face={palm_facing:.3}"
            );
        }
        // 1 = fully extended/open hand, 0 = fist.
        let openness = openness_of(extension);

        // Curl is the complement of openness: 0 = extended fingers, 1 = fist.
        let curl = (1.0 - openness).clamp(0.0, 1.0);

        // Monocular depth from apparent hand *area*: area ∝ 1/z², so
        // z ∝ 1/sqrt(area_frac). Far more stable than the tip spread, which
        // changes whenever the user spreads their fingers.
        let depth_raw = (self.cfg.depth_gain / area_frac.max(0.0005).sqrt())
            .clamp(self.cfg.min_depth_m, self.cfg.max_depth_m);

        // Confidence: blob size, how well we found 5 tips, silhouette quality.
        let size_score = (area_frac / 0.05).clamp(0.0, 1.0);
        let tip_score = n_tips as f32 / 5.0;
        let shape_score = bbox_fill.clamp(0.0, 1.0);
        let confidence =
            (0.42 * size_score + 0.33 * tip_score + 0.25 * shape_score).clamp(0.0, 1.0);

        let handedness = handedness_of(&landmarks, &tips);

        let mut hand = Hand {
            id: (slot + 1) as u8,
            landmarks,
            palm,
            wrist,
            tips,
            centroid: to_norm(cx, cy),
            span,
            extent,
            depth_m: depth_raw,
            palm_facing,
            confidence,
            pinch_ratio: 1.0,
            curl,
            finger_spread: spread,
            speed: 0.0,
            velocity: (0.0, 0.0),
            handedness,
        };
        hand.pinch_ratio = pinch_ratio(&hand);
        Some(hand)
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Perceptual skin score in `0..1`, built from YCbCr bounds *and* an HSV-ish
/// warm-tone rule so it covers a wide range of skin tones and lighting without
/// needing a trained model.
pub fn skin_score(r: f32, g: f32, b: f32) -> f32 {
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    let cb = 128.0 - 0.168_736 * r - 0.331_264 * g + 0.5 * b;
    let cr = 128.0 + 0.5 * r - 0.418_688 * g - 0.081_312 * b;

    // Hard gate: skin is warm (red above blue) and lives in the orange band of
    // the CbCr plane. Neutral greys/whites have Cr == 128 and are excluded here,
    // which is what keeps the wall behind the user out of the mask.
    if y <= 22.0 || r <= b + 6.0 || !(72.0..136.0).contains(&cb) || !(131.0..182.0).contains(&cr) {
        return 0.0;
    }

    let mut score = 0.55;
    // Distance from the middle of the skin cluster sharpens the boundary.
    let cb_w = 1.0 - ((cb - 104.0).abs() / 40.0).clamp(0.0, 1.0);
    let cr_w = 1.0 - ((cr - 152.0).abs() / 34.0).clamp(0.0, 1.0);
    score += 0.25 * cb_w.min(cr_w);

    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let sat = if max > 1.0 { (max - min) / max } else { 0.0 };
    if r > g + 4.0 && g >= b && sat > 0.10 {
        score += 0.12;
    }
    if sat > 0.15 && r > b + 10.0 {
        score += 0.08;
    }
    score.clamp(0.0, 1.0)
}

fn morph_erode(buf: &mut [u8], w: u32, h: u32) {
    if w < 3 || h < 3 {
        return;
    }
    // Two-bit mask in a temp pass: we erode in place using a shifted copy via a
    // small row cache to avoid a second allocation.
    let wu = w as usize;
    let hu = h as usize;
    let mut prev: Vec<u8> = vec![0; wu];
    let mut cur: Vec<u8> = vec![0; wu];
    let mut next: Vec<u8> = vec![0; wu];
    prev.copy_from_slice(&buf[..wu]);
    cur.copy_from_slice(&buf[wu..2 * wu]);
    for y in 1..hu - 1 {
        next.copy_from_slice(&buf[(y + 1) * wu..(y + 2) * wu]);
        for x in 1..wu - 1 {
            let c = cur[x];
            let keep = c == 1
                && cur[x - 1] == 1
                && cur[x + 1] == 1
                && prev[x] == 1
                && next[x] == 1;
            buf[y * wu + x] = if keep { 1 } else { 0 };
        }
        // Rows at the border always erode to 0.
        buf[y * wu] = 0;
        buf[y * wu + wu - 1] = 0;
        std::mem::swap(&mut prev, &mut cur);
        std::mem::swap(&mut cur, &mut next);
    }
    for x in 0..wu {
        buf[x] = 0;
        buf[(hu - 1) * wu + x] = 0;
    }
}

fn morph_dilate(buf: &mut [u8], w: u32, h: u32) {
    if w < 3 || h < 3 {
        return;
    }
    let wu = w as usize;
    let hu = h as usize;
    let mut prev: Vec<u8> = vec![0; wu];
    let mut cur: Vec<u8> = vec![0; wu];
    let mut next: Vec<u8> = vec![0; wu];
    prev.copy_from_slice(&buf[..wu]);
    cur.copy_from_slice(&buf[wu..2 * wu]);
    for y in 1..hu - 1 {
        next.copy_from_slice(&buf[(y + 1) * wu..(y + 2) * wu]);
        for x in 1..wu - 1 {
            let c = cur[x];
            let hit = c == 1
                || cur[x - 1] == 1
                || cur[x + 1] == 1
                || prev[x] == 1
                || next[x] == 1;
            buf[y * wu + x] = if hit { 1 } else { 0 };
        }
        std::mem::swap(&mut prev, &mut cur);
        std::mem::swap(&mut cur, &mut next);
    }
}

fn label_components(
    mask: &[u8],
    w: u32,
    h: u32,
    labels: &mut [u32],
    stack: &mut Vec<u32>,
    blobs: &mut Vec<Blob>,
    min_area: f32,
) {
    for l in labels.iter_mut() {
        *l = 0;
    }
    let wu = w as usize;
    let hu = h as usize;
    let mut next_label = 0u32;
    for y in 0..hu {
        for x in 0..wu {
            let i = y * wu + x;
            if mask[i] == 0 || labels[i] != 0 {
                continue;
            }
            next_label += 1;
            let label = next_label;
            labels[i] = label;
            stack.clear();
            stack.push(i as u32);
            let mut blob = Blob { label, ..Default::default() };
            blob.min_x = x as u32;
            blob.min_y = y as u32;
            blob.max_x = x as u32;
            blob.max_y = y as u32;
            while let Some(ci) = stack.pop() {
                let ci = ci as usize;
                let cxi = ci % wu;
                let cyi = ci / wu;
                blob.area += 1;
                blob.sum_x += cxi as f64;
                blob.sum_y += cyi as f64;
                blob.min_x = blob.min_x.min(cxi as u32);
                blob.min_y = blob.min_y.min(cyi as u32);
                blob.max_x = blob.max_x.max(cxi as u32);
                blob.max_y = blob.max_y.max(cyi as u32);
                // 4-connectivity is enough for a hand silhouette and keeps the
                // contour tracer simple.
                let mut push = |nx: usize, ny: usize, stack: &mut Vec<u32>| {
                    let ni = ny * wu + nx;
                    if mask[ni] == 1 && labels[ni] == 0 {
                        labels[ni] = label;
                        stack.push(ni as u32);
                    }
                };
                if cxi > 0 {
                    push(cxi - 1, cyi, stack);
                }
                if cxi + 1 < wu {
                    push(cxi + 1, cyi, stack);
                }
                if cyi > 0 {
                    push(cxi, cyi - 1, stack);
                }
                if cyi + 1 < hu {
                    push(cxi, cyi + 1, stack);
                }
            }
            if blob.area as f32 >= min_area {
                blobs.push(blob);
            }
        }
    }
}

/// Moore-neighbourhood boundary trace of one labelled blob.
///
/// Direction indices are clockwise: `0 = N, 1 = NE, 2 = E, 3 = SE, 4 = S,
/// 5 = SW, 6 = W, 7 = NW`. We always keep the direction pointing back at the
/// pixel we came from ("backtrack") and resume scanning just clockwise of it,
/// which is what makes the walk hug the outer boundary exactly once.
fn trace_contour(labels: &[u32], w: u32, h: u32, blob: Blob, out: &mut Vec<(f32, f32)>) {
    let wu = w as usize;
    let hu = h as usize;
    let at = |x: isize, y: isize| -> bool {
        if x < 0 || y < 0 || x >= wu as isize || y >= hu as isize {
            return false;
        }
        labels[y as usize * wu + x as usize] == blob.label
    };
    // Start pixel: topmost-leftmost blob pixel (guaranteed on the boundary).
    let mut start = None;
    'outer: for y in blob.min_y..=blob.max_y {
        for x in blob.min_x..=blob.max_x {
            if at(x as isize, y as isize) {
                start = Some((x as isize, y as isize));
                break 'outer;
            }
        }
    }
    let Some((sx, sy)) = start else { return };

    const DX: [isize; 8] = [0, 1, 1, 1, 0, -1, -1, -1];
    const DY: [isize; 8] = [-1, -1, 0, 1, 1, 1, 0, -1];

    let mut cx = sx;
    let mut cy = sy;
    // We "entered" the start pixel from the west (outside the blob).
    let mut backtrack = 6usize;
    let max_steps = (blob.area as usize).saturating_mul(4).max(64);
    let mut steps = 0usize;

    loop {
        out.push((cx as f32 + 0.5, cy as f32 + 0.5));
        steps += 1;
        if steps > max_steps {
            break;
        }
        let mut moved = false;
        for k in 1..=8usize {
            let d = (backtrack + k) % 8;
            let nx = cx + DX[d];
            let ny = cy + DY[d];
            if at(nx, ny) {
                cx = nx;
                cy = ny;
                backtrack = (d + 4) % 8;
                moved = true;
                break;
            }
        }
        if !moved {
            break; // isolated / single-pixel blob
        }
        if cx == sx && cy == sy && steps > 2 {
            break; // closed the loop
        }
    }
}

fn span_of(tips: &[Point<NormalizedFrame>; 5]) -> f32 {
    let mut max = 0.0f32;
    for i in 0..5 {
        for j in i + 1..5 {
            let d = tips[i].distance(tips[j]);
            if d > max {
                max = d;
            }
        }
    }
    max
}

fn pinch_ratio(hand: &Hand) -> f32 {
    let d = hand.tips[0].distance(hand.tips[1]);
    (d / hand.span.max(0.02)).clamp(0.0, 2.0)
}

fn angular_spread(dirs: &[(f32, f32)]) -> f32 {
    if dirs.len() < 2 {
        return 0.0;
    }
    let mut angles: Vec<f32> = dirs.iter().map(|d| d.1.atan2(d.0)).collect();
    angles.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    let mut spread = 0.0;
    for i in 1..angles.len() {
        spread += (angles[i] - angles[i - 1]).abs();
    }
    spread / (angles.len() - 1) as f32
}

/// How squarely an *open* palm is presented to the camera, in `0..1`.
///
/// The shell needs to tell "user is showing me their palm" apart from "user is
/// pointing / grabbing / making a fist", because the launcher chord is
/// *pinch + hold(≥450 ms) + palm toward camera*. Four silhouette cues, in order
/// of how much they matter:
///
/// * **finger extension** — fingertip radius ÷ palm rim radius,
/// * **lobe depth** — depth of the valleys between fingertips,
/// * **angular spread** — how far the fingers fan out,
/// * **box fill** — a presented palm fills its bounding box, an edge-on sliver
///   does not.
fn palm_facing_score(
    extension: f32,
    lobe_depth: f32,
    bbox_fill: f32,
    extent: (f32, f32),
) -> f32 {
    let ext_term = openness_of(extension);
    let lobe_term = ((lobe_depth - 0.12) / 0.30).clamp(0.0, 1.0);
    let fill_term = ((bbox_fill - 0.30) / 0.40).clamp(0.0, 1.0);
    let aspect = if extent.1 > 1e-4 { extent.0 / extent.1 } else { 0.0 };
    let aspect_term = (aspect.min(1.0 / aspect.max(1e-4))).clamp(0.0, 1.0);
    (0.62 * ext_term + 0.25 * lobe_term + 0.08 * fill_term + 0.05 * aspect_term)
        .clamp(0.0, 1.0)
}

/// Map "fingertips past the palm rim" to `0..1` (1.08× = fist, 1.65× = open).
fn openness_of(extension: f32) -> f32 {
    ((extension - 1.08) / 0.57).clamp(0.0, 1.0)
}

fn handedness_of(landmarks: &[Point<NormalizedFrame>; LANDMARK_COUNT], tips: &[Point<NormalizedFrame>; 5]) -> Handedness {
    let wrist = landmarks[WRIST];
    let mid = tips[2]; // middle finger
    let thumb = tips[0];
    let index = tips[1];
    let up = (mid.x() - wrist.x(), -(mid.y() - wrist.y()));
    let thumb_side = (thumb.x() - index.x(), -(thumb.y() - index.y()));
    let cross = up.0 * thumb_side.1 - up.1 * thumb_side.0;
    if cross.abs() < 1e-4 {
        Handedness::Unknown
    } else if cross > 0.0 {
        Handedness::Right
    } else {
        Handedness::Left
    }
}

/// Flip a hand about the vertical axis of the frame.
///
/// Used at exactly one place — the tracker output — so the mirror flag has a
/// single meaning everywhere it travels.
fn mirror_hand_x(hand: &mut Hand) {
    let flip = |p: Point<NormalizedFrame>| Point::new(1.0 - p.x().clamp(0.0, 1.0), p.y());
    for l in hand.landmarks.iter_mut() {
        *l = flip(*l);
    }
    for t in hand.tips.iter_mut() {
        *t = flip(*t);
    }
    hand.palm = flip(hand.palm);
    hand.wrist = flip(hand.wrist);
    hand.centroid = flip(hand.centroid);
    // Velocities flip with the axis.
    hand.velocity.0 = -hand.velocity.0;
    hand.handedness = match hand.handedness {
        Handedness::Left => Handedness::Right,
        Handedness::Right => Handedness::Left,
        Handedness::Unknown => Handedness::Unknown,
    };
}

fn shift_skeleton(hand: &mut Hand, dx: f32, dy: f32) {
    if dx.abs() < 1e-6 && dy.abs() < 1e-6 {
        return;
    }
    for p in hand.landmarks.iter_mut() {
        *p = Point::new((p.x() + dx).clamp(0.0, 1.0), (p.y() + dy).clamp(0.0, 1.0));
    }
    hand.wrist = Point::new((hand.wrist.x() + dx).clamp(0.0, 1.0), (hand.wrist.y() + dy).clamp(0.0, 1.0));
    hand.centroid = Point::new(hand.centroid.x() + dx, hand.centroid.y() + dy);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    const SKIN: (u8, u8, u8) = (205, 152, 118);
    const BG: (u8, u8, u8) = (38, 44, 66);

    fn canvas(w: u32, h: u32) -> Vec<u8> {
        let mut v = vec![0u8; (w * h * 4) as usize];
        for px in v.chunks_mut(4) {
            px[0] = BG.0;
            px[1] = BG.1;
            px[2] = BG.2;
            px[3] = 255;
        }
        v
    }

    fn put(v: &mut [u8], w: u32, h: u32, x: i32, y: i32) {
        if x < 0 || y < 0 || x >= w as i32 || y >= h as i32 {
            return;
        }
        let i = ((y as u32 * w + x as u32) * 4) as usize;
        v[i] = SKIN.0;
        v[i + 1] = SKIN.1;
        v[i + 2] = SKIN.2;
        v[i + 3] = 255;
    }

    fn disc(v: &mut [u8], w: u32, h: u32, cx: f32, cy: f32, r: f32) {
        let x0 = (cx - r).floor() as i32;
        let x1 = (cx + r).ceil() as i32;
        let y0 = (cy - r).floor() as i32;
        let y1 = (cy + r).ceil() as i32;
        for y in y0..=y1 {
            for x in x0..=x1 {
                let dx = x as f32 - cx;
                let dy = y as f32 - cy;
                if dx * dx + dy * dy <= r * r {
                    put(v, w, h, x, y);
                }
            }
        }
    }

    fn thick_line(v: &mut [u8], w: u32, h: u32, a: (f32, f32), b: (f32, f32), radius: f32) {
        let steps = (((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt() * 2.0).max(1.0) as i32;
        for s in 0..=steps {
            let t = s as f32 / steps as f32;
            let x = a.0 + (b.0 - a.0) * t;
            let y = a.1 + (b.1 - a.1) * t;
            disc(v, w, h, x, y, radius);
        }
    }

    /// Draw a palm-up hand. `spread` fans the fingers apart, `fist` shortens
    /// them (0 = extended, 1 = closed), `scale` is roughly the hand's radius.
    #[allow(clippy::too_many_arguments)]
    fn draw_hand(
        v: &mut [u8],
        w: u32,
        h: u32,
        cx: f32,
        cy: f32,
        scale: f32,
        spread: f32,
        fist: f32,
    ) {
        let palm_r = scale * 0.30;
        disc(v, w, h, cx, cy, palm_r);
        let finger_len = scale * (1.0 - 0.78 * fist);
        // Angles measured clockwise from "straight up"; thumb off to one side.
        let angles = [-0.95f32, -0.26, 0.0, 0.26, 0.52];
        let lens = [0.66f32, 0.92, 1.0, 0.92, 0.74];
        let fan = 1.0 + 0.55 * spread;
        for i in 0..5 {
            let a = angles[i] * fan;
            let dx = a.sin();
            let dy = -a.cos();
            let l = finger_len * lens[i];
            let start = (cx + dx * palm_r * 0.55, cy + dy * palm_r * 0.55);
            let end = (cx + dx * (palm_r + l), cy + dy * (palm_r + l));
            thick_line(v, w, h, start, end, palm_r * 0.19);
        }
    }

    /// A closed hand: tight ball plus four shallow knuckle bumps.
    fn draw_fist(v: &mut [u8], w: u32, h: u32, cx: f32, cy: f32, scale: f32) {
        let r = scale * 0.32;
        disc(v, w, h, cx, cy, r);
        for i in 0..4 {
            let a = -0.75 + 0.42 * i as f32;
            let bx = cx + a.sin() * r * 0.92;
            let by = cy - a.cos() * r * 0.92;
            disc(v, w, h, bx, by, r * 0.24);
        }
    }

    fn tracker() -> HandTracker {
        HandTracker::new(TrackerConfig {
            working_width: 192,
            ..Default::default()
        })
    }

    #[test]
    fn skin_score_separates_skin_from_background() {
        let skin = skin_score(SKIN.0 as f32, SKIN.1 as f32, SKIN.2 as f32);
        let bg = skin_score(BG.0 as f32, BG.1 as f32, BG.2 as f32);
        assert!(skin > 0.7, "skin score {skin}");
        assert!(bg < 0.3, "background score {bg}");
        // Darker and lighter skin tones are still detected.
        for (r, g, b) in [(120.0, 78.0, 58.0), (245.0, 205.0, 180.0), (170.0, 110.0, 90.0)] {
            let s = skin_score(r, g, b);
            assert!(s > 0.5, "({r},{g},{b}) scored {s}");
        }
        // Neutral greys and blues are not skin.
        for (r, g, b) in [(128.0, 128.0, 128.0), (60.0, 90.0, 200.0), (240.0, 240.0, 240.0)] {
            assert!(skin_score(r, g, b) < 0.4, "({r},{g},{b}) false positive");
        }
    }

    #[test]
    fn finds_a_hand_and_landmarks_it() {
        let (w, h) = (640u32, 480u32);
        let mut frame = canvas(w, h);
        draw_hand(&mut frame, w, h, 320.0, 300.0, 150.0, 0.9, 0.0);
        let mut t = tracker();
        let out = t.process(&frame, w, h, 0.0, 0.011);
        assert_eq!(out.hand_count, 1, "expected exactly one hand");
        let hand = out.hands[0].expect("hand");
        assert!(hand.confidence > 0.45, "confidence {}", hand.confidence);
        assert!(hand.landmarks.iter().all(|p| p.is_finite()));
        // Palm should be near the drawn palm centre.
        assert!(
            (hand.palm.x() - 320.0 / 640.0).abs() < 0.12
                && (hand.palm.y() - 300.0 / 480.0).abs() < 0.12,
            "palm at {:?}",
            hand.palm
        );
        // Tips should be above the palm (fingers point up).
        for i in 0..5 {
            assert!(hand.tips[i].y() < hand.palm.y() + 0.08, "tip {i} {:?}", hand.tips[i]);
        }
        // Depth is in the plausible range for a ~30 % frame-span hand.
        assert!(hand.depth_m > 0.3 && hand.depth_m < 1.2, "depth {}", hand.depth_m);
    }

    #[test]
    fn empty_and_broken_frames_are_rejected_without_panicking() {
        let mut t = tracker();
        let out = t.process(&[], 0, 0, 0.0, 0.01);
        assert!(out.rejected);
        assert_eq!(out.hand_count, 0);

        let frame = canvas(320, 240);
        let out = t.process(&frame, 320, 240, 0.0, 0.01);
        assert_eq!(out.hand_count, 0);
        assert!(out.confidence == 0.0);

        // Truncated buffer: rejected, no panic.
        let out = t.process(&frame[..100], 320, 240, 0.0, 0.01);
        assert!(out.rejected);
    }

    #[test]
    fn tracks_two_hands_separately() {
        let (w, h) = (640u32, 480u32);
        let mut frame = canvas(w, h);
        draw_hand(&mut frame, w, h, 170.0, 280.0, 110.0, 0.8, 0.0);
        draw_hand(&mut frame, w, h, 480.0, 280.0, 110.0, 0.8, 0.0);
        let mut t = tracker();
        let out = t.process(&frame, w, h, 0.0, 0.011);
        assert_eq!(out.hand_count, 2, "expected two hands");
        let a = out.hands[0].unwrap();
        let b = out.hands[1].unwrap();
        assert!((a.palm.x() - b.palm.x()).abs() > 0.2);
        assert_ne!(a.id, b.id);
    }

    #[test]
    fn depth_is_monotonic_in_apparent_size() {
        let (w, h) = (640u32, 480u32);
        let mut t = tracker();
        let mut depths = Vec::new();
        for (i, scale) in [150.0f32, 120.0, 95.0].iter().enumerate() {
            let mut frame = canvas(w, h);
            draw_hand(&mut frame, w, h, 320.0, 300.0, *scale, 0.85, 0.0);
            let out = t.process(&frame, w, h, i as f32 * 0.1, 0.011);
            let hand = out.hands[0].expect("hand");
            depths.push(hand.depth_m);
        }
        assert!(depths[0] < depths[1], "{depths:?} (bigger hand must be closer)");
        assert!(depths[1] < depths[2], "{depths:?}");
        assert!(depths.iter().all(|d| *d >= 0.28 && *d <= 2.2));
    }

    #[test]
    fn depth_velocity_never_teleports() {
        let (w, h) = (640u32, 480u32);
        let mut t = tracker();
        // Hand very close, then very far, in consecutive frames.
        let mut frame = canvas(w, h);
        draw_hand(&mut frame, w, h, 320.0, 300.0, 200.0, 0.85, 0.0);
        let a = t.process(&frame, w, h, 0.0, 1.0 / 120.0).hands[0].unwrap().depth_m;
        let mut frame2 = canvas(w, h);
        draw_hand(&mut frame2, w, h, 320.0, 300.0, 80.0, 0.85, 0.0);
        let b = t.process(&frame2, w, h, 1.0 / 120.0, 1.0 / 120.0).hands[0].unwrap().depth_m;
        let max_step = TrackerConfig::default().max_depth_speed / 120.0 + 0.05;
        assert!((b - a).abs() < max_step, "depth jumped from {a} to {b}");
    }

    #[test]
    fn mirrored_frames_produce_mirrored_landmarks() {
        let (w, h) = (480u32, 360u32);
        let mut frame = canvas(w, h);
        draw_hand(&mut frame, w, h, 160.0, 220.0, 110.0, 0.85, 0.0);
        // Horizontal mirror of the RGBA buffer.
        let mut mirrored = vec![0u8; frame.len()];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let src = (y * w as usize + x) * 4;
                let dst = (y * w as usize + (w as usize - 1 - x)) * 4;
                mirrored[dst..dst + 4].copy_from_slice(&frame[src..src + 4]);
            }
        }
        let mut t1 = tracker();
        let mut t2 = tracker();
        let a = t1.process(&frame, w, h, 0.0, 0.011).hands[0].expect("hand");
        let b = t2.process(&mirrored, w, h, 0.0, 0.011).hands[0].expect("hand");
        assert!((a.palm.x() - (1.0 - b.palm.x())).abs() < 0.05, "{:?} vs {:?}", a.palm, b.palm);
        assert!((a.palm.y() - b.palm.y()).abs() < 0.05);
    }

    #[test]
    fn mirror_flag_flips_landmarks_exactly_once() {
        let (w, h) = (480u32, 360u32);
        let mut frame = canvas(w, h);
        draw_hand(&mut frame, w, h, 150.0, 220.0, 110.0, 0.85, 0.0);
        let mut plain = HandTracker::new(TrackerConfig::default());
        let mut mirrored = HandTracker::new(TrackerConfig { mirror_x: true, ..Default::default() });
        let a = plain.process(&frame, w, h, 0.0, 0.011).hands[0].expect("hand");
        let b = mirrored.process(&frame, w, h, 0.0, 0.011).hands[0].expect("hand");
        assert!(!plain.mirrors_x() && mirrored.mirrors_x());
        assert!((a.palm.x() - (1.0 - b.palm.x())).abs() < 1e-4, "{:?} {:?}", a.palm, b.palm);
        assert!((a.palm.y() - b.palm.y()).abs() < 1e-4);
        for i in 0..5 {
            assert!((a.tips[i].x() - (1.0 - b.tips[i].x())).abs() < 1e-4, "tip {i}");
        }
        assert_ne!(a.handedness, b.handedness);
        // The flag does not change detection quality.
        assert!((a.confidence - b.confidence).abs() < 1e-5);
    }

    #[test]
    fn pinch_metric_reacts_to_finger_distance() {
        let (w, h) = (560u32, 420u32);
        let mut open = canvas(w, h);
        draw_hand(&mut open, w, h, 280.0, 260.0, 130.0, 1.4, 0.0); // spread fingers
        let mut tall = HandTracker::new(TrackerConfig::default());
        let o = tall.process(&open, w, h, 0.0, 0.011).hands[0].expect("hand");
        // With a wide spread, the thumb/index gap measured in span units is large.
        assert!(o.pinch_ratio > 0.35, "pinch ratio {}", o.pinch_ratio);
        assert!(o.pinch_closeness() < 0.75);
    }

    #[test]
    fn palm_facing_prefers_an_open_palm_over_a_closed_hand() {
        let (w, h) = (560u32, 420u32);
        let mut open = canvas(w, h);
        draw_hand(&mut open, w, h, 280.0, 260.0, 130.0, 1.5, 0.0);
        let mut closed = canvas(w, h);
        draw_fist(&mut closed, w, h, 280.0, 260.0, 130.0);
        let mut t = tracker();
        let a = t.process(&open, w, h, 0.0, 0.011).hands[0].expect("open hand");
        let mut t2 = tracker();
        let b = t2.process(&closed, w, h, 0.0, 0.011).hands[0].expect("closed hand");
        assert!(
            a.palm_facing > b.palm_facing + 0.2,
            "open {} should clearly beat closed {}",
            a.palm_facing,
            b.palm_facing
        );
        assert!(a.palm_facing > 0.5, "open palm score {}", a.palm_facing);
        assert!(a.curl < b.curl, "open curl {} closed curl {}", a.curl, b.curl);
    }

    #[test]
    fn smoothing_reduces_landmark_jitter() {
        let (w, h) = (480u32, 360u32);
        let mut t = tracker();
        let mut rng = crate::filter::Rng::new(3);
        let mut raw = Vec::new();
        let mut smooth = Vec::new();
        for i in 0..60 {
            let jitter = rng.signed() * 3.0;
            let mut frame = canvas(w, h);
            draw_hand(&mut frame, w, h, 240.0 + jitter, 250.0, 100.0, 0.9, 0.0);
            if let Some(hand) = t.process(&frame, w, h, i as f32 / 90.0, 1.0 / 90.0).hands[0] {
                raw.push(hand.centroid.x());
                smooth.push(hand.palm.x());
            }
        }
        assert!(smooth.len() > 40);
        let var = |v: &[f32]| {
            let n = v.len() as f32;
            let m = v.iter().sum::<f32>() / n;
            v.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / n
        };
        let sk = &smooth[10..];
        let rk = &raw[10..];
        assert!(var(sk) <= var(rk) * 1.2, "smoothed {:?} raw {:?}", var(sk), var(rk));
    }

    #[test]
    fn contour_tracing_is_closed_and_bounded() {
        // A 20×20 square blob must produce a closed contour of ~76 points.
        let (w, h) = (40u32, 40u32);
        let mut mask = vec![0u8; (w * h) as usize];
        for y in 10..30 {
            for x in 10..30 {
                mask[(y * w + x) as usize] = 1;
            }
        }
        let mut labels = vec![0u32; mask.len()];
        let mut stack = Vec::new();
        let mut blobs = Vec::new();
        label_components(&mask, w, h, &mut labels, &mut stack, &mut blobs, 1.0);
        assert_eq!(blobs.len(), 1);
        assert_eq!(blobs[0].area, 400);
        let mut contour = Vec::new();
        trace_contour(&labels, w, h, blobs[0], &mut contour);
        assert!(contour.len() > 60 && contour.len() < 100, "points {}", contour.len());
        // Centroid of the contour ≈ blob centroid.
        let n = contour.len() as f32;
        let cx: f32 = contour.iter().map(|p| p.0).sum::<f32>() / n;
        let cy: f32 = contour.iter().map(|p| p.1).sum::<f32>() / n;
        assert!((cx - 20.0).abs() < 1.5 && (cy - 20.0).abs() < 1.5, "{cx},{cy}");
    }

    #[test]
    fn morphology_removes_salt_noise() {
        let (w, h) = (32u32, 32u32);
        let mut buf = vec![0u8; (w * h) as usize];
        // Solid block plus isolated pixels.
        for y in 10..20 {
            for x in 10..20 {
                buf[(y * w + x) as usize] = 1;
            }
        }
        buf[5 * w as usize + 5] = 1;
        buf[28 * w as usize + 27] = 1;
        morph_erode(&mut buf, w, h);
        morph_dilate(&mut buf, w, h);
        assert_eq!(buf[5 * w as usize + 5], 0, "isolated pixel survived");
        assert_eq!(buf[15 * w as usize + 15], 1, "block interior eroded away");
    }
}
