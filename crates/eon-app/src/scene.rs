//! Turns shell state into GPU instances.
//!
//! This is the *only* place that knows how the shell looks. It emits four
//! ordered lists — surfaces (world space), panel content, glyph quads and debug
//! lines — into pre-allocated `Vec`s that are cleared and refilled each frame,
//! so the render loop never allocates after warm-up.
//!
//! Everything inside a panel is laid out in **panel-local metres**:
//! `x` grows to the right, `y` grows upwards, the origin is the panel centre.
//! Text is placed by the same layout engine the shell uses for measurement
//! (`eon_core::font`), so labels and hit areas cannot drift apart.

use eon_core::font::{layout_text, PlacedGlyph, SdfAtlas};
use eon_core::geom::{CameraModel, Vec2, Vec3};
use eon_core::material::{dp_to_m, type_style, TypeRole, TypeStyle};
use eon_core::palette::{ColorRoles, Rgba8};
use eon_core::shell::{
    AppletData, AppletKind, Panel, RailItem, Series, Shell, StrokePoint, SynthData,
};

// ---------------------------------------------------------------------------
// GPU instance layouts (must match shaders/scene.wgsl)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SurfaceInstance {
    pub center: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub half: [f32; 2],
    pub radius: f32,
    pub fill: [f32; 4],
    pub outline: [f32; 4],
    /// x = outline width m, y = state layer, z = feather m, w = kind
    pub params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ContentInstance {
    pub center: [f32; 2],
    pub half: [f32; 2],
    pub radius: f32,
    pub rotation: f32,
    pub fill: [f32; 4],
    pub outline: [f32; 4],
    /// x = outline width, y = state layer, z = kind, w = feather/thickness
    pub params: [f32; 4],
    /// x,y = arc start/end angle (kind 3)
    pub arc: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct TextInstance {
    pub center: [f32; 2],
    pub half: [f32; 2],
    pub uv: [f32; 4],
    pub color: [f32; 4],
    /// x = edge softness, y = opacity
    pub params: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct LineVertex {
    pub pos: [f32; 3],
    pub color: [f32; 4],
}

/// One panel basis plus the ranges of content/text drawn with it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Batch {
    pub center: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub half: Vec2,
    pub scale: f32,
    pub opacity: f32,
    pub content: (u32, u32),
    pub text: (u32, u32),
}

pub const KIND_SURFACE: f32 = 0.0;
pub const KIND_SCRIM: f32 = 1.0;
pub const KIND_RING: f32 = 2.0;
pub const KIND_ARC: f32 = 3.0;

/// Everything to draw this frame.
pub struct DrawList {
    pub surfaces: Vec<SurfaceInstance>,
    /// Surfaces `0..scrim_count` are adaptive scrims (drawn without depth).
    pub scrim_count: u32,
    pub content: Vec<ContentInstance>,
    pub text: Vec<TextInstance>,
    pub lines: Vec<LineVertex>,
    pub batches: Vec<Batch>,
    scratch: Vec<PlacedGlyph>,
}

impl Default for DrawList {
    fn default() -> Self {
        Self::new()
    }
}

impl DrawList {
    pub fn new() -> Self {
        DrawList {
            surfaces: Vec::with_capacity(1024),
            scrim_count: 0,
            content: Vec::with_capacity(6144),
            text: Vec::with_capacity(12288),
            lines: Vec::with_capacity(8192),
            batches: Vec::with_capacity(48),
            scratch: Vec::with_capacity(256),
        }
    }

    pub fn clear(&mut self) {
        self.surfaces.clear();
        self.scrim_count = 0;
        self.content.clear();
        self.text.clear();
        self.lines.clear();
        self.batches.clear();
        self.scratch.clear();
    }

    /// Open a panel basis; returns its index for [`Writer`].
    pub fn begin_panel(&mut self, center: Vec3, right: Vec3, up: Vec3, half: Vec2) -> usize {
        self.batches.push(Batch {
            center,
            right,
            up,
            half,
            scale: 1.0,
            opacity: 1.0,
            content: (self.content.len() as u32, 0),
            text: (self.text.len() as u32, 0),
        });
        self.batches.len() - 1
    }

    pub fn close_panel(&mut self, index: usize) {
        let c_start = self.batches[index].content.0;
        let t_start = self.batches[index].text.0;
        self.batches[index].content.1 = self.content.len() as u32 - c_start;
        self.batches[index].text.1 = self.text.len() as u32 - t_start;
    }

    pub fn writer<'a>(&'a mut self, atlas: &'a SdfAtlas) -> Writer<'a> {
        Writer { list: self, atlas }
    }

    /// World-space surface (panels, scrims, launcher bloom discs).
    pub fn push_surface(&mut self, s: SurfaceInstance) {
        self.surfaces.push(s);
    }

    /// World-space line segment.
    pub fn push_line(&mut self, a: Vec3, b: Vec3, color: Rgba8, alpha: f32) {
        let c = lin(color, alpha);
        self.lines.push(LineVertex { pos: [a.x, a.y, a.z], color: c });
        self.lines.push(LineVertex { pos: [b.x, b.y, b.z], color: c });
    }
}

/// Linear-space colour with an extra alpha multiplier.
#[inline]
pub fn lin(c: Rgba8, alpha: f32) -> [f32; 4] {
    let [r, g, b, a] = c.to_linear();
    [r, g, b, a * alpha.clamp(0.0, 1.0)]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Align {
    Left,
    Center,
    Right,
}

/// Painter for one panel.
pub struct Writer<'a> {
    list: &'a mut DrawList,
    atlas: &'a SdfAtlas,
}

impl<'a> Writer<'a> {
    /// Filled rounded rectangle in panel-local metres.
    pub fn rect(&mut self, cx: f32, cy: f32, hw: f32, hh: f32, radius: f32, fill: Rgba8, alpha: f32) {
        if alpha <= 0.002 || hw <= 0.0 || hh <= 0.0 {
            return;
        }
        self.list.content.push(ContentInstance {
            center: [cx, cy],
            half: [hw, hh],
            radius,
            rotation: 0.0,
            fill: lin(fill, alpha),
            outline: [0.0; 4],
            params: [0.0, 0.0, KIND_SURFACE, 0.0],
            arc: [0.0; 2],
        });
    }

    /// Rounded rectangle with a hairline outline and an M3 state layer.
    pub fn surface(
        &mut self,
        cx: f32,
        cy: f32,
        hw: f32,
        hh: f32,
        radius: f32,
        fill: Rgba8,
        outline: Rgba8,
        outline_w: f32,
        state_layer: f32,
        alpha: f32,
    ) {
        if alpha <= 0.002 {
            return;
        }
        self.list.content.push(ContentInstance {
            center: [cx, cy],
            half: [hw.max(0.0), hh.max(0.0)],
            radius,
            rotation: 0.0,
            fill: lin(fill, alpha),
            outline: lin(outline, alpha),
            params: [outline_w, state_layer.clamp(0.0, 1.0), KIND_SURFACE, 0.0],
            arc: [0.0; 2],
        });
    }

    /// Thin line drawn as a rotated rectangle (crisp at any angle).
    pub fn segment(&mut self, a: Vec2, b: Vec2, thickness: f32, color: Rgba8, alpha: f32) {
        let d = Vec2::new(b.x - a.x, b.y - a.y);
        let len = d.length();
        if len < 1e-5 {
            return;
        }
        let mid = Vec2::new((a.x + b.x) * 0.5, (a.y + b.y) * 0.5);
        self.list.content.push(ContentInstance {
            center: [mid.x, mid.y],
            half: [len * 0.5, thickness * 0.5],
            radius: thickness * 0.5,
            rotation: d.y.atan2(d.x),
            fill: lin(color, alpha),
            outline: [0.0; 4],
            params: [0.0, 0.0, KIND_SURFACE, 0.0],
            arc: [0.0; 2],
        });
    }

    pub fn ring(&mut self, cx: f32, cy: f32, radius: f32, thickness: f32, color: Rgba8, alpha: f32) {
        self.list.content.push(ContentInstance {
            center: [cx, cy],
            half: [radius, radius],
            radius,
            rotation: 0.0,
            fill: lin(color, alpha),
            outline: [0.0; 4],
            params: [0.0, 0.0, KIND_RING, thickness],
            arc: [0.0; 2],
        });
    }

    pub fn arc(
        &mut self,
        cx: f32,
        cy: f32,
        radius: f32,
        start: f32,
        end: f32,
        thickness: f32,
        color: Rgba8,
        alpha: f32,
    ) {
        self.list.content.push(ContentInstance {
            center: [cx, cy],
            half: [radius, radius],
            radius,
            rotation: 0.0,
            fill: lin(color, alpha),
            outline: [0.0; 4],
            params: [0.0, 0.0, KIND_ARC, thickness],
            arc: [start, end],
        });
    }

    /// Lay out and emit one run of text. Returns its advance width in metres.
    ///
    /// `x`, `y` are panel-local metres; `y` is the **top** of the first line.
    #[allow(clippy::too_many_arguments)]
    pub fn text(
        &mut self,
        x: f32,
        y: f32,
        style: &TypeStyle,
        text: &str,
        color: Rgba8,
        align: Align,
        max_w_m: f32,
        alpha: f32,
    ) -> f32 {
        if alpha <= 0.004 || text.is_empty() {
            return 0.0;
        }
        let size_m = style.size_m().max(1e-5);
        let max_w_em = if max_w_m > 0.0 { max_w_m / size_m } else { 0.0 };
        let line_height_em = (style.line_height_dp / style.size_dp.max(1e-4)).max(0.9);

        let mut buf = std::mem::take(&mut self.list.scratch);
        let metrics = layout_text(text, style, max_w_em, &mut buf);
        let width_m = metrics.width_em * size_m;
        let origin_x = match align {
            Align::Left => x,
            Align::Center => x - width_m * 0.5,
            Align::Right => x - width_m,
        };

        let cell_em = self.atlas.cell_size_em();
        let pad_em = self.atlas.padding_em();
        let col = lin(color, alpha);

        for g in buf.iter() {
            let s = g.scale.clamp(0.4, 1.6);
            let cell = cell_em * s;
            let pad = pad_em * s;
            // Layout em space is y-down with the cap line at 0; the atlas cell
            // starts `pad` above the cap line and `pad` left of the origin.
            let top_em = g.line as f32 * line_height_em - pad;
            let left_em = g.x_em - pad;
            let cx_em = left_em + cell * 0.5;
            let cy_em = top_em + cell * 0.5;
            let cx = origin_x + cx_em * size_m;
            let cy = y - cy_em * size_m;
            let uv = self.atlas.uv_rect(g.ch);
            self.list.text.push(TextInstance {
                center: [cx, cy],
                half: [cell * 0.5 * size_m, cell * 0.5 * size_m],
                uv,
                color: col,
                params: [0.045, 1.0],
            });
        }
        self.list.scratch = buf;
        width_m
    }

    /// Convenience: text with a role looked up from the M3 type scale.
    #[allow(clippy::too_many_arguments)]
    pub fn label(
        &mut self,
        x: f32,
        y: f32,
        role: TypeRole,
        text: &str,
        color: Rgba8,
        align: Align,
        alpha: f32,
    ) -> f32 {
        let style = type_style(role);
        self.text(x, y, &style, text, color, align, 0.0, alpha)
    }
}

// ---------------------------------------------------------------------------
// Frame input
// ---------------------------------------------------------------------------

/// Plain numbers the scene needs; keeps `scene` independent of the capture and
/// tracking modules.
#[derive(Clone, Debug, Default)]
pub struct Telemetry {
    pub pipeline: String,
    pub format: String,
    pub resolution: (u32, u32),
    pub stride: u32,
    pub camera_fps: f32,
    pub frames_seen: u64,
    pub frames_dropped: u64,
    pub warmup: f32,
    pub mirror: bool,
    pub tracker_fps: f32,
    pub tracker_ms: f32,
    pub hands: u8,
    pub confidence: f32,
    pub depth_m: f32,
    pub latency_ms: f32,
    pub camera_name: String,
    pub audio: String,
    pub gpu: String,
    pub backend: String,
    pub surface_format: String,
    pub badge_headline: String,
    pub badge_detail: String,
    pub badge_severity: u8,
    pub badge_count: u8,
    pub frame_ms: f32,
    pub target_ms: f32,
    pub cpu: f32,
    pub mem: f32,
    pub mem_used_mb: f32,
    pub panels_open: u32,
    pub gestures: u32,
    pub status: String,
    pub debug: bool,
    pub version: String,
    pub issues: Vec<String>,
}

/// Adaptive scrim strength: brighter rooms need a stronger tonal wash for the
/// 3:1 interactive-contrast requirement. `luma` is the mean camera luma (0..1).
pub fn adaptive_scrim(luma: f32) -> f32 {
    let l = luma.clamp(0.0, 1.0);
    (0.10 + 0.46 * l * l).clamp(0.10, 0.56)
}

const HEADER_H: f32 = 56.0; // dp
const PAD: f32 = 20.0; // dp

/// Panel bodies are drawn this much *further* than their content, so that the
/// coplanar content quads always pass `depth <= panel` without z-fighting.
const PANEL_DEPTH_EPS: f32 = 0.0008;

/// Build the whole frame.
#[allow(clippy::too_many_arguments)]
pub fn build(
    list: &mut DrawList,
    shell: &Shell,
    roles: &ColorRoles,
    atlas: &SdfAtlas,
    camera: &CameraModel,
    hands: &[Option<eon_core::tracking::Hand>; 2],
    aspect: f32,
    scrim_alpha: f32,
    telemetry: &Telemetry,
    now_ms: f64,
) {
    list.clear();
    let scrim = roles.scrim;

    // ---- 1. adaptive scrims behind every floating surface ----------------
    let mut scrims = 0u32;
    for panel in shell.panels() {
        let t = panel.current_transform();
        let op = panel.opacity.value.clamp(0.0, 1.0);
        if op < 0.01 {
            continue;
        }
        let (right, up, _) = t.basis();
        let half = panel.half_extents();
        list.push_surface(SurfaceInstance {
            center: [t.center.v.x, t.center.v.y, t.center.v.z + 0.004],
            right: [right.x, right.y, right.z],
            up: [up.x, up.y, up.z],
            half: [half.x * 0.62, half.y * 0.62],
            radius: dp_to_m(28.0),
            fill: lin(scrim, scrim_alpha * op),
            outline: [0.0; 4],
            params: [0.0, 0.0, dp_to_m(26.0), KIND_SCRIM],
        });
        scrims += 1;
    }
    if shell.launcher.bloom.value > 0.02 {
        let p = launcher_origin(shell, camera);
        let r = dp_to_m(220.0) * shell.launcher.bloom.value;
        list.push_surface(SurfaceInstance {
            center: [p.x, p.y, p.z + 0.01],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            half: [r, r],
            radius: r,
            fill: lin(scrim, scrim_alpha * 0.9),
            outline: [0.0; 4],
            params: [0.0, 0.0, dp_to_m(40.0), KIND_SCRIM],
        });
        scrims += 1;
    }
    list.scrim_count = scrims;

    // ---- 2. nav rail ------------------------------------------------------
    {
        let (origin, hw, hh) = shell.rail_geometry();
        list.push_surface(SurfaceInstance {
            center: [origin.x, origin.y, origin.z - PANEL_DEPTH_EPS],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            half: [hw, hh],
            radius: dp_to_m(28.0),
            fill: lin(roles.surface_container_high, 0.98),
            outline: lin(roles.outline_variant, 0.55),
            params: [dp_to_m(1.0), 0.0, 0.0, KIND_SURFACE],
        });
        let b = list.begin_panel(origin, Vec3::X, Vec3::Y, Vec2::new(hw, hh));
        draw_rail(list, atlas, roles, shell, hw, hh);
        list.close_panel(b);
    }

    // ---- 3. settings sheet ----------------------------------------------
    if shell.sheet.slide.value > 0.01 {
        let (origin, hw, hh) = shell.sheet_geometry();
        let op = shell.sheet.slide.value.clamp(0.0, 1.0);
        list.push_surface(SurfaceInstance {
            center: [origin.x, origin.y, origin.z - PANEL_DEPTH_EPS],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            half: [hw, hh],
            radius: dp_to_m(28.0),
            fill: lin(roles.surface_container_highest, op),
            outline: lin(roles.outline_variant, 0.7 * op),
            params: [dp_to_m(1.0), 0.0, 0.0, KIND_SURFACE],
        });
        let b = list.begin_panel(origin, Vec3::X, Vec3::Y, Vec2::new(hw, hh));
        draw_sheet(list, atlas, roles, shell, hw, hh, op);
        list.close_panel(b);
    }

    // ---- 4. panels, back to front ---------------------------------------
    for id in shell.render_order() {
        let Some(panel) = shell.panel(id) else { continue };
        let op = panel.opacity.value.clamp(0.0, 1.0);
        if op < 0.01 {
            continue;
        }
        let t = panel.current_transform();
        let (right, up, _) = t.basis();
        let half = panel.half_extents();
        let (fill, outline) = Shell::panel_colors(roles, panel);
        let state_layer = panel
            .state
            .layer_opacity()
            .max(panel.drag_layer.value.clamp(0.0, 1.0) * 0.16);
        list.push_surface(SurfaceInstance {
            center: [t.center.v.x, t.center.v.y, t.center.v.z - PANEL_DEPTH_EPS],
            right: [right.x, right.y, right.z],
            up: [up.x, up.y, up.z],
            half: [half.x, half.y],
            radius: dp_to_m(28.0),
            fill: lin(fill, op),
            outline: lin(outline, 0.75 * op),
            params: [dp_to_m(1.0), state_layer, 0.0, KIND_SURFACE],
        });
        let b = list.begin_panel(t.center.v, right, up, half);
        if let Some(batch) = list.batches.get_mut(b) {
            batch.opacity = op;
        }
        draw_panel(list, atlas, roles, shell, panel, half, op, now_ms);
        list.close_panel(b);
    }

    // ---- 5. launcher bloom ----------------------------------------------
    if shell.launcher.bloom.value > 0.01 {
        let p = launcher_origin(shell, camera);
        let bloom = shell.launcher.bloom.value.clamp(0.0, 1.2);
        let half = Vec2::new(dp_to_m(230.0) * bloom, dp_to_m(230.0) * bloom);
        let b = list.begin_panel(p, Vec3::X, Vec3::Y, half);
        draw_launcher(list, atlas, roles, shell, bloom, now_ms);
        list.close_panel(b);
    }

    // ---- 6. gesture feedback rings (world space) -------------------------
    draw_feedback(list, roles, shell, camera);

    // ---- 7. HUD: badge, status line, key hints ---------------------------
    let hud_half = hud_half_extents(camera, aspect, HUD_DEPTH);
    let hud_center = Vec3::new(0.0, 0.0, -HUD_DEPTH);
    let b = list.begin_panel(hud_center, Vec3::X, Vec3::Y, hud_half);
    draw_hud(list, atlas, roles, hud_half, telemetry, now_ms);
    list.close_panel(b);

    // ---- 8. debug overlays (lines) ---------------------------------------
    if telemetry.debug {
        crate::overlay::build(&mut list.lines, hands, shell, camera, roles);
    }
}

/// Depth of the screen-anchored HUD plane (metres in front of the camera).
pub const HUD_DEPTH: f32 = 0.34;

/// Half extents of a plane that exactly fills the frustum at `depth`.
pub fn hud_half_extents(camera: &CameraModel, aspect: f32, depth: f32) -> Vec2 {
    let h = depth * camera.tan_half_fov_y();
    Vec2::new(h * aspect.max(0.1), h)
}

fn launcher_origin(shell: &Shell, camera: &CameraModel) -> Vec3 {
    let ray = camera.normalized_to_ray(shell.launcher.origin);
    let p = ray.at(0.62);
    Vec3::new(p.v.x, p.v.y, -0.62)
}

// ---------------------------------------------------------------------------
// Components
// ---------------------------------------------------------------------------

fn draw_rail(
    list: &mut DrawList,
    atlas: &SdfAtlas,
    roles: &ColorRoles,
    shell: &Shell,
    hw: f32,
    hh: f32,
) {
    let items = RailItem::ALL;
    let n = items.len() as f32;
    let pad = dp_to_m(8.0);
    let mut w = list.writer(atlas);
    // Header dot: the "eon" mark.
    w.rect(0.0, hh - pad - dp_to_m(10.0), dp_to_m(5.0), dp_to_m(5.0), dp_to_m(5.0), roles.primary, 1.0);

    let slot_h = (2.0 * hh - pad * 4.0) / n;
    for (i, item) in items.iter().enumerate() {
        let cy = hh - pad * 2.0 - dp_to_m(22.0) - slot_h * (i as f32 + 0.5);
        let selected = shell.rail_highlight % items.len() == i;
        let size = dp_to_m(17.0);
        if selected {
            w.surface(
                0.0,
                cy,
                hw - pad * 1.2,
                slot_h * 0.42,
                slot_h * 0.42,
                roles.secondary_container,
                roles.outline_variant,
                dp_to_m(0.6),
                0.0,
                1.0,
            );
        }
        let tint = if selected { roles.on_secondary_container } else { roles.on_surface_variant };
        icon(&mut w, *item, 0.0, cy, size, tint, if selected { 1.0 } else { 0.78 });
        w.label(
            0.0,
            cy - slot_h * 0.30,
            TypeRole::LabelSmall,
            short_label(*item),
            tint,
            Align::Center,
            if selected { 1.0 } else { 0.6 },
        );
    }
}

fn short_label(item: RailItem) -> &'static str {
    match item {
        RailItem::Launcher => "MENU",
        RailItem::Monitor => "SYS",
        RailItem::Inspector => "CAM",
        RailItem::Notes => "NOTE",
        RailItem::Synth => "SYN",
        RailItem::Debug => "DBG",
        RailItem::Settings => "SET",
        RailItem::Power => "EXIT",
    }
}

/// Geometric M3 icons, drawn with the same SDF primitives as everything else.
fn icon(w: &mut Writer<'_>, item: RailItem, cx: f32, cy: f32, s: f32, color: Rgba8, alpha: f32) {
    match item {
        RailItem::Launcher => {
            for (dx, dy) in [(-0.42, 0.42), (0.42, 0.42), (-0.42, -0.42), (0.42, -0.42)] {
                w.rect(cx + dx * s, cy + dy * s, s * 0.30, s * 0.30, s * 0.18, color, alpha);
            }
        }
        RailItem::Monitor => {
            w.rect(cx, cy, s * 0.62, s * 0.42, s * 0.18, color, alpha * 0.9);
            w.rect(cx, cy - s * 0.62, s * 0.34, s * 0.10, s * 0.08, color, alpha);
        }
        RailItem::Inspector => {
            w.ring(cx, cy, s * 0.48, s * 0.16, color, alpha);
            w.segment(
                Vec2::new(cx + s * 0.34, cy - s * 0.34),
                Vec2::new(cx + s * 0.66, cy - s * 0.66),
                s * 0.16,
                color,
                alpha,
            );
        }
        RailItem::Notes => {
            w.surface(cx, cy, s * 0.48, s * 0.60, s * 0.16, color, color, 0.0, 0.0, alpha * 0.22);
            for k in 0..3 {
                w.segment(
                    Vec2::new(cx - s * 0.28, cy + s * 0.30 - k as f32 * s * 0.30),
                    Vec2::new(cx + s * 0.28, cy + s * 0.30 - k as f32 * s * 0.30),
                    s * 0.09,
                    color,
                    alpha,
                );
            }
        }
        RailItem::Synth => {
            for r in 0..2 {
                for c in 0..2 {
                    w.rect(
                        cx + (c as f32 - 0.5) * s * 0.62,
                        cy + (r as f32 - 0.5) * s * 0.62,
                        s * 0.24,
                        s * 0.24,
                        s * 0.10,
                        color,
                        alpha,
                    );
                }
            }
        }
        RailItem::Debug => {
            w.rect(cx, cy, s * 0.62, s * 0.44, s * 0.22, color, alpha * 0.25);
            w.segment(Vec2::new(cx - s * 0.40, cy), Vec2::new(cx + s * 0.40, cy), s * 0.10, color, alpha);
            w.segment(Vec2::new(cx, cy - s * 0.30), Vec2::new(cx, cy + s * 0.30), s * 0.10, color, alpha);
        }
        RailItem::Settings => {
            w.ring(cx, cy, s * 0.52, s * 0.16, color, alpha);
            w.ring(cx, cy, s * 0.16, s * 0.16, color, alpha);
            for k in 0..4 {
                let a = k as f32 * 0.5 * std::f32::consts::PI;
                w.segment(
                    Vec2::new(cx + a.cos() * s * 0.56, cy + a.sin() * s * 0.56),
                    Vec2::new(cx + a.cos() * s * 0.78, cy + a.sin() * s * 0.78),
                    s * 0.12,
                    color,
                    alpha,
                );
            }
        }
        RailItem::Power => {
            w.ring(cx, cy - s * 0.08, s * 0.46, s * 0.15, color, alpha);
            w.rect(cx, cy + s * 0.10, s * 0.08, s * 0.34, s * 0.08, color, alpha);
        }
    }
}

fn draw_sheet(
    list: &mut DrawList,
    atlas: &SdfAtlas,
    roles: &ColorRoles,
    shell: &Shell,
    hw: f32,
    hh: f32,
    op: f32,
) {
    let mut w = list.writer(atlas);
    let pad = dp_to_m(PAD);
    // Handle
    w.rect(0.0, hh - dp_to_m(14.0), dp_to_m(32.0), dp_to_m(2.5), dp_to_m(2.5), roles.outline, 0.7 * op);
    w.label(-hw + pad, hh - dp_to_m(52.0), TypeRole::TitleMedium, "SETTINGS", roles.on_surface, Align::Left, op);
    w.label(
        -hw + pad,
        hh - dp_to_m(78.0),
        TypeRole::BodySmall,
        "GESTURES ONLY — NO MOUSE, NO KEYBOARD",
        roles.on_surface_variant,
        Align::Left,
        op * 0.9,
    );

    let rows: [(&str, String); 4] = [
        ("MIRROR FEED", if shell.sheet.mirror { "ON".into() } else { "OFF".into() }),
        (
            "GESTURE GAIN",
            format!("{:.2}x", shell.sheet.sensitivity),
        ),
        ("PALETTE PIN", String::from(if shell.sheet.pin_palette { "PINNED" } else { "LIVE" })),
        ("SCHEME", "MATERIAL YOU".into()),
    ];
    let row_h = dp_to_m(40.0);
    let top = hh - dp_to_m(104.0);
    for (i, (label, value)) in rows.iter().enumerate() {
        let cy = top - row_h * (i as f32 + 0.5);
        let selected = shell.sheet.selected_row == i;
        w.surface(
            0.0,
            cy,
            hw - pad * 0.6,
            row_h * 0.44,
            dp_to_m(12.0),
            if selected { roles.surface_container_high } else { roles.surface_container },
            roles.outline_variant,
            dp_to_m(0.5),
            0.0,
            op,
        );
        w.label(
            -hw + pad * 1.4,
            cy + dp_to_m(7.0),
            TypeRole::LabelLarge,
            label,
            roles.on_surface,
            Align::Left,
            op,
        );
        let chip_w = dp_to_m(64.0);
        let chip_fill = match i {
            0 => {
                if shell.sheet.mirror {
                    roles.tertiary_container
                } else {
                    roles.surface_container_highest
                }
            }
            2 => {
                if shell.sheet.pin_palette {
                    roles.primary_container
                } else {
                    roles.surface_container_highest
                }
            }
            _ => roles.surface_container_highest,
        };
        w.surface(
            hw - pad * 1.4 - chip_w * 0.5,
            cy,
            chip_w * 0.5,
            dp_to_m(14.0),
            dp_to_m(14.0),
            chip_fill,
            roles.outline_variant,
            dp_to_m(0.5),
            0.0,
            op,
        );
        w.label(
            hw - pad * 1.4 - chip_w * 0.5,
            cy + dp_to_m(5.0),
            TypeRole::LabelMedium,
            value,
            roles.on_surface,
            Align::Center,
            op,
        );
        if i == 1 {
            // Sensitivity bar.
            let bar_w = chip_w;
            let x0 = hw - pad * 1.4 - bar_w;
            let frac = ((shell.sheet.sensitivity - 0.5) / 1.5).clamp(0.0, 1.0);
            w.rect(x0 + bar_w * 0.5, cy - dp_to_m(10.0), bar_w * 0.5, dp_to_m(1.5), dp_to_m(1.5), roles.outline_variant, 0.5 * op);
            w.rect(x0 + bar_w * frac, cy - dp_to_m(10.0), dp_to_m(2.5), dp_to_m(2.5), dp_to_m(2.5), roles.primary, op);
        }
    }

    w.label(
        -hw + pad,
        -hh + dp_to_m(18.0),
        TypeRole::LabelSmall,
        "PINCH A ROW TO TOGGLE · TWO-HAND ROTATE TO ADJUST",
        roles.on_surface_variant,
        Align::Left,
        op * 0.85,
    );
}

fn draw_panel(
    list: &mut DrawList,
    atlas: &SdfAtlas,
    roles: &ColorRoles,
    shell: &Shell,
    panel: &Panel,
    half: Vec2,
    op: f32,
    now_ms: f64,
) {
    let pad = dp_to_m(PAD);
    let header_h = dp_to_m(HEADER_H);
    let inner_w = half.x * 2.0 - pad * 2.0;
    let top = half.y - pad * 0.6;
    let locked = shell.feedback.ray_locked
        && shell.active_hit.map(|(id, _)| id) == Some(panel.id);

    {
        let mut w = list.writer(atlas);
        // Focus underline: a 2 dp primary bar along the top edge of a focused panel.
        if panel.focused {
            w.rect(0.0, half.y - dp_to_m(2.0), half.x * 0.32, dp_to_m(2.0), dp_to_m(2.0), roles.primary, op * 0.9);
        }
        w.label(-half.x + pad, top - dp_to_m(26.0), TypeRole::TitleMedium, panel.applet.title(), roles.on_surface, Align::Left, op);
        w.label(
            -half.x + pad,
            top - dp_to_m(46.0),
            TypeRole::LabelSmall,
            panel.applet.subtitle(),
            roles.on_surface_variant,
            Align::Left,
            op * 0.85,
        );

        // Close pill, top right — hit-tested by the shell at the same rectangle.
        let close_half = dp_to_m(20.0);
        let cx = half.x - pad * 0.7 - close_half;
        let cy = top - dp_to_m(26.0);
        w.surface(
            cx,
            cy,
            close_half,
            close_half,
            close_half,
            if locked { roles.error_container } else { roles.surface_container_highest },
            roles.outline_variant,
            dp_to_m(0.6),
            0.0,
            op,
        );
        let arm = close_half * 0.42;
        w.segment(Vec2::new(cx - arm, cy - arm), Vec2::new(cx + arm, cy + arm), dp_to_m(1.6), roles.on_surface, op);
        w.segment(Vec2::new(cx - arm, cy + arm), Vec2::new(cx + arm, cy - arm), dp_to_m(1.6), roles.on_surface, op);

        // Hairline divider under the header.
        let div_y = half.y - header_h - dp_to_m(4.0);
        w.rect(0.0, div_y, half.x - pad * 0.6, dp_to_m(0.5), dp_to_m(0.5), roles.outline_variant, op * 0.7);
    }

    // Parallax: content slides a little against the gesture scroll. Clamped so
    // text never leaves the panel body (there is no scissor for a 3D quad).
    let parallax = (panel.scroll * 0.35).clamp(-dp_to_m(18.0), dp_to_m(18.0));
    let content_top = half.y - header_h - dp_to_m(12.0) + parallax;
    let content_bottom = -half.y + pad + parallax;
    match &panel.data {
        AppletData::Monitor(m) => {
            let mut w = list.writer(atlas);
            let rows = [
                ("FRAME", format!("{:.2} ms", m.frame_ms_now), m.frame_ms_now / 16.6),
                ("CPU", format!("{:.0} %", m.cpu_now), m.cpu_now / 100.0),
                ("MEM", format!("{:.0} %", m.mem_now), m.mem_now / 100.0),
            ];
            let row_h = (content_top - content_bottom) / 3.0;
            for (i, (name, value, frac)) in rows.iter().enumerate() {
                let cy = content_top - row_h * (i as f32 + 0.5);
                w.label(-half.x + pad, cy + dp_to_m(2.0), TypeRole::LabelMedium, name, roles.on_surface_variant, Align::Left, op);
                w.label(half.x - pad, cy + dp_to_m(2.0), TypeRole::LabelLarge, value, roles.on_surface, Align::Right, op * frac.max(0.35));
                let series = match i {
                    0 => Series::FrameMs,
                    1 => Series::Cpu,
                    _ => Series::Mem,
                };
                sparkline(&mut w, m, series, -half.x + pad, cy - dp_to_m(26.0), inner_w, dp_to_m(14.0), roles.primary, op);
            }
        }
        AppletData::Inspector(d) => {
            let mut w = list.writer(atlas);
            let rows: [(&str, String); 6] = [
                ("PIPELINE", d.pipeline_label.clone()),
                ("FORMAT", format!("{} {}x{}", d.format_label, d.resolution.0, d.resolution.1)),
                ("STRIDE", format!("{} B", d.stride)),
                ("CAPTURE", format!("{:.1} fps", d.fps)),
                ("WARM-UP", format!("{:.0} %", d.warmup * 100.0)),
                ("MIRROR", if d.mirror { "ON".into() } else { "OFF".into() }),
            ];
            let row_h = (content_top - content_bottom) / 7.0;
            for (i, (k, v)) in rows.iter().enumerate() {
                let cy = content_top - row_h * (i as f32 + 0.5);
                w.label(-half.x + pad, cy, TypeRole::LabelSmall, k, roles.on_surface_variant, Align::Left, op * 0.9);
                w.label(half.x - pad, cy, TypeRole::LabelLarge, v, roles.on_surface, Align::Right, op);
            }
            let cy = content_top - row_h * 6.5;
            w.label(-half.x + pad, cy, TypeRole::LabelSmall, "TRACKING", roles.on_surface_variant, Align::Left, op * 0.9);
            w.label(
                half.x - pad,
                cy,
                TypeRole::LabelLarge,
                &format!("{}H {:.0}%", d.hands, d.tracker_confidence * 100.0),
                roles.on_surface,
                Align::Right,
                op,
            );
        }
        AppletData::Notes(n) => {
            let mut w = list.writer(atlas);
            w.label(
                -half.x + pad,
                content_top - dp_to_m(10.0),
                TypeRole::LabelSmall,
                "PINCH + DRAG TO INK",
                roles.on_surface_variant,
                Align::Left,
                op * 0.8,
            );
            let ink = [
                roles.primary,
                roles.tertiary,
                roles.secondary,
            ];
            for (si, stroke) in n.strokes.iter().enumerate() {
                let color = ink[si % ink.len()];
                for pair in stroke.windows(2) {
                    let a: StrokePoint = pair[0];
                    let c: StrokePoint = pair[1];
                    w.segment(a.p, c.p, dp_to_m(4.5), color, op * 0.95);
                }
                if let Some(last) = stroke.last() {
                    w.rect(last.p.x, last.p.y, dp_to_m(2.4), dp_to_m(2.4), dp_to_m(2.4), color, op);
                }
            }
            if n.strokes.is_empty() {
                w.label(
                    0.0,
                    -dp_to_m(6.0),
                    TypeRole::BodyMedium,
                    "DRAW IN THE AIR NEAR THIS PANEL",
                    roles.on_surface_variant,
                    Align::Center,
                    op * 0.7,
                );
            }
            // Colour chips
            for k in 0..3 {
                let cx = half.x - pad - dp_to_m(10.0) - k as f32 * dp_to_m(22.0);
                let active = n.color_index as usize % 3 == k;
                w.rect(cx, -half.y + pad + dp_to_m(4.0), dp_to_m(7.0), dp_to_m(7.0), dp_to_m(7.0), ink[k], if active { op } else { op * 0.35 });
            }
        }
        AppletData::Synth(s) => {
            let mut w = list.writer(atlas);
            draw_synth(&mut w, s, half, content_top, content_bottom, pad, roles, op, now_ms);
        }
    }
}

fn draw_synth(
    w: &mut Writer<'_>,
    s: &SynthData,
    half: Vec2,
    top: f32,
    bottom: f32,
    pad: f32,
    roles: &ColorRoles,
    op: f32,
    now_ms: f64,
) {
    let grid_h = (top - bottom) - dp_to_m(26.0);
    let cell_w = (half.x * 2.0 - pad * 2.0) / SynthData::PAD_COLS as f32;
    let cell_h = grid_h / SynthData::PAD_ROWS as f32;
    for row in 0..SynthData::PAD_ROWS {
        for col in 0..SynthData::PAD_COLS {
            let pad_idx = row * SynthData::PAD_COLS + col;
            let cx = -half.x + pad + cell_w * (col as f32 + 0.5);
            let cy = top - dp_to_m(20.0) - cell_h * (row as f32 + 0.5);
            let hits = s.hits[pad_idx].min(9) as f32 / 9.0;
            // Pads flash for 180 ms after a hit, driven by the shell clock.
            let age = now_ms - s.last_pad_ms;
            let active = s.last_pad as usize == pad_idx && age >= 0.0 && age < 180.0;
            let fill = if active {
                roles.primary
            } else if hits > 0.05 {
                roles.primary_container.over(roles.surface_container_highest, 1.0 - hits * 0.7)
            } else {
                roles.surface_container_highest
            };
            w.surface(
                cx,
                cy,
                cell_w * 0.42,
                cell_h * 0.40,
                dp_to_m(14.0),
                fill,
                roles.outline_variant,
                dp_to_m(0.5),
                if active { 0.18 } else { 0.0 },
                op,
            );
            let note = ["C", "D", "E", "G"][row % 4];
            w.label(cx, cy + dp_to_m(2.0), TypeRole::LabelMedium, note, if active { roles.on_primary } else { roles.on_surface }, Align::Center, op);
        }
    }
    w.label(
        0.0,
        bottom + dp_to_m(4.0),
        TypeRole::LabelSmall,
        &format!("ROOT {:.0} HZ · CUTOFF {:.0}%", s.root_hz, s.cutoff * 100.0),
        roles.on_surface_variant,
        Align::Center,
        op * 0.8,
    );
}

fn sparkline(
    w: &mut Writer<'_>,
    m: &eon_core::shell::MonitorData,
    series: Series,
    x0: f32,
    y: f32,
    width: f32,
    height: f32,
    color: Rgba8,
    op: f32,
) {
    let mut samples = [0.0f32; 64];
    let mut n = 0usize;
    for v in m.series(series) {
        if n == samples.len() {
            break;
        }
        samples[n] = v;
        n += 1;
    }
    if n == 0 {
        return;
    }
    let samples = &samples[..n];
    let bar_w = width / n as f32;
    let scale = match series {
        Series::FrameMs => 33.3,
        _ => 100.0,
    };
    // Baseline
    w.rect(x0 + width * 0.5, y, width * 0.5, dp_to_m(0.4), dp_to_m(0.4), color, op * 0.18);
    for (i, v) in samples.iter().enumerate() {
        let frac = (v / scale).clamp(0.0, 1.0);
        if frac <= 0.001 {
            continue;
        }
        let h = height * frac;
        let cx = x0 + bar_w * (i as f32 + 0.5);
        w.rect(cx, y + h * 0.5, bar_w * 0.32, h * 0.5, bar_w * 0.30, color, op * 0.55);
    }
}

fn draw_launcher(
    list: &mut DrawList,
    atlas: &SdfAtlas,
    roles: &ColorRoles,
    shell: &Shell,
    bloom: f32,
    now_ms: f64,
) {
    let items = shell.launcher.items;
    let n = items.len();
    let mut w = list.writer(atlas);
    let radius = dp_to_m(150.0) * bloom;
    let item_r = dp_to_m(34.0) * bloom.max(0.35);

    // Dwell arc around the launcher origin: pinch + hold progress.
    let progress = shell.feedback.launcher_progress.clamp(0.0, 1.0);
    if progress > 0.001 {
        let start = -std::f32::consts::FRAC_PI_2;
        w.arc(
            0.0,
            0.0,
            dp_to_m(64.0) * bloom.max(0.4),
            start,
            start + progress * std::f32::consts::TAU,
            dp_to_m(4.0),
            roles.primary,
            1.0,
        );
    }

    for (i, kind) in items.iter().enumerate() {
        let a = -std::f32::consts::FRAC_PI_2
            + (i as f32 / n as f32) * std::f32::consts::TAU
            + now_ms as f32 * 0.0;
        let cx = a.cos() * radius;
        let cy = a.sin() * radius;
        let selected = shell.launcher.highlight % n == i;
        w.surface(
            cx,
            cy,
            item_r,
            item_r,
            item_r,
            if selected { roles.primary } else { roles.surface_container_highest },
            roles.outline_variant,
            dp_to_m(0.8),
            if selected { 0.12 } else { 0.0 },
            bloom.clamp(0.0, 1.0),
        );
        // Applet glyph (2x2 dots / bars differentiate the four applets).
        let tint = if selected { roles.on_primary } else { roles.on_surface };
        match kind {
            AppletKind::SystemMonitor => {
                for k in 0..3 {
                    let h = item_r * (0.20 + 0.14 * k as f32);
                    w.rect(
                        cx + (k as f32 - 1.0) * item_r * 0.32,
                        cy - item_r * 0.1 + h * 0.5,
                        item_r * 0.09,
                        h,
                        item_r * 0.09,
                        tint,
                        0.95,
                    );
                }
            }
            AppletKind::CameraInspector => {
                w.ring(cx, cy, item_r * 0.42, item_r * 0.13, tint, 0.95);
                w.rect(cx, cy, item_r * 0.12, item_r * 0.12, item_r * 0.12, tint, 0.95);
            }
            AppletKind::Notes => {
                w.segment(
                    Vec2::new(cx - item_r * 0.34, cy - item_r * 0.28),
                    Vec2::new(cx + item_r * 0.30, cy + item_r * 0.30),
                    item_r * 0.14,
                    tint,
                    0.95,
                );
            }
            AppletKind::SynthPad => {
                for c in 0..2 {
                    w.rect(
                        cx + (c as f32 - 0.5) * item_r * 0.44,
                        cy,
                        item_r * 0.16,
                        item_r * 0.34,
                        item_r * 0.10,
                        tint,
                        0.95,
                    );
                }
            }
        }
        w.label(
            cx,
            cy - item_r - dp_to_m(13.0),
            TypeRole::LabelSmall,
            kind.title(),
            if selected { roles.primary } else { roles.on_surface_variant },
            Align::Center,
            bloom.clamp(0.0, 1.0),
        );
    }
}

fn draw_feedback(list: &mut DrawList, roles: &ColorRoles, shell: &Shell, camera: &CameraModel) {
    let f = shell.feedback;
    let Some(cursor) = shell.cursor_world else { return };
    let c = cursor.v;
    // Rings face the camera (identity basis) at the cursor depth.
    let ring = |list: &mut DrawList, radius: f32, thickness: f32, color: Rgba8, alpha: f32| {
        list.push_surface(SurfaceInstance {
            center: [c.x, c.y, c.z + 0.002],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            half: [radius, radius],
            radius,
            fill: lin(color, alpha),
            outline: [0.0; 4],
            params: [0.0, 0.0, thickness, KIND_RING],
        });
    };

    // Pinch proximity ring (pre-commit feedback).
    if f.pinch_proximity > 0.01 {
        let r = dp_to_m(14.0) * (0.6 + 0.4 * f.pinch_proximity);
        ring(list, r, dp_to_m(2.2), roles.primary, 0.35 + 0.65 * f.pinch_proximity);
    }
    // Ray lock: a crisp outer ring on the hit target.
    if f.ray_locked {
        ring(list, dp_to_m(22.0), dp_to_m(1.6), roles.tertiary, 0.9);
    }
    // Dwell arc: hold progress around the pinch point.
    if f.dwell > 0.001 {
        let r = dp_to_m(20.0);
        let start = -std::f32::consts::FRAC_PI_2;
        list.push_surface(SurfaceInstance {
            center: [c.x, c.y, c.z + 0.002],
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            half: [r, r],
            radius: r,
            fill: lin(roles.primary, 0.95),
            outline: [0.0; 4],
            params: [start, start + f.dwell.clamp(0.0, 1.0) * std::f32::consts::TAU, dp_to_m(2.6), KIND_ARC],
        });
    }
    // Grab strength: a soft disc that brightens as the fist closes.
    if f.grab > 0.02 {
        let r = dp_to_m(10.0) + dp_to_m(9.0) * f.grab;
        ring(list, r, dp_to_m(2.0), roles.secondary, 0.5 + 0.5 * f.grab);
    }
    // Two-hand gestures: rotation tick + scale indicator near the cursor.
    if f.rotation_deg.abs() > 1.0 || (f.scale - 1.0).abs() > 0.02 {
        let angle = f.rotation_deg.to_radians();
        let len = dp_to_m(26.0);
        let a = Vec3::new(c.x, c.y, c.z);
        list.push_line(a, Vec3::new(a.x + angle.cos() * len, a.y + angle.sin() * len, a.z), roles.tertiary, 0.9);
        list.push_line(
            Vec3::new(a.x - angle.sin() * len * 0.2, a.y + angle.cos() * len * 0.2, a.z),
            Vec3::new(a.x + angle.sin() * len * 0.2, a.y - angle.cos() * len * 0.2, a.z),
            roles.outline,
            0.7,
        );
    }
    let _ = camera;
}

fn draw_hud(
    list: &mut DrawList,
    atlas: &SdfAtlas,
    roles: &ColorRoles,
    half: Vec2,
    t: &Telemetry,
    now_ms: f64,
) {
    let mut w = list.writer(atlas);
    let pad = dp_to_m(16.0);
    let x0 = -half.x + pad;
    let y0 = half.y - pad;

    // ---- status badge ----------------------------------------------------
    let sev_color = match t.badge_severity {
        0 => roles.tertiary,
        1 => roles.secondary,
        _ => roles.error,
    };
    let badge_w = dp_to_m(150.0);
    let badge_h = dp_to_m(26.0);
    w.surface(
        x0 + badge_w * 0.5,
        y0 - badge_h * 0.5,
        badge_w * 0.5,
        badge_h * 0.5,
        badge_h * 0.5,
        roles.surface_container_highest,
        roles.outline_variant,
        dp_to_m(0.6),
        0.0,
        0.92,
    );
    let pulse = if t.badge_severity > 0 {
        (0.55 + 0.45 * (now_ms as f32 / 260.0).sin().abs()).clamp(0.0, 1.0)
    } else {
        1.0
    };
    w.rect(
        x0 + dp_to_m(11.0),
        y0 - badge_h * 0.5,
        dp_to_m(4.0),
        dp_to_m(4.0),
        dp_to_m(4.0),
        sev_color,
        pulse,
    );
    w.label(
        x0 + dp_to_m(22.0),
        y0 - badge_h * 0.5 + dp_to_m(5.0),
        TypeRole::LabelMedium,
        &t.badge_headline,
        roles.on_surface,
        Align::Left,
        1.0,
    );
    w.label(
        x0 + badge_w + dp_to_m(8.0),
        y0 - badge_h * 0.5 + dp_to_m(5.5),
        TypeRole::LabelSmall,
        &t.badge_detail,
        roles.on_surface_variant,
        Align::Left,
        0.9,
    );

    // ---- pipeline + telemetry line ---------------------------------------
    let line_y = y0 - badge_h - dp_to_m(6.0);
    w.label(
        x0,
        line_y - dp_to_m(8.0),
        TypeRole::BodySmall,
        &format!(
            "{} · {} · {:.0} FPS · {:.1} MS · {}H {:.0}% · DROP {}",
            t.pipeline,
            t.format,
            t.camera_fps,
            t.frame_ms,
            t.hands,
            t.confidence * 100.0,
            t.frames_dropped
        ),
        roles.on_surface_variant,
        Align::Left,
        0.9,
    );
    w.label(
        x0,
        line_y - dp_to_m(26.0),
        TypeRole::BodySmall,
        &format!(
            "MIRROR {} · {}x{} STRIDE {} · LAT {:.0} MS · CPU {:.0}% MEM {:.1}G · AUDIO {}",
            if t.mirror { "ON" } else { "OFF" },
            t.resolution.0,
            t.resolution.1,
            t.stride,
            t.latency_ms,
            t.cpu,
            t.mem_used_mb as f64 / 1024.0,
            t.audio
        ),
        roles.on_surface_variant,
        Align::Left,
        0.75,
    );

    // ---- gesture hint (bottom left) --------------------------------------
    w.label(
        x0,
        -half.y + pad + dp_to_m(4.0),
        TypeRole::LabelSmall,
        "PINCH + HOLD 0.45 S WITH PALM TOWARD CAMERA TO OPEN THE LAUNCHER",
        roles.on_surface_variant,
        Align::Left,
        0.8,
    );

    // ---- transient status (bottom centre) --------------------------------
    if !t.status.is_empty() {
        let w_m = dp_to_m(320.0);
        w.surface(
            0.0,
            -half.y + pad + dp_to_m(30.0),
            w_m * 0.5,
            dp_to_m(13.0),
            dp_to_m(13.0),
            roles.inverse_surface,
            roles.outline_variant,
            dp_to_m(0.5),
            0.0,
            0.95,
        );
        w.label(
            0.0,
            -half.y + pad + dp_to_m(30.0) + dp_to_m(4.5),
            TypeRole::LabelMedium,
            &t.status,
            roles.inverse_on_surface,
            Align::Center,
            1.0,
        );
    }

    // ---- counters (top right) --------------------------------------------
    w.label(
        half.x - pad,
        y0 - dp_to_m(10.0),
        TypeRole::LabelSmall,
        &format!("P{} G{} · {}", t.panels_open, t.gestures, t.version),
        roles.on_surface_variant,
        Align::Right,
        0.7,
    );
    if !t.issues.is_empty() {
        w.label(
            half.x - pad,
            y0 - dp_to_m(28.0),
            TypeRole::LabelSmall,
            &format!("CFG: {}", t.issues.join("; ")),
            roles.error,
            Align::Right,
            0.8,
        );
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instance_layouts_match_the_shader() {
        // These numbers are the contract with `shaders/scene.wgsl`; if a field is
        // added the shader *must* change in the same commit.
        assert_eq!(core::mem::size_of::<SurfaceInstance>(), 96);
        assert_eq!(core::mem::size_of::<ContentInstance>(), 80);
        assert_eq!(core::mem::size_of::<TextInstance>(), 56);
        assert_eq!(core::mem::size_of::<LineVertex>(), 28);
        // Every struct is plain `f32` fields with no padding: upload as bytes.
        assert_eq!(core::mem::size_of::<SurfaceInstance>() % 4, 0);
        assert_eq!(crate::bytes::as_bytes(&[SurfaceInstance::default()]).len(), 96);
    }

    #[test]
    fn scrim_strengthens_with_a_brighter_room() {
        let dark = adaptive_scrim(0.0);
        let mid = adaptive_scrim(0.5);
        let bright = adaptive_scrim(1.0);
        assert!(dark < mid && mid < bright);
        // Always present enough to lift a panel off the video, never opaque.
        assert!(dark >= 0.10 && bright <= 0.56);
    }

    #[test]
    fn hud_plane_fills_the_frustum_exactly() {
        let cam = CameraModel::new(1280, 720, eon_core::geom::MirrorPolicy::Off);
        let aspect = 1280.0 / 720.0;
        let half = hud_half_extents(&cam, aspect, HUD_DEPTH);
        // The top edge of the plane must sit exactly on the frustum edge.
        let expected = HUD_DEPTH * cam.tan_half_fov_y();
        assert!((half.y - expected).abs() < 1e-5);
        assert!((half.x / half.y - aspect).abs() < 1e-5);
    }

    #[test]
    fn text_emits_one_quad_per_glyph_and_respects_alignment() {
        let atlas = SdfAtlas::build(eon_core::font::AtlasConfig { cell_px: 16, cols: 8, ppem: 12.0, weight: eon_core::material::Weight::Regular, spread_px: 3.0 });
        let mut list = DrawList::new();
        let b = list.begin_panel(Vec3::ZERO, Vec3::X, Vec3::Y, Vec2::new(0.2, 0.1));
        let style = type_style(TypeRole::LabelMedium);
        let roles = eon_core::palette::scheme_from_seed(Rgba8::rgb(120, 100, 240), eon_core::palette::Brightness::Dark).roles;
        {
            let mut w = list.writer(&atlas);
            let width = w.text(0.0, 0.0, &style, "AB1", roles.on_surface, Align::Left, 0.0, 1.0);
            assert!(width > 0.0);
        }
        list.close_panel(b);
        assert_eq!(list.text.len(), 3, "one quad per glyph");
        assert_eq!(list.batches[b].text.1, 3);
        // Every glyph quad is inside the panel's text range and non-degenerate.
        for t in &list.text {
            assert!(t.half[0] > 0.0 && t.half[1] > 0.0);
            assert!(t.uv[0] >= 0.0 && t.uv[2] <= 1.0);
        }
    }

    #[test]
    fn content_ranges_are_contiguous_per_panel() {
        let atlas = SdfAtlas::build(eon_core::font::AtlasConfig { cell_px: 8, cols: 8, ppem: 8.0, weight: eon_core::material::Weight::Regular, spread_px: 2.0 });
        let mut list = DrawList::new();
        let roles = eon_core::palette::scheme_from_seed(Rgba8::rgb(10, 200, 120), eon_core::palette::Brightness::Dark).roles;
        for i in 0..2 {
            let b = list.begin_panel(Vec3::new(0.0, 0.0, -0.5 - i as f32), Vec3::X, Vec3::Y, Vec2::splat(0.2));
            {
                let mut w = list.writer(&atlas);
                w.rect(0.0, 0.0, 0.05, 0.05, 0.01, roles.primary, 1.0);
                w.rect(0.0, 0.1, 0.05, 0.05, 0.01, roles.primary, 1.0);
            }
            list.close_panel(b);
        }
        assert_eq!(list.batches.len(), 2);
        assert_eq!(list.batches[0].content, (0, 2));
        assert_eq!(list.batches[1].content, (2, 2));
        assert_eq!(list.content.len(), 4);
    }
}
