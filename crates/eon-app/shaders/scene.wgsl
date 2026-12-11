//! Eon OS Spatial Shell — scene shaders.
//!
//! Contract with the Rust side (see `src/gpu.rs`):
//!
//! * `group(0) binding(0)` — `FrameU` uniform, 112 bytes, shared by every pass.
//! * `group(0) binding(1)` — camera passthrough texture (`rgba8unorm-srgb`).
//! * `group(0) binding(2)` — camera sampler (linear, clamp).
//! * `group(0) binding(3)` — glyph SDF atlas (`r8unorm`).
//! * `group(0) binding(4)` — atlas sampler (linear, clamp).
//! * `group(1) binding(0)` — `PanelU` uniform, dynamic offset, stride 256.
//!
//! Two quad entry points share one SDF shading path:
//!   * `vs_surface` / `fs_surface` — instances placed in **world space**
//!     (panel fills, adaptive scrim halos, launcher bloom discs).
//!   * `vs_content` / `fs_content` — instances placed in **panel-local
//!     metres**, transformed by the current `PanelU` basis. Everything *inside*
//!     a panel (pills, chips, sliders, sparklines, synth pads, gesture rings)
//!     is drawn this way, so panel layout code never has to think in 3D.
//!
//! Shapes are signed distance fields, matching `eon_core::material`
//! (`sd_rounded_box`, `sd_ring`, `sd_arc`) so hit-testing and pixels agree.

struct FrameU {
    view_proj: mat4x4<f32>,
    // x,y = target size in px, z = time seconds, w = mirror (0 or 1)
    resolution: vec4<f32>,
    // x,y = passthrough NDC scale, z,w = reserved
    letterbox: vec4<f32>,
    // x = camera aspect, y = dpi scale, z = debug overlays on, w = reserved
    misc: vec4<f32>,
};

struct PanelU {
    // xyz = world centre, w = scale
    center: vec4<f32>,
    // xyz = right basis vector, w = unused
    right: vec4<f32>,
    // xyz = up basis vector, w = unused
    up: vec4<f32>,
    // xy = half extents in metres, z = opacity, w = unused
    size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: FrameU;
@group(0) @binding(1) var camera_tex: texture_2d<f32>;
@group(0) @binding(2) var camera_samp: sampler;
@group(0) @binding(3) var atlas_tex: texture_2d<f32>;
@group(0) @binding(4) var atlas_samp: sampler;
@group(1) @binding(0) var<uniform> panel: PanelU;

// ---------------------------------------------------------------------------
// SDF helpers
// ---------------------------------------------------------------------------

fn sd_round_box(p: vec2<f32>, half: vec2<f32>, r: f32) -> f32 {
    let rr = min(r, min(half.x, half.y));
    let q = abs(p) - (half - vec2<f32>(rr, rr));
    return length(max(q, vec2<f32>(0.0, 0.0))) + min(max(q.x, q.y), 0.0) - rr;
}

fn sd_ring(p: vec2<f32>, radius: f32, thickness: f32) -> f32 {
    return abs(length(p) - radius) - thickness * 0.5;
}

fn sd_arc(p: vec2<f32>, radius: f32, a0: f32, a1: f32, thickness: f32) -> f32 {
    var s = a0;
    var e = a1;
    var a = atan2(p.y, p.x);
    while (e < s) {
        e = e + 6.28318530718;
    }
    while (a < s) {
        a = a + 6.28318530718;
    }
    if (a <= e) {
        return abs(length(p) - radius) - thickness * 0.5;
    }
    let p0 = vec2<f32>(cos(s), sin(s)) * radius;
    let p1 = vec2<f32>(cos(e), sin(e)) * radius;
    return min(length(p - p0), length(p - p1)) - thickness * 0.5;
}

fn coverage(dist: f32, width: f32) -> f32 {
    return clamp(0.5 - dist / max(width, 1e-6), 0.0, 1.0);
}

// ---------------------------------------------------------------------------
// World-space surfaces
// ---------------------------------------------------------------------------

struct SurfaceIn {
    @location(0) center: vec3<f32>,
    @location(1) right: vec3<f32>,
    @location(2) up: vec3<f32>,
    @location(3) half_size: vec2<f32>,
    @location(4) radius: f32,
    @location(5) fill: vec4<f32>,
    @location(6) outline: vec4<f32>,
    // x = outline width (m), y = state-layer alpha, z = feather (m), w = kind
    @location(7) params: vec4<f32>,
};

struct SurfaceOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) half_size: vec2<f32>,
    @location(2) radius: f32,
    @location(3) fill: vec4<f32>,
    @location(4) outline: vec4<f32>,
    @location(5) params: vec4<f32>,
};

@vertex
fn vs_surface(@builtin(vertex_index) vi: u32, inst: SurfaceIn) -> SurfaceOut {
    // Two triangles from six indices.
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let c = corners[vi];
    // Expand by the feather so a soft halo has room to fade out.
    let pad = vec2<f32>(inst.params.z, inst.params.z);
    let local = c * (inst.half_size + pad);
    let world = inst.center + inst.right * local.x + inst.up * local.y;

    var out: SurfaceOut;
    out.clip = frame.view_proj * vec4<f32>(world, 1.0);
    out.local = local;
    out.half_size = inst.half_size;
    out.radius = inst.radius;
    out.fill = inst.fill;
    out.outline = inst.outline;
    out.params = inst.params;
    return out;
}

@fragment
fn fs_surface(in: SurfaceOut) -> @location(0) vec4<f32> {
    let kind = i32(round(in.params.w));
    let aa = max(fwidth(in.local.x), 1e-5) * 0.85;

    if (kind == 1) {
        // Adaptive scrim: a soft, feathered tonal wash behind a surface. This is
        // what keeps panel edges at >= 3:1 against a moving camera image without
        // any frosted-glass blur.
        let d = sd_round_box(in.local, in.half_size, in.radius);
        let feather = max(in.params.z, 1e-3);
        let a = clamp(1.0 - d / feather, 0.0, 1.0);
        return vec4<f32>(in.fill.rgb, in.fill.a * a * a);
    }

    if (kind == 2) {
        // Ring (pinch proximity / ray lock).
        let d = sd_ring(in.local, in.radius, in.params.z);
        let a = coverage(d, aa) * in.fill.a;
        return vec4<f32>(in.fill.rgb, a);
    }

    if (kind == 3) {
        // Dwell arc: params.x = start angle, params.y = end angle,
        // params.z = stroke thickness. `outline.w` carries the arc radius.
        let d = sd_arc(in.local, in.half_size.x, in.params.x, in.params.y, in.params.z);
        let a = coverage(d, aa) * in.fill.a;
        return vec4<f32>(in.fill.rgb, a);
    }

    // kind 0: tonal surface + hairline outline + state layer.
    let d = sd_round_box(in.local, in.half_size, in.radius);
    let body = coverage(d, aa);
    var rgb = in.fill.rgb;
    // M3 state layer: white wash at 8–16 % for hover/focus/drag.
    rgb = mix(rgb, vec3<f32>(1.0, 1.0, 1.0), in.params.y * 0.55);
    var col = vec4<f32>(rgb, in.fill.a * body);
    // Hairline outline (crisp, not a drop shadow).
    let ow = in.params.x;
    if (ow > 0.0 && in.outline.a > 0.0) {
        let edge = coverage(abs(d) - ow * 0.5, aa);
        col = vec4<f32>(mix(col.rgb, in.outline.rgb, edge * in.outline.a), max(col.a, edge * in.outline.a * in.fill.a));
    }
    return col;
}

// ---------------------------------------------------------------------------
// Panel-local content
// ---------------------------------------------------------------------------

struct ContentIn {
    @location(0) center: vec2<f32>,
    @location(1) half_size: vec2<f32>,
    @location(2) radius: f32,
    @location(3) rotation: f32,
    @location(4) fill: vec4<f32>,
    @location(5) outline: vec4<f32>,
    // x = outline width, y = state layer, z = kind, w = feather
    @location(6) params: vec4<f32>,
    // x,y = arc start/end angle in radians (kind 3 only)
    @location(7) arc: vec2<f32>,
};

struct ContentOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) half_size: vec2<f32>,
    @location(2) radius: f32,
    @location(3) fill: vec4<f32>,
    @location(4) outline: vec4<f32>,
    @location(5) params: vec4<f32>,
    @location(6) arc: vec2<f32>,
    @location(7) opacity: f32,
};

@vertex
fn vs_content(@builtin(vertex_index) vi: u32, inst: ContentIn) -> ContentOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let c = corners[vi];
    let pad = vec2<f32>(max(inst.params.w, 0.0), max(inst.params.w, 0.0));
    let scaled = c * (inst.half_size + pad);
    let cs = cos(inst.rotation);
    let sn = sin(inst.rotation);
    let rotated = vec2<f32>(scaled.x * cs - scaled.y * sn, scaled.x * sn + scaled.y * cs);
    let local = inst.center + rotated;
    let world = panel.center.xyz + panel.right.xyz * local.x + panel.up.xyz * local.y;

    var out: ContentOut;
    out.clip = frame.view_proj * vec4<f32>(world, 1.0);
    out.local = scaled;
    out.half_size = inst.half_size;
    out.radius = inst.radius;
    out.fill = inst.fill;
    out.outline = inst.outline;
    out.params = inst.params;
    out.arc = inst.arc;
    out.opacity = panel.size.z;
    return out;
}

@fragment
fn fs_content(in: ContentOut) -> @location(0) vec4<f32> {
    let kind = i32(round(in.params.z));
    let aa = max(fwidth(in.local.x), 1e-5) * 0.85;
    var col: vec4<f32>;
    if (kind == 2) {
        let d = sd_ring(in.local, in.half_size.x, in.params.w);
        col = vec4<f32>(in.fill.rgb, coverage(d, aa) * in.fill.a);
    } else if (kind == 3) {
        // Arc: half_size.x = radius, arc = start/end angle, params.w = thickness.
        let d = sd_arc(in.local, in.half_size.x, in.arc.x, in.arc.y, in.params.w);
        col = vec4<f32>(in.fill.rgb, coverage(d, aa) * in.fill.a);
    } else {
        let d = sd_round_box(in.local, in.half_size, in.radius);
        let body = coverage(d, aa);
        var rgb = mix(in.fill.rgb, vec3<f32>(1.0, 1.0, 1.0), in.params.y * 0.55);
        col = vec4<f32>(rgb, in.fill.a * body);
        let ow = in.params.x;
        if (ow > 0.0 && in.outline.a > 0.0) {
            let edge = coverage(abs(d) - ow * 0.5, aa);
            col = vec4<f32>(mix(col.rgb, in.outline.rgb, edge * in.outline.a), max(col.a, edge * in.outline.a * in.fill.a));
        }
    }
    return vec4<f32>(col.rgb, col.a * in.opacity);
}

// ---------------------------------------------------------------------------
// Text (SDF atlas)
// ---------------------------------------------------------------------------

struct TextIn {
    @location(0) center: vec2<f32>,
    @location(1) half_size: vec2<f32>,
    @location(2) uv_rect: vec4<f32>,
    @location(3) color: vec4<f32>,
    // x = edge softness in atlas units, y = opacity multiplier
    @location(4) params: vec2<f32>,
};

struct TextOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) params: vec2<f32>,
};

@vertex
fn vs_text(@builtin(vertex_index) vi: u32, inst: TextIn) -> TextOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let c = corners[vi];
    let local = inst.center + (c - vec2<f32>(0.5, 0.5)) * 2.0 * inst.half_size;
    let world = panel.center.xyz + panel.right.xyz * local.x + panel.up.xyz * local.y;
    let uv = vec2<f32>(
        mix(inst.uv_rect.x, inst.uv_rect.z, c.x),
        mix(inst.uv_rect.y, inst.uv_rect.w, c.y),
    );

    var out: TextOut;
    out.clip = frame.view_proj * vec4<f32>(world, 1.0);
    out.uv = uv;
    out.color = inst.color;
    out.params = vec2<f32>(inst.params.x, inst.params.y * panel.size.z);
    return out;
}

@fragment
fn fs_text(in: TextOut) -> @location(0) vec4<f32> {
    let s = textureSample(atlas_tex, atlas_samp, in.uv).r;
    let w = max(in.params.x, 0.01);
    let a = smoothstep(0.5 - w, 0.5 + w, s);
    return vec4<f32>(in.color.rgb, a * in.color.a * in.params.y);
}

// ---------------------------------------------------------------------------
// Debug lines (skeleton, bounds, axes, velocity vectors)
// ---------------------------------------------------------------------------

struct LineIn {
    @location(0) pos: vec3<f32>,
    @location(1) color: vec4<f32>,
};

struct LineOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_line(inst: LineIn) -> LineOut {
    var out: LineOut;
    out.clip = frame.view_proj * vec4<f32>(inst.pos, 1.0);
    out.color = inst.color;
    return out;
}

@fragment
fn fs_line(in: LineOut) -> @location(0) vec4<f32> {
    return in.color;
}
