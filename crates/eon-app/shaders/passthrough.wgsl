//! Camera passthrough composite.
//!
//! A single full-screen triangle samples the canonical RGBA8 camera texture.
//! The transform applied here is the *same* chain `eon_core::geom` uses for
//! landmarks and raycasts:
//!
//! ```text
//! ndc  --(/letterbox)-->  [-1,1]²  --(*0.5 + 0.5)-->  uv (y down)
//! uv   --(mirror_x)---->  canonical uv
//! ```
//!
//! `mirror` is a uniform, never a hard-coded flip: the CPU passes
//! `CameraModel::mirror_x` and the tracker applies the identical flag, which is
//! precisely the mirror-parity invariant the diagnostics layer checks.
//!
//! Outside the letterboxed video rect we paint a soft vignette in the theme's
//! surface tone so the video never looks like a stretched texture.

struct FrameU {
    view_proj: mat4x4<f32>,
    resolution: vec4<f32>,
    letterbox: vec4<f32>,
    misc: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: FrameU;
@group(0) @binding(1) var camera_tex: texture_2d<f32>;
@group(0) @binding(2) var camera_samp: sampler;
@group(0) @binding(3) var atlas_tex: texture_2d<f32>;
@group(0) @binding(4) var atlas_samp: sampler;

struct VsOut {
    @builtin(position) clip: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    // Full-screen triangle: (-1,-1) (3,-1) (-1,3)
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: VsOut;
    out.clip = vec4<f32>(positions[vi], 0.999, 1.0);
    return out;
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let size = max(frame.resolution.xy, vec2<f32>(1.0, 1.0));
    // Back to NDC with +y up.
    let ndc = vec2<f32>(frag.x / size.x * 2.0 - 1.0, 1.0 - frag.y / size.y * 2.0);

    // Undo the aspect-preserving letterbox.
    let scale = max(frame.letterbox.xy, vec2<f32>(1e-4, 1e-4));
    let framed = ndc / scale;

    var uv = vec2<f32>(framed.x * 0.5 + 0.5, 0.5 - framed.y * 0.5);

    // Explicit mirror policy (0 = physical, 1 = selfie view).
    let mirrored = select(uv.x, 1.0 - uv.x, frame.resolution.w > 0.5);
    uv = vec2<f32>(mirrored, uv.y);

    let inside = uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0;
    let video = textureSampleLevel(camera_tex, camera_samp, clamp(uv, vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 1.0)), 0.0);

    // Soft vignette + slight shoulder so bright walls do not blow out panels.
    let centred = framed;
    let vignette = 1.0 - 0.28 * dot(centred * 0.72, centred * 0.72);
    let tone = video.rgb * clamp(vignette, 0.55, 1.0);

    // Outside the video rect: a dark tonal wash (matches surface_container).
    let edge_col = vec3<f32>(0.045, 0.047, 0.058);
    var rgb = select(edge_col, tone, inside);

    if (frame.misc.z > 0.5) {
        // Debug: show the exact video rect with a magenta edge.
        let bx = abs(framed.x);
        let by = abs(framed.y);
        let edge = smoothstep(0.985, 1.0, max(bx, by));
        rgb = mix(rgb, vec3<f32>(1.0, 0.15, 0.85), edge * 0.8);
    }

    return vec4<f32>(rgb, 1.0);
}
