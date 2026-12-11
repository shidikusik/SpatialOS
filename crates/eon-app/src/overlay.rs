//! GPU debug overlays.
//!
//! Rendered with the line pipeline in world space, so they are *in* the scene
//! (they respect panel occlusion when depth testing is on for panels, and they
//! are drawn on top of everything by the line pass):
//!
//! * camera frame bounds — where the passthrough rect sits in world space;
//! * landmark skeletons for both hands;
//! * velocity vectors from each palm;
//! * WorldSpace axes at the interaction origin;
//! * the current raycast hit point and the ray itself.
//!
//! Toggled exclusively by a gesture chord: the inspector applet tap or the
//! two-hand grab chord handled by the shell. There is no keyboard shortcut.

use eon_core::geom::{CameraModel, Point, Vec3};
use eon_core::palette::{ColorRoles, Rgba8};
use eon_core::shell::Shell;
use eon_core::tracking::{Hand, LANDMARK_COUNT};

use crate::scene::LineVertex;

/// MediaPipe hand connections (21-landmark topology).
const BONES: [(usize, usize); 21] = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
];

fn push(lines: &mut Vec<LineVertex>, a: Vec3, b: Vec3, color: Rgba8, alpha: f32) {
    if !a.is_finite() || !b.is_finite() {
        return;
    }
    let [r, g, bl, al] = color.to_linear();
    let c = [r, g, bl, al * alpha.clamp(0.0, 1.0)];
    lines.push(LineVertex { pos: [a.x, a.y, a.z], color: c });
    lines.push(LineVertex { pos: [b.x, b.y, b.z], color: c });
}

fn cross(lines: &mut Vec<LineVertex>, p: Vec3, size: f32, color: Rgba8, alpha: f32) {
    push(lines, Vec3::new(p.x - size, p.y, p.z), Vec3::new(p.x + size, p.y, p.z), color, alpha);
    push(lines, Vec3::new(p.x, p.y - size, p.z), Vec3::new(p.x, p.y + size, p.z), color, alpha);
    push(lines, Vec3::new(p.x, p.y, p.z - size), Vec3::new(p.x, p.y, p.z + size), color, alpha);
}

pub fn build(
    lines: &mut Vec<LineVertex>,
    hands: &[Option<Hand>; 2],
    shell: &Shell,
    camera: &CameraModel,
    roles: &ColorRoles,
) {
    let accent = roles.tertiary;
    let warn = roles.error;

    // ---- 1. camera frame bounds, projected to a plane in front of the user --
    let depth = 1.0f32;
    let corners = [
        Point::<eon_core::geom::NormalizedFrame>::new(0.0, 0.0),
        Point::new(1.0, 0.0),
        Point::new(1.0, 1.0),
        Point::new(0.0, 1.0),
    ];
    let world: Vec<Vec3> = corners
        .iter()
        .map(|p| {
            let ray = camera.normalized_to_ray(*p);
            let t = depth / -ray.dir.z.max(-1e-3);
            let q = ray.at(t);
            Vec3::new(q.v.x, q.v.y, -depth)
        })
        .collect();
    for i in 0..4 {
        push(lines, world[i], world[(i + 1) % 4], accent, 0.45);
    }
    // Centre cross + FOV ticks
    cross(lines, Vec3::new(0.0, 0.0, -depth), 0.01, accent, 0.5);
    for i in 0..3 {
        let y = -0.05 + i as f32 * 0.05;
        push(lines, Vec3::new(-0.008, y, -depth), Vec3::new(0.008, y, -depth), accent, 0.35);
    }

    // ---- 2. skeletons + velocity vectors ----------------------------------
    for hand in hands.iter().flatten() {
        draw_hand(lines, camera, hand, roles);
    }

    // ---- 3. WorldSpace axes ------------------------------------------------
    let origin = Vec3::new(0.0, 0.0, -0.6);
    let l = 0.10;
    push(lines, origin, origin + Vec3::new(l, 0.0, 0.0), Rgba8::rgb(255, 90, 90), 0.9);
    push(lines, origin, origin + Vec3::new(0.0, l, 0.0), Rgba8::rgb(110, 240, 130), 0.9);
    push(lines, origin, origin + Vec3::new(0.0, 0.0, l), Rgba8::rgb(110, 150, 255), 0.9);
    cross(lines, origin, 0.006, Rgba8::WHITE, 0.6);

    // ---- 4. ray + hit point ------------------------------------------------
    if let Some((_id, hit)) = shell.active_hit {
        let p = hit.world.v;
        cross(lines, p, 0.012, warn, 0.95);
        push(lines, Vec3::ZERO, p, warn, 0.35);
        // Panel outline of the hit surface.
        let he = hit.half_extents;
        let (right, up) = panel_axes(shell);
        let c = Vec3::new(
            hit.world.v.x - right.x * (hit.local.x()) - up.x * hit.local.y(),
            hit.world.v.y - right.y * (hit.local.x()) - up.y * hit.local.y(),
            hit.world.v.z - right.z * (hit.local.x()) - up.z * hit.local.y(),
        );
        let corner = |sx: f32, sy: f32| {
            Vec3::new(
                c.x + right.x * he.x * sx + up.x * he.y * sy,
                c.y + right.y * he.x * sx + up.y * he.y * sy,
                c.z + right.z * he.x * sx + up.z * he.y * sy,
            )
        };
        let q = [corner(-1.0, -1.0), corner(1.0, -1.0), corner(1.0, 1.0), corner(-1.0, 1.0)];
        for i in 0..4 {
            push(lines, q[i], q[(i + 1) % 4], accent, 0.75);
        }
    }
}

/// Panel axes for a hit panel: recovered from the focused panel's transform.
fn panel_axes(shell: &Shell) -> (Vec3, Vec3) {
    if let Some((id, _)) = shell.active_hit {
        if let Some(p) = shell.panel(id) {
            let (right, up, _) = p.current_transform().basis();
            return (right, up);
        }
    }
    (Vec3::X, Vec3::Y)
}

fn draw_hand(lines: &mut Vec<LineVertex>, camera: &CameraModel, hand: &Hand, roles: &ColorRoles) {
    let depth = hand.depth_m.clamp(0.25, 2.2);
    let to_world = |p: Point<eon_core::geom::NormalizedFrame>| -> Vec3 {
        let ray = camera.normalized_to_ray(p);
        let q = ray.at(depth);
        Vec3::new(q.v.x, q.v.y, -depth)
    };
    // Skeleton
    let pts: [Vec3; LANDMARK_COUNT] = core::array::from_fn(|i| to_world(hand.landmarks[i]));
    for (a, b) in BONES.iter() {
        push(lines, pts[*a], pts[*b], roles.primary, 0.55);
    }
    // Joints
    for (i, p) in pts.iter().enumerate() {
        let tip = matches!(i, 4 | 8 | 12 | 16 | 20);
        let size = if tip { 0.0055 } else { 0.0032 };
        cross(lines, *p, size, if tip { roles.tertiary } else { roles.primary }, 0.9);
    }
    // Pinch axis (thumb tip ↔ index tip): the most important overlay while
    // learning the shell, because that segment *is* the cursor.
    push(lines, pts[4], pts[8], roles.tertiary, 0.95);

    // Velocity vector from the palm, in world units per second.
    let palm = to_world(hand.palm);
    let v = hand.velocity;
    let scale = 0.12;
    let vx = v.0 * scale;
    let vy = -v.1 * scale; // normalised y is down, world y is up
    if (vx * vx + vy * vy).sqrt() > 1e-3 {
        push(lines, palm, Vec3::new(palm.x + vx, palm.y + vy, palm.z), roles.error, 0.9);
    }
    // Depth marker: a small bracket at the hand's depth along the view ray.
    let axis_end = Vec3::new(palm.x, palm.y - 0.02, palm.z);
    push(lines, Vec3::new(palm.x, palm.y, palm.z), axis_end, roles.secondary, 0.5);
}
