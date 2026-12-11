//! Tiny, dependency-free configuration format.
//!
//! The default config is compiled into the binary with `include_str!`; if a
//! `eon-spatial.toml` sits next to the executable it is parsed and overlaid, so
//! the shell is configurable without any runtime libraries. The parser accepts a
//! strict subset of TOML (`key = value`, `[section]`, `#` comments) and *never*
//! panics: unknown keys are ignored and malformed lines are reported.

use crate::geom::{Facing, MirrorPolicy};
use crate::palette::{Rgba8, SeedConfig};

/// Fully resolved runtime configuration.
#[derive(Clone, Debug)]
pub struct Config {
    // --- camera ---
    pub camera_width: u32,
    pub camera_height: u32,
    pub camera_fps: u32,
    pub camera_index: usize,
    /// Substring filter on the enumerated device name ("" = any device).
    pub camera_name: String,
    /// Which physical camera to prefer when `camera_name` is empty:
    /// `front`, `rear`, `external` or `any`. Mirroring is *never* implied by
    /// this: the `mirror` key stays the single explicit policy.
    pub camera_facing: Facing,
    pub mirror: MirrorPolicy,
    pub fov_y_deg: f32,
    pub warmup_frames: u16,
    // --- tracking / gestures ---
    pub tracking_width: u32,
    pub skin_threshold: f32,
    pub gesture_sensitivity: f32,
    pub launcher_hold_ms: f32,
    pub invert_swipe: bool,
    // --- theme ---
    pub seed_hex: String,
    pub dark_scheme: bool,
    pub palette_updates_per_sec: f32,
    // --- renderer ---
    pub target_fps: u32,
    pub vsync: bool,
    pub debug_overlays: bool,
    pub max_panels: u32,
    // --- audio ---
    pub audio_enabled: bool,
    pub master_gain: f32,
    // --- diagnostics ---
    pub diagnostics_hud: bool,
    pub panic_on_invariant: bool,
    /// Problems encountered while parsing (surfaced in the inspector).
    pub issues: Vec<String>,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            camera_width: 1280,
            camera_height: 720,
            camera_fps: 30,
            camera_index: 0,
            camera_name: String::new(),
            camera_facing: Facing::Unknown,
            mirror: MirrorPolicy::Off,
            fov_y_deg: 55.0,
            warmup_frames: 12,
            tracking_width: 192,
            skin_threshold: 0.55,
            gesture_sensitivity: 1.0,
            launcher_hold_ms: 450.0,
            invert_swipe: false,
            seed_hex: "#7C6BF5".to_string(),
            dark_scheme: true,
            palette_updates_per_sec: 4.0,
            target_fps: 0, // 0 = follow the monitor refresh rate
            vsync: true,
            debug_overlays: false,
            max_panels: 6,
            audio_enabled: true,
            master_gain: 0.75,
            diagnostics_hud: true,
            panic_on_invariant: false,
            issues: Vec::new(),
        }
    }
}

impl Config {
    pub fn seed_rgba(&self) -> Rgba8 {
        Rgba8::from_hex(&self.seed_hex).unwrap_or(Rgba8::rgb(124, 107, 245))
    }

    pub fn seed_config(&self) -> SeedConfig {
        let mut cfg = SeedConfig::default();
        if self.palette_updates_per_sec > 0.0 {
            cfg.min_interval_ms = (1000.0 / self.palette_updates_per_sec) as f64;
        }
        cfg
    }

    /// Parse `key = value` text over the current values.
    ///
    /// Unknown keys and bad values are recorded in [`Config::issues`] and the
    /// previous value is kept — configuration can never crash the shell.
    pub fn merge_str(&mut self, text: &str) {
        for (line_no, raw) in text.lines().enumerate() {
            let line = strip_comment(raw).trim();
            if line.is_empty() || line.starts_with('[') {
                continue;
            }
            let Some((key, value)) = line.split_once('=') else {
                self.issues.push(format!("line {}: missing '='", line_no + 1));
                continue;
            };
            self.apply(key.trim(), unquote(value), line_no + 1);
        }
    }

    fn apply(&mut self, key: &str, value: &str, line: usize) {
        let bad = |c: &mut Config, what: &str| {
            c.issues.push(format!("line {line}: invalid {what} = {value:?}"));
        };
        let num = |v: &str| v.parse::<f32>().ok();
        let uint = |v: &str| v.parse::<u32>().ok();
        match key {
            "camera_width" => match uint(value) {
                Some(v) if v >= 64 => self.camera_width = v,
                _ => bad(self, "camera_width"),
            },
            "camera_height" => match uint(value) {
                Some(v) if v >= 64 => self.camera_height = v,
                _ => bad(self, "camera_height"),
            },
            "camera_fps" => match uint(value) {
                Some(v) if (1..=240).contains(&v) => self.camera_fps = v,
                _ => bad(self, "camera_fps"),
            },
            "camera_index" => match value.parse::<usize>() {
                Ok(v) => self.camera_index = v,
                Err(_) => bad(self, "camera_index"),
            },
            "camera_name" => self.camera_name = value.to_string(),
            "camera_facing" => match value.to_ascii_lowercase().as_str() {
                "front" | "user" | "selfie" => self.camera_facing = Facing::Front,
                "rear" | "back" | "environment" => self.camera_facing = Facing::Rear,
                "external" | "usb" => self.camera_facing = Facing::External,
                "any" | "unknown" | "" => self.camera_facing = Facing::Unknown,
                _ => bad(self, "camera_facing"),
            },
            "mirror" => match value {
                "true" | "on" | "1" => self.mirror = MirrorPolicy::On,
                "false" | "off" | "0" => self.mirror = MirrorPolicy::Off,
                _ => bad(self, "mirror"),
            },
            "fov_y_deg" => match num(value) {
                Some(v) if (20.0..=140.0).contains(&v) => self.fov_y_deg = v,
                _ => bad(self, "fov_y_deg"),
            },
            "warmup_frames" => match value.parse::<u16>() {
                Ok(v) => self.warmup_frames = v.max(1),
                Err(_) => bad(self, "warmup_frames"),
            },
            "tracking_width" => match uint(value) {
                Some(v) if (64..=640).contains(&v) => self.tracking_width = v,
                _ => bad(self, "tracking_width"),
            },
            "skin_threshold" => match num(value) {
                Some(v) if (0.05..=0.95).contains(&v) => self.skin_threshold = v,
                _ => bad(self, "skin_threshold"),
            },
            "gesture_sensitivity" => match num(value) {
                Some(v) if (0.2..=3.0).contains(&v) => self.gesture_sensitivity = v,
                _ => bad(self, "gesture_sensitivity"),
            },
            "launcher_hold_ms" => match num(value) {
                Some(v) if v >= 450.0 && v <= 2000.0 => self.launcher_hold_ms = v,
                _ => bad(self, "launcher_hold_ms (must be >= 450)"),
            },
            "invert_swipe" => match value {
                "true" | "on" | "1" => self.invert_swipe = true,
                "false" | "off" | "0" => self.invert_swipe = false,
                _ => bad(self, "invert_swipe"),
            },
            "seed" | "seed_hex" => match Rgba8::from_hex(value) {
                Some(c) => self.seed_hex = c.hex(),
                None => bad(self, "seed (expected #RRGGBB)"),
            },
            "dark_scheme" => match value {
                "true" | "on" | "1" => self.dark_scheme = true,
                "false" | "off" | "0" => self.dark_scheme = false,
                _ => bad(self, "dark_scheme"),
            },
            "palette_updates_per_sec" => match num(value) {
                Some(v) if (0.1..=30.0).contains(&v) => self.palette_updates_per_sec = v,
                _ => bad(self, "palette_updates_per_sec"),
            },
            "target_fps" => match uint(value) {
                Some(v) if v == 0 || (30..=480).contains(&v) => self.target_fps = v,
                _ => bad(self, "target_fps"),
            },
            "vsync" => match value {
                "true" | "on" | "1" => self.vsync = true,
                "false" | "off" | "0" => self.vsync = false,
                _ => bad(self, "vsync"),
            },
            "debug_overlays" => match value {
                "true" | "on" | "1" => self.debug_overlays = true,
                "false" | "off" | "0" => self.debug_overlays = false,
                _ => bad(self, "debug_overlays"),
            },
            "max_panels" => match uint(value) {
                Some(v) if (1..=12).contains(&v) => self.max_panels = v,
                _ => bad(self, "max_panels"),
            },
            "audio_enabled" => match value {
                "true" | "on" | "1" => self.audio_enabled = true,
                "false" | "off" | "0" => self.audio_enabled = false,
                _ => bad(self, "audio_enabled"),
            },
            "master_gain" => match num(value) {
                Some(v) if (0.0..=1.0).contains(&v) => self.master_gain = v,
                _ => bad(self, "master_gain"),
            },
            "diagnostics_hud" => match value {
                "true" | "on" | "1" => self.diagnostics_hud = true,
                "false" | "off" | "0" => self.diagnostics_hud = false,
                _ => bad(self, "diagnostics_hud"),
            },
            "panic_on_invariant" => match value {
                "true" | "on" | "1" => self.panic_on_invariant = true,
                "false" | "off" | "0" => self.panic_on_invariant = false,
                _ => bad(self, "panic_on_invariant"),
            },
            other => self.issues.push(format!("line {line}: unknown key {other:?}")),
        }
    }

    /// Human-readable summary for the inspector applet.
    /// Human-readable facing label for the inspector.
    pub fn facing_label(&self) -> &'static str {
        match self.camera_facing {
            Facing::Front => "front",
            Facing::Rear => "rear",
            Facing::External => "external",
            Facing::Unknown => "any",
        }
    }

    pub fn summary(&self) -> String {
        format!(
            "{}x{}@{} MIRROR={} FOV={:.0} TRACK={}",
            self.camera_width,
            self.camera_height,
            self.camera_fps,
            if self.mirror.is_mirroring() { "ON" } else { "OFF" },
            self.fov_y_deg,
            self.tracking_width
        )
    }
}

/// Strip a trailing comment.
///
/// A `#` only starts a comment at the beginning of a line or when it is
/// followed by whitespace — that way `seed = #00A0FF` keeps its colour while
/// `camera_fps = 60   # 60 is plenty` still works.
fn strip_comment(line: &str) -> &str {
    if line.trim_start().starts_with('#') {
        return "";
    }
    let bytes = line.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b'#' {
            let next = bytes.get(i + 1).copied();
            if next.is_none() || next == Some(b' ') || next == Some(b'\t') {
                return &line[..i];
            }
        }
    }
    line
}

/// Remove optional surrounding quotes from a value.
fn unquote(value: &str) -> &str {
    let v = value.trim();
    for q in ['"', '\''] {
        if v.len() >= 2 && v.starts_with(q) && v.ends_with(q) {
            return &v[1..v.len() - 1];
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_sane() {
        let c = Config::default();
        assert!(c.issues.is_empty());
        assert_eq!(c.mirror, MirrorPolicy::Off, "mirroring must never be implicit");
        assert!(c.launcher_hold_ms >= 450.0);
        assert_eq!(c.seed_rgba(), Rgba8::rgb(0x7C, 0x6B, 0xF5));
        assert!(c.seed_config().min_interval_ms > 0.0);
    }

    #[test]
    fn parses_values_and_comments() {
        let mut c = Config::default();
        c.merge_str(
            r#"
            # camera block
            [camera]
            camera_width = 1920
            camera_height = 1080
            camera_fps = 60      # trailing comment
            mirror = on
            fov_y_deg = 62.5

            [theme]
            seed = #00A0FF
            dark_scheme = true
            palette_updates_per_sec = 2
            "#,
        );
        assert!(c.issues.is_empty(), "issues: {:?}", c.issues);
        assert_eq!(c.camera_width, 1920);
        assert_eq!(c.camera_height, 1080);
        assert_eq!(c.camera_fps, 60);
        assert_eq!(c.mirror, MirrorPolicy::On);
        assert!((c.fov_y_deg - 62.5).abs() < 1e-6);
        assert_eq!(c.seed_rgba(), Rgba8::rgb(0x00, 0xA0, 0xFF));
        assert!((c.seed_config().min_interval_ms - 500.0).abs() < 1e-6);
    }

    #[test]
    fn rejects_dangerous_or_malformed_values_without_panicking() {
        let mut c = Config::default();
        c.merge_str(
            r#"
            camera_width = 0
            camera_fps = 5000
            fov_y_deg = -3
            launcher_hold_ms = 100
            skin_threshold = 3
            mirror = sideways
            seed = not-a-colour
            nonsense_line_without_equals
            unknown_key = 42
            "#,
        );
        // Everything invalid is reported; nothing is applied.
        assert!(c.issues.len() >= 8, "issues: {:?}", c.issues);
        assert_eq!(c.camera_width, 1280);
        assert_eq!(c.camera_fps, 30);
        assert!((c.fov_y_deg - 55.0).abs() < 1e-6);
        assert!(c.launcher_hold_ms >= 450.0);
        assert_eq!(c.mirror, MirrorPolicy::Off);
        assert_eq!(c.seed_rgba(), Rgba8::rgb(0x7C, 0x6B, 0xF5));
    }

    #[test]
    fn camera_selection_keys_are_explicit_and_never_imply_mirroring() {
        let mut c = Config::default();
        c.merge_str(
            r#"
            camera_name = "Logi BRIO"
            camera_facing = front
            "#,
        );
        assert!(c.issues.is_empty(), "issues: {:?}", c.issues);
        assert_eq!(c.camera_name, "Logi BRIO");
        assert_eq!(c.camera_facing, Facing::Front);
        assert_eq!(c.facing_label(), "front");
        // A front camera is *not* mirrored unless the mirror key says so.
        assert_eq!(c.mirror, MirrorPolicy::Off);

        c.merge_str("camera_facing = rear\nmirror = on\n");
        assert_eq!(c.camera_facing, Facing::Rear);
        assert_eq!(c.mirror, MirrorPolicy::On);

        c.merge_str("camera_facing = sideways\n");
        assert_eq!(c.camera_facing, Facing::Rear, "bad value keeps the old one");
        assert!(!c.issues.is_empty());
    }

    #[test]
    fn summary_is_informative() {
        let c = Config::default();
        let s = c.summary();
        assert!(s.contains("1280x720"));
        assert!(s.contains("MIRROR=OFF"));
    }

    #[test]
    fn roundtrip_seed_hex() {
        for hex in ["#000000", "#FFFFFF", "#123456", "abcdef"] {
            let c = Rgba8::from_hex(hex).expect("valid hex");
            assert_eq!(c.hex().len(), 7);
            assert_eq!(Rgba8::from_hex(&c.hex()), Some(c));
        }
        assert!(Rgba8::from_hex("#12").is_none());
        assert!(Rgba8::from_hex("zzzzzz").is_none());
    }
}
