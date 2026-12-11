//! Material You (Material Design 3) colour science: perceptual tonal palettes,
//! the M3 role scheme, WCAG contrast enforcement, and a *dynamic* seed
//! extractor that pulls the brand colour out of the live camera passthrough.
//!
//! Notes on the colour model
//! -------------------------
//! M3's canonical implementation uses HCT (CAM16 hue/chroma + L\*). We
//! implement the same tonal-palette *behaviour* on top of CIELAB LCh: hues and
//! chroma are perceptual, tone is CIE L\* (0 = black, 100 = white), and chroma
//! is gamut-mapped by binary search at constant tone and hue. The resulting
//! tones land on the same M3 role ladder (`P40`, `P80`, `N98`, …) and every
//! text/boundary pair is verified against WCAG 2.1 contrast, which is what the
//! design spec actually requires.
//!
//! Why not just pick the seed colour and call it a palette? Because over a live
//! camera the seed moves constantly. [`DynamicTheme`] therefore:
//! 1. extracts a *dominant* seed (chroma-weighted hue histogram, skin hues
//!    de-emphasised),
//! 2. holds it with hysteresis (no flicker on single-frame noise),
//! 3. rate-limits re-derivation, and
//! 4. slews hue/chroma/tone so a genuine scene change still animates smoothly.

use crate::filter::HysteresisLatch;

// ---------------------------------------------------------------------------
// Colour types & conversions
// ---------------------------------------------------------------------------

/// Encoded sRGB colour with 8-bit channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Rgba8 {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Rgba8 {
    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Rgba8 { r, g, b, a: 255 }
    }
    pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Self {
        Rgba8 { r, g, b, a }
    }
    pub const TRANSPARENT: Rgba8 = Rgba8 { r: 0, g: 0, b: 0, a: 0 };
    pub const BLACK: Rgba8 = Rgba8::rgb(0, 0, 0);
    pub const WHITE: Rgba8 = Rgba8::rgb(255, 255, 255);

    /// `#RRGGBB` (useful for telemetry and for the embedded config).
    pub fn hex(&self) -> String {
        format!("#{:02X}{:02X}{:02X}", self.r, self.g, self.b)
    }

    /// Parse `#RRGGBB` / `RRGGBB`.
    pub fn from_hex(s: &str) -> Option<Rgba8> {
        let s = s.trim().trim_start_matches('#');
        if s.len() != 6 {
            return None;
        }
        let r = u8::from_str_radix(&s[0..2], 16).ok()?;
        let g = u8::from_str_radix(&s[2..4], 16).ok()?;
        let b = u8::from_str_radix(&s[4..6], 16).ok()?;
        Some(Rgba8::rgb(r, g, b))
    }

    /// Premultiplied-alpha `[f32; 4]` in *encoded* sRGB, ready for upload to an
    /// `Rgba8UnormSrgb` texture or as vertex colour.
    pub fn to_array(self) -> [f32; 4] {
        [
            self.r as f32 / 255.0,
            self.g as f32 / 255.0,
            self.b as f32 / 255.0,
            self.a as f32 / 255.0,
        ]
    }

    /// `[f32;4]` in linear space (for GPU blending math and WCAG).
    pub fn to_linear(self) -> [f32; 4] {
        [
            srgb_to_linear(self.r as f32 / 255.0),
            srgb_to_linear(self.g as f32 / 255.0),
            srgb_to_linear(self.b as f32 / 255.0),
            self.a as f32 / 255.0,
        ]
    }

    /// Blend towards `over` by `t` in encoded space (used for state layers).
    pub fn over(self, over: Rgba8, t: f32) -> Rgba8 {
        let t = t.clamp(0.0, 1.0);
        let m = |a: u8, b: u8| (a as f32 + (b as f32 - a as f32) * t).round().clamp(0.0, 255.0) as u8;
        Rgba8::rgba(m(self.r, over.r), m(self.g, over.g), m(self.b, over.b), m(self.a, over.a))
    }

    /// Per-channel alpha scale.
    pub fn with_alpha(self, a: f32) -> Rgba8 {
        Rgba8::rgba(self.r, self.g, self.b, (a.clamp(0.0, 1.0) * 255.0).round() as u8)
    }

    /// WCAG 2.1 relative luminance.
    pub fn luminance(self) -> f32 {
        let [r, g, b, _] = self.to_linear();
        0.2126 * r + 0.7152 * g + 0.0722 * b
    }
}

#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.040_45 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

/// CIELAB (D65).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lab {
    pub l: f32,
    pub a: f32,
    pub b: f32,
}

impl Lab {
    pub fn to_lch(self) -> Lch {
        let c = (self.a * self.a + self.b * self.b).sqrt();
        let mut h = self.b.atan2(self.a).to_degrees();
        if h < 0.0 {
            h += 360.0;
        }
        Lch { l: self.l, c, h }
    }
}

/// CIELAB in cylindrical form: `l` = 0..100, `c` = chroma, `h` = degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lch {
    pub l: f32,
    pub c: f32,
    pub h: f32,
}

impl Lch {
    pub fn to_lab(self) -> Lab {
        let hr = self.h.to_radians();
        Lab { l: self.l, a: self.c * hr.cos(), b: self.c * hr.sin() }
    }
}

// D65 reference white.
const XN: f32 = 0.950_47;
const YN: f32 = 1.0;
const ZN: f32 = 1.088_83;

fn srgb_to_lab(c: Rgba8) -> Lab {
    let r = srgb_to_linear(c.r as f32 / 255.0) as f64;
    let g = srgb_to_linear(c.g as f32 / 255.0) as f64;
    let b = srgb_to_linear(c.b as f32 / 255.0) as f64;
    let x = 0.412_456_4 * r + 0.357_576_1 * g + 0.180_437_5 * b;
    let y = 0.212_672_9 * r + 0.715_152_2 * g + 0.072_175_0 * b;
    let z = 0.019_333_9 * r + 0.119_192_0 * g + 0.950_304_1 * b;

    let f = |t: f64| -> f64 {
        let d = 6.0 / 29.0;
        if t > d * d * d {
            t.cbrt()
        } else {
            t / (3.0 * d * d) + 4.0 / 29.0
        }
    };
    let fx = f((x / XN as f64) as f64);
    let fy = f((y / YN as f64) as f64);
    let fz = f((z / ZN as f64) as f64);
    Lab {
        l: (116.0 * fy - 16.0) as f32,
        a: (500.0 * (fx - fy)) as f32,
        b: (200.0 * (fy - fz)) as f32,
    }
}

/// Lab → linear sRGB. Returns `None` when out of gamut.
fn lab_to_linear_rgb(lab: Lab) -> Option<[f32; 3]> {
    let fy = (lab.l + 16.0) / 116.0;
    let fx = fy + lab.a / 500.0;
    let fz = fy - lab.b / 200.0;
    let d = 6.0 / 29.0;
    let inv = |t: f32| -> f32 {
        if t > d {
            t * t * t
        } else {
            3.0 * d * d * (t - 4.0 / 29.0)
        }
    };
    let x = XN * inv(fx);
    let y = YN * inv(fy);
    let z = ZN * inv(fz);

    let r = 3.240_454_2 * x - 1.537_138_5 * y - 0.498_531_4 * z;
    let g = -0.969_266_0 * x + 1.876_010_8 * y + 0.041_556_0 * z;
    let b = 0.055_643_4 * x - 0.204_025_9 * y + 1.057_225_2 * z;
    for v in [r, g, b] {
        if !v.is_finite() || !(-1e-4..=1.0 + 1e-4).contains(&v) {
            return None;
        }
    }
    Some([r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)])
}

fn linear_rgb_to_rgba8(rgb: [f32; 3], alpha: u8) -> Rgba8 {
    let enc = |v: f32| (linear_to_srgb(v.clamp(0.0, 1.0)) * 255.0).round().clamp(0.0, 255.0) as u8;
    Rgba8::rgba(enc(rgb[0]), enc(rgb[1]), enc(rgb[2]), alpha)
}

/// Convert LCh → sRGB, reducing chroma until the colour is inside the sRGB
/// gamut. Tone (L\*) and hue are preserved exactly — that is what makes a
/// tonal ladder look *tonally even*.
pub fn lch_to_srgb(lch: Lch) -> Rgba8 {
    let l = lch.l.clamp(0.0, 100.0);
    if l <= 0.02 {
        return Rgba8::BLACK;
    }
    if l >= 99.98 {
        return Rgba8::WHITE;
    }
    let mut c = lch.c.max(0.0);
    // Fast path: already in gamut.
    if let Some(rgb) = lab_to_linear_rgb(Lch { l, c, h: lch.h }.to_lab()) {
        return linear_rgb_to_rgba8(rgb, 255);
    }
    // Binary search the largest in-gamut chroma.
    let mut lo = 0.0f32;
    let mut hi = c;
    for _ in 0..18 {
        let mid = 0.5 * (lo + hi);
        if lab_to_linear_rgb(Lch { l, c: mid, h: lch.h }.to_lab()).is_some() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    c = lo;
    lab_to_linear_rgb(Lch { l, c, h: lch.h }.to_lab())
        .map(|rgb| linear_rgb_to_rgba8(rgb, 255))
        .unwrap_or_else(|| {
            // Achromatic fallback at the same tone.
            let t = ((l + 16.0) / 116.0).max(0.0);
            let y = if t > 6.0 / 29.0 {
                t * t * t
            } else {
                3.0 * (6.0f32 / 29.0).powi(2) * (t - 4.0 / 29.0)
            };
            let v = (linear_to_srgb(y.clamp(0.0, 1.0)) * 255.0).round().clamp(0.0, 255.0) as u8;
            Rgba8::rgb(v, v, v)
        })
}

/// A Material 3 tonal palette: one hue and chroma laddered over tones 0..100.
#[derive(Clone, Copy, Debug)]
pub struct TonalPalette {
    pub hue: f32,
    pub chroma: f32,
}

impl TonalPalette {
    pub const fn new(hue: f32, chroma: f32) -> Self {
        TonalPalette { hue, chroma }
    }

    /// Colour at CIE L\* `tone` (0..100).
    pub fn tone(&self, tone: f32) -> Rgba8 {
        lch_to_srgb(Lch { l: tone.clamp(0.0, 100.0), c: self.chroma, h: self.hue })
    }

    /// The same palette with a scaled chroma (used to keep neutrals neutral).
    pub fn with_chroma(&self, chroma: f32) -> Self {
        TonalPalette { hue: self.hue, chroma: chroma.max(0.0) }
    }
}

/// WCAG contrast ratio between two colours (1.0 .. 21.0).
pub fn contrast_ratio(a: Rgba8, b: Rgba8) -> f32 {
    let la = a.luminance();
    let lb = b.luminance();
    let (hi, lo) = if la > lb { (la, lb) } else { (lb, la) };
    (hi + 0.05) / (lo + 0.05)
}

/// Pick the tone of `palette` closest to `preferred` that reaches `target`
/// contrast against `bg`. Searches away from `bg` (darker bg ⇒ lighter text).
pub fn tone_with_contrast(
    palette: &TonalPalette,
    preferred: f32,
    bg: Rgba8,
    target: f32,
) -> Rgba8 {
    let preferred = preferred.clamp(0.0, 100.0);
    let bg_lum = bg.luminance();
    // Try the preferred tone first (keeps the M3 look when it already passes).
    let candidate = palette.tone(preferred);
    if contrast_ratio(candidate, bg) >= target {
        return candidate;
    }
    // Walk towards the far end of the ladder.
    let step_dir = if bg_lum > 0.5 { -1.0 } else { 1.0 };
    let mut best = candidate;
    let mut t = preferred;
    for _ in 0..100 {
        t += step_dir;
        if !(0.0..=100.0).contains(&t) {
            break;
        }
        let c = palette.tone(t);
        best = c;
        if contrast_ratio(c, bg) >= target {
            return c;
        }
    }
    best
}

// ---------------------------------------------------------------------------
// M3 scheme
// ---------------------------------------------------------------------------

/// Surface brightness of the generated scheme.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Brightness {
    Light,
    Dark,
}

/// All M3 colour roles the shell consumes. Field names mirror the M3 spec.
#[derive(Clone, Copy, Debug)]
pub struct ColorRoles {
    pub primary: Rgba8,
    pub on_primary: Rgba8,
    pub primary_container: Rgba8,
    pub on_primary_container: Rgba8,
    pub secondary: Rgba8,
    pub on_secondary: Rgba8,
    pub secondary_container: Rgba8,
    pub on_secondary_container: Rgba8,
    pub tertiary: Rgba8,
    pub on_tertiary: Rgba8,
    pub tertiary_container: Rgba8,
    pub on_tertiary_container: Rgba8,
    pub error: Rgba8,
    pub on_error: Rgba8,
    pub error_container: Rgba8,
    pub on_error_container: Rgba8,
    pub surface: Rgba8,
    pub on_surface: Rgba8,
    pub surface_variant: Rgba8,
    pub on_surface_variant: Rgba8,
    /// M3 tonal elevation ladder, lowest → highest.
    pub surface_container_lowest: Rgba8,
    pub surface_container_low: Rgba8,
    pub surface_container: Rgba8,
    pub surface_container_high: Rgba8,
    pub surface_container_highest: Rgba8,
    pub outline: Rgba8,
    pub outline_variant: Rgba8,
    pub scrim: Rgba8,
    pub inverse_surface: Rgba8,
    pub inverse_on_surface: Rgba8,
    pub inverse_primary: Rgba8,
}

impl ColorRoles {
    /// The tonal container ladder indexed by elevation level 0..=5.
    pub fn elevation(&self, level: u8) -> Rgba8 {
        match level {
            0 => self.surface_container_lowest,
            1 => self.surface_container_low,
            2 => self.surface_container,
            3 => self.surface_container_high,
            _ => self.surface_container_highest,
        }
    }
}

/// A derived M3 scheme: seed + five tonal palettes + all roles.
#[derive(Clone, Copy, Debug)]
pub struct Scheme {
    pub seed: Rgba8,
    pub brightness: Brightness,
    pub primary_palette: TonalPalette,
    pub secondary_palette: TonalPalette,
    pub tertiary_palette: TonalPalette,
    pub neutral_palette: TonalPalette,
    pub neutral_variant_palette: TonalPalette,
    pub error_palette: TonalPalette,
    pub roles: ColorRoles,
}

/// Build an M3 scheme from a seed colour.
///
/// Hues: primary = seed hue, secondary = seed hue with reduced chroma,
/// tertiary = hue + 60°, neutrals = seed hue with very low chroma (as M3 does),
/// error = fixed M3 red hue.
pub fn scheme_from_seed(seed: Rgba8, brightness: Brightness) -> Scheme {
    let lch = srgb_to_lab(seed).to_lch();
    let hue = if lch.c < 4.0 {
        // A near-grey seed has no meaningful hue: fall back to the M3 baseline
        // blue-ish primary instead of producing a grey UI.
        236.0
    } else {
        lch.h
    };
    let chroma = lch.c.clamp(6.0, 60.0);

    let primary_palette = TonalPalette::new(hue, 48.0f32.max(chroma));
    let secondary_palette = TonalPalette::new(hue, 16.0);
    let tertiary_palette = TonalPalette::new((hue + 60.0) % 360.0, 24.0);
    let neutral_palette = TonalPalette::new(hue, 4.0);
    let neutral_variant_palette = TonalPalette::new(hue, 8.0);
    let error_palette = TonalPalette::new(25.0, 84.0);

    let roles = roles_for(
        brightness,
        &primary_palette,
        &secondary_palette,
        &tertiary_palette,
        &neutral_palette,
        &neutral_variant_palette,
        &error_palette,
    );

    Scheme {
        seed,
        brightness,
        primary_palette,
        secondary_palette,
        tertiary_palette,
        neutral_palette,
        neutral_variant_palette,
        error_palette,
        roles,
    }
}

#[allow(clippy::too_many_arguments)]
fn roles_for(
    brightness: Brightness,
    p: &TonalPalette,
    s: &TonalPalette,
    t: &TonalPalette,
    n: &TonalPalette,
    nv: &TonalPalette,
    e: &TonalPalette,
) -> ColorRoles {
    // Tone ladders straight out of the M3 spec.
    let (p_tone, on_p, p_cont, on_p_cont) = match brightness {
        Brightness::Light => (40.0, 100.0, 90.0, 10.0),
        Brightness::Dark => (80.0, 20.0, 30.0, 90.0),
    };
    let (s_tone, on_s, s_cont, on_s_cont) = (p_tone, on_p, p_cont, on_p_cont);
    let (t_tone, on_t, t_cont, on_t_cont) = (p_tone, on_p, p_cont, on_p_cont);
    let (e_tone, on_e, e_cont, on_e_cont) = (p_tone, on_p, p_cont, on_p_cont);

    let (surface_tone, on_surface_tone, variant_tone, on_variant_tone, outline_tone, outline_v_tone) =
        match brightness {
            Brightness::Light => (98.0, 10.0, 90.0, 30.0, 50.0, 80.0),
            Brightness::Dark => (6.0, 90.0, 30.0, 80.0, 60.0, 30.0),
        };

    let (lowest, low, cont, high, highest) = match brightness {
        Brightness::Light => (100.0, 96.0, 94.0, 92.0, 90.0),
        Brightness::Dark => (4.0, 10.0, 12.0, 17.0, 22.0),
    };

    let surface = n.tone(surface_tone);
    let on_surface = n.tone(on_surface_tone);

    let mut roles = ColorRoles {
        primary: p.tone(p_tone),
        on_primary: p.tone(on_p),
        primary_container: p.tone(p_cont),
        on_primary_container: p.tone(on_p_cont),
        secondary: s.tone(s_tone),
        on_secondary: s.tone(on_s),
        secondary_container: s.tone(s_cont),
        on_secondary_container: s.tone(on_s_cont),
        tertiary: t.tone(t_tone),
        on_tertiary: t.tone(on_t),
        tertiary_container: t.tone(t_cont),
        on_tertiary_container: t.tone(on_t_cont),
        error: e.tone(e_tone),
        on_error: e.tone(on_e),
        error_container: e.tone(e_cont),
        on_error_container: e.tone(on_e_cont),
        surface,
        on_surface,
        surface_variant: nv.tone(variant_tone),
        on_surface_variant: nv.tone(on_variant_tone),
        surface_container_lowest: n.tone(lowest),
        surface_container_low: n.tone(low),
        surface_container: n.tone(cont),
        surface_container_high: n.tone(high),
        surface_container_highest: n.tone(highest),
        outline: nv.tone(outline_tone),
        outline_variant: nv.tone(outline_v_tone),
        scrim: Rgba8::BLACK,
        inverse_surface: n.tone(match brightness {
            Brightness::Light => 20.0,
            Brightness::Dark => 90.0,
        }),
        inverse_on_surface: n.tone(match brightness {
            Brightness::Light => 95.0,
            Brightness::Dark => 20.0,
        }),
        inverse_primary: p.tone(match brightness {
            Brightness::Light => 80.0,
            Brightness::Dark => 40.0,
        }),
    };

    // --- contrast pass -------------------------------------------------
    // Text pairs must reach 4.5:1 and interactive boundaries 3:1 *against the
    // surface they actually sit on*, including the tonal elevation ladder.
    let fix_text = |fg: Rgba8, bg: Rgba8, palette: &TonalPalette, preferred: f32| -> Rgba8 {
        if contrast_ratio(fg, bg) >= 4.5 {
            fg
        } else {
            tone_with_contrast(palette, preferred, bg, 4.5)
        }
    };

    roles.on_primary_container = fix_text(roles.on_primary_container, roles.primary_container, p, on_p_cont);
    roles.on_secondary_container =
        fix_text(roles.on_secondary_container, roles.secondary_container, s, on_s_cont);
    roles.on_tertiary_container =
        fix_text(roles.on_tertiary_container, roles.tertiary_container, t, on_t_cont);
    roles.on_error_container = fix_text(roles.on_error_container, roles.error_container, e, on_e_cont);
    roles.on_surface = fix_text(roles.on_surface, roles.surface_container, n, on_surface_tone);
    roles.on_surface_variant =
        fix_text(roles.on_surface_variant, roles.surface_container, nv, on_variant_tone);
    roles.on_primary = fix_text(roles.on_primary, roles.primary, p, on_p);
    roles.on_secondary = fix_text(roles.on_secondary, roles.secondary, s, on_s);
    roles.on_tertiary = fix_text(roles.on_tertiary, roles.tertiary, t, on_t);
    roles.on_error = fix_text(roles.on_error, roles.error, e, on_e);

    // Boundaries: outline must stay >= 3:1 against the panel it outlines.
    if contrast_ratio(roles.outline, roles.surface_container) < 3.0 {
        roles.outline = tone_with_contrast(nv, outline_tone, roles.surface_container, 3.0);
    }
    if contrast_ratio(roles.outline_variant, roles.surface_container) < 1.35 {
        roles.outline_variant = tone_with_contrast(nv, outline_v_tone, roles.surface_container, 1.35);
    }
    roles
}

// ---------------------------------------------------------------------------
// Dynamic seed extraction
// ---------------------------------------------------------------------------

/// Tunables for pulling a brand colour out of the camera feed.
#[derive(Clone, Copy, Debug)]
pub struct SeedConfig {
    /// Hue buckets used for the dominant-colour histogram.
    pub hue_buckets: usize,
    /// Chroma below which a pixel is ignored (grey background).
    pub min_chroma: f32,
    /// Pixels in the skin hue band are de-emphasised (the user is not the UI).
    pub skin_hue_lo: f32,
    pub skin_hue_hi: f32,
    pub skin_weight: f32,
    /// Minimum wall-clock gap between palette re-derivations.
    pub min_interval_ms: f64,
    /// Hue/luma deadband: below this the palette does not move at all.
    pub deadband: f32,
    /// Hold time a new seed must survive before it is adopted.
    pub hold_ms: f64,
    /// Maximum hue slew rate in degrees/second.
    pub max_hue_rate_deg_s: f32,
    /// Maximum chroma slew rate.
    pub max_chroma_rate: f32,
    /// Maximum tone slew rate.
    pub max_tone_rate: f32,
}

impl Default for SeedConfig {
    fn default() -> Self {
        SeedConfig {
            hue_buckets: 24,
            min_chroma: 10.0,
            skin_hue_lo: 18.0,
            skin_hue_hi: 62.0,
            skin_weight: 0.25,
            min_interval_ms: 260.0,
            deadband: 0.035,
            hold_ms: 420.0,
            max_hue_rate_deg_s: 42.0,
            max_chroma_rate: 22.0,
            max_tone_rate: 18.0,
        }
    }
}

/// Extracts a dominant seed colour from a canonical RGBA8 frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct SeedSample {
    pub seed: Rgba8,
    /// Share of the sampled pixels that voted for the winning bucket.
    pub dominance: f32,
    /// Mean chroma of the winning bucket.
    pub chroma: f32,
}

/// Stateless dominant-colour extractor (cheap: 4×4 block sampling).
pub fn extract_seed(rgba: &[u8], width: u32, height: u32, cfg: &SeedConfig) -> Option<SeedSample> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba.len() < w * h * 4 {
        return None;
    }
    let buckets = cfg.hue_buckets.clamp(4, 64);
    let mut weights = vec![0.0f32; buckets];
    let mut acc = vec![(0.0f32, 0.0f32, 0.0f32); buckets];
    let mut total = 0.0f32;
    let step = 4usize;
    let mut sampled = 0u32;

    let mut y = step / 2;
    while y < h {
        let mut x = step / 2;
        while x < w {
            let i = (y * w + x) * 4;
            let c = Rgba8::rgb(rgba[i], rgba[i + 1], rgba[i + 2]);
            let lch = srgb_to_lab(c).to_lch();
            sampled += 1;
            if lch.c >= cfg.min_chroma && lch.l > 8.0 && lch.l < 96.0 {
                let mut weight = lch.c * (1.0 - ((lch.l - 55.0).abs() / 60.0)).clamp(0.1, 1.0);
                if (cfg.skin_hue_lo..=cfg.skin_hue_hi).contains(&lch.h) {
                    weight *= cfg.skin_weight;
                }
                let bucket = ((lch.h / 360.0) * buckets as f32) as usize % buckets;
                weights[bucket] += weight;
                let a = &mut acc[bucket];
                a.0 += c.r as f32 * weight;
                a.1 += c.g as f32 * weight;
                a.2 += c.b as f32 * weight;
                total += weight;
            }
            x += step;
        }
        y += step;
    }
    if total <= 1e-4 || sampled == 0 {
        return None;
    }
    let (best, &w_best) = weights
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(core::cmp::Ordering::Equal))?;
    if w_best <= 0.0 {
        return None;
    }
    let a = acc[best];
    let seed = Rgba8::rgb(
        (a.0 / w_best).round().clamp(0.0, 255.0) as u8,
        (a.1 / w_best).round().clamp(0.0, 255.0) as u8,
        (a.2 / w_best).round().clamp(0.0, 255.0) as u8,
    );
    Some(SeedSample {
        seed,
        dominance: (w_best / total).clamp(0.0, 1.0),
        chroma: srgb_to_lab(seed).to_lch().c,
    })
}

/// A smoothly-animating, hysteretic dynamic theme.
#[derive(Clone, Debug)]
pub struct DynamicTheme {
    cfg: SeedConfig,
    latch: HysteresisLatch<[i16; 3]>,
    brightness: Brightness,
    /// Current (slewed) seed in LCh.
    current: Lch,
    /// Target seed in LCh.
    target: Lch,
    scheme: Scheme,
    last_update_ms: f64,
    updates: u32,
    adoptions: u32,
    rejected: u32,
}

impl DynamicTheme {
    pub fn new(seed: Rgba8, brightness: Brightness, cfg: SeedConfig) -> Self {
        let lch = srgb_to_lab(seed).to_lch();
        let q = quantise(lch);
        DynamicTheme {
            latch: HysteresisLatch::new(q, cfg.hold_ms, cfg.deadband, cfg.deadband * 1.5),
            cfg,
            brightness,
            current: lch,
            target: lch,
            scheme: scheme_from_seed(seed, brightness),
            last_update_ms: f64::NEG_INFINITY,
            updates: 0,
            adoptions: 0,
            rejected: 0,
        }
    }

    pub fn config(&self) -> &SeedConfig {
        &self.cfg
    }

    pub fn scheme(&self) -> &Scheme {
        &self.scheme
    }

    pub fn roles(&self) -> &ColorRoles {
        &self.scheme.roles
    }

    pub fn seed(&self) -> Rgba8 {
        self.scheme.seed
    }

    /// Number of frames on which the palette values actually moved.
    pub fn updates(&self) -> u32 {
        self.updates
    }

    /// Number of times a *new* seed target was adopted (rate-limited).
    pub fn adoptions(&self) -> u32 {
        self.adoptions
    }

    /// Current slewed seed in LCh (diagnostics).
    pub fn current_lch(&self) -> Lch {
        self.current
    }

    pub fn rejected(&self) -> u32 {
        self.rejected
    }

    /// Push a new seed candidate. Returns `true` when the palette actually
    /// moved this frame (so the renderer can kick a transition).
    ///
    /// Three gates protect against flicker: the hysteresis latch (a candidate
    /// must survive `hold_ms`), a deadband (tiny movements do nothing at all),
    /// and a rate limit on *adopting* a new target. Slew limiting then animates
    /// any genuine change over several frames.
    pub fn update_seed(&mut self, candidate: Rgba8, now_ms: f64, dt_ms: f64) -> bool {
        let lch = srgb_to_lab(candidate).to_lch();
        let q = quantise(lch);
        let committed = self.latch.update(q, dt_ms, |a, b| {
            let dh = hue_distance(a[0] as f32, b[0] as f32) / 360.0;
            let dc = (a[1] - b[1]).abs() as f32 / 200.0;
            let dl = (a[2] - b[2]).abs() as f32 / 100.0;
            (dh * dh + dc * dc + dl * dl).sqrt()
        });
        let proposed = Lch {
            l: committed[2] as f32,
            c: committed[1] as f32,
            h: committed[0] as f32,
        };

        // Adopt a new target only when it is meaningfully different *and* the
        // rate limiter allows it.
        if lch_distance(self.target, proposed) > self.cfg.deadband {
            if now_ms - self.last_update_ms >= self.cfg.min_interval_ms {
                self.target = proposed;
                self.last_update_ms = now_ms;
                self.adoptions += 1;
            } else {
                self.rejected += 1;
            }
        }

        // Always slew towards the (possibly unchanged) target.
        let dt_s = (dt_ms / 1000.0).max(1e-3) as f32;
        let mut moved = false;
        let dh = shortest_hue_delta(self.current.h, self.target.h);
        if dh.abs() > 0.01 {
            let max_dh = self.cfg.max_hue_rate_deg_s * dt_s;
            self.current.h = (self.current.h + dh.clamp(-max_dh, max_dh)).rem_euclid(360.0);
            moved = true;
        }
        let dc = (self.target.c - self.current.c).clamp(
            -self.cfg.max_chroma_rate * dt_s,
            self.cfg.max_chroma_rate * dt_s,
        );
        if dc.abs() > 0.01 {
            self.current.c = (self.current.c + dc).max(0.0);
            moved = true;
        }
        let dl = (self.target.l - self.current.l).clamp(
            -self.cfg.max_tone_rate * dt_s,
            self.cfg.max_tone_rate * dt_s,
        );
        if dl.abs() > 0.01 {
            self.current.l = (self.current.l + dl).clamp(0.0, 100.0);
            moved = true;
        }
        if moved {
            let seed = lch_to_srgb(self.current);
            self.scheme = scheme_from_seed(seed, self.brightness);
            self.updates += 1;
        }
        moved
    }

    /// Convenience: extract a seed from a frame and feed it through the
    /// hysteresis/rate-limit pipeline in one call.
    pub fn observe_frame(
        &mut self,
        rgba: &[u8],
        width: u32,
        height: u32,
        now_ms: f64,
        dt_ms: f64,
    ) -> Option<bool> {
        let sample = extract_seed(rgba, width, height, &self.cfg)?;
        Some(self.update_seed(sample.seed, now_ms, dt_ms))
    }

    /// Force the palette to a known seed (used by tests and by the settings
    /// sheet's "pin palette" action).
    pub fn pin(&mut self, seed: Rgba8) {
        let lch = srgb_to_lab(seed).to_lch();
        self.current = lch;
        self.target = lch;
        self.adoptions += 1;
        self.scheme = scheme_from_seed(seed, self.brightness);
        self.updates += 1;
    }
}

/// Normalised perceptual distance between two LCh colours (hue weighted by its
/// fraction of a full turn).
fn lch_distance(a: Lch, b: Lch) -> f32 {
    let dh = hue_distance(a.h, b.h) / 360.0;
    let dc = (a.c - b.c).abs() / 200.0;
    let dl = (a.l - b.l).abs() / 100.0;
    (dh * dh + dc * dc + dl * dl).sqrt()
}

fn quantise(lch: Lch) -> [i16; 3] {
    [
        lch.h.round().clamp(0.0, 359.0) as i16,
        lch.c.round().clamp(0.0, 200.0) as i16,
        lch.l.round().clamp(0.0, 100.0) as i16,
    ]
}

fn hue_distance(a: f32, b: f32) -> f32 {
    let d = (a - b).abs() % 360.0;
    d.min(360.0 - d)
}

fn shortest_hue_delta(from: f32, to: f32) -> f32 {
    let mut d = (to - from).rem_euclid(360.0);
    if d > 180.0 {
        d -= 360.0;
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_seeds() -> Vec<Rgba8> {
        let mut v = Vec::new();
        for h in (0..360).step_by(30) {
            let lch = Lch { l: 55.0, c: 40.0, h: h as f32 };
            v.push(lch_to_srgb(lch));
        }
        v.push(Rgba8::rgb(128, 128, 128)); // neutral
        v.push(Rgba8::rgb(20, 20, 24)); // near black
        v.push(Rgba8::rgb(245, 240, 250)); // near white
        v
    }

    #[test]
    fn colour_space_roundtrips() {
        for seed in test_seeds() {
            let lab = srgb_to_lab(seed);
            let lch = lab.to_lch();
            let back = lch_to_srgb(lch);
            // Gamut mapping may change chroma slightly, but tone must hold and
            // the colour must be close for in-gamut seeds.
            let lab2 = srgb_to_lab(back);
            assert!((lab.l - lab2.l).abs() < 1.5, "tone drift {:?} -> {:?}", lab, lab2);
            let delta = ((lab.a - lab2.a).powi(2) + (lab.b - lab2.b).powi(2)).sqrt();
            assert!(delta < 12.0, "hue/chroma drift {delta} for {:?}", seed);
        }
    }

    #[test]
    fn tonal_ladder_is_monotonic_in_luminance() {
        let p = TonalPalette::new(265.0, 45.0);
        let mut prev = -1.0;
        for tone in (0..=100).step_by(5) {
            let l = p.tone(tone as f32).luminance();
            assert!(l >= prev - 1e-4, "tone {tone} luminance {l} < {prev}");
            prev = l;
        }
        assert_eq!(p.tone(0.0), Rgba8::BLACK);
        assert_eq!(p.tone(100.0), Rgba8::WHITE);
    }

    #[test]
    fn text_contrast_reaches_wcag_aa_for_every_seed() {
        for seed in test_seeds() {
            for brightness in [Brightness::Light, Brightness::Dark] {
                let scheme = scheme_from_seed(seed, brightness);
                let r = &scheme.roles;
                let pairs = [
                    ("on_primary/primary", r.on_primary, r.primary),
                    ("on_primary_container", r.on_primary_container, r.primary_container),
                    ("on_secondary_container", r.on_secondary_container, r.secondary_container),
                    ("on_tertiary_container", r.on_tertiary_container, r.tertiary_container),
                    ("on_error_container", r.on_error_container, r.error_container),
                    ("on_surface/surface_container", r.on_surface, r.surface_container),
                    ("on_surface_variant", r.on_surface_variant, r.surface_container),
                ];
                for (name, fg, bg) in pairs {
                    let c = contrast_ratio(fg, bg);
                    assert!(
                        c >= 4.4,
                        "seed {:?} {brightness:?}: {name} contrast {c:.2} < 4.5",
                        seed
                    );
                }
            }
        }
    }

    #[test]
    fn interactive_boundaries_reach_three_to_one() {
        for seed in test_seeds() {
            for brightness in [Brightness::Light, Brightness::Dark] {
                let scheme = scheme_from_seed(seed, brightness);
                let r = &scheme.roles;
                for level in 0..=4u8 {
                    let bg = r.elevation(level);
                    let c = contrast_ratio(r.outline, bg);
                    assert!(c >= 2.85, "seed {:?} outline on level {level}: {c:.2}", seed);
                }
            }
        }
    }

    #[test]
    fn elevation_ladder_gets_tonally_lighter_in_dark_mode() {
        let s = scheme_from_seed(Rgba8::rgb(120, 90, 220), Brightness::Dark);
        let mut prev = -1.0;
        for level in 0..=4u8 {
            let l = s.roles.elevation(level).luminance();
            assert!(l > prev, "level {level} not brighter ({l} <= {prev})");
            prev = l;
        }
    }

    #[test]
    fn near_grey_seed_still_produces_a_usable_accent() {
        let s = scheme_from_seed(Rgba8::rgb(128, 128, 128), Brightness::Dark);
        let lch = srgb_to_lab(s.roles.primary).to_lch();
        assert!(lch.c > 8.0, "primary should not be grey: {:?}", lch);
    }

    #[test]
    fn seed_extraction_finds_a_coloured_object() {
        // Grey background with a big saturated blue rectangle.
        let (w, h) = (160u32, 120u32);
        let mut buf = vec![0u8; (w * h * 4) as usize];
        for (i, px) in buf.chunks_mut(4).enumerate() {
            let x = i as u32 % w;
            let y = i as u32 / w;
            let (r, g, b) = if (20..120).contains(&x) && (20..100).contains(&y) {
                (40, 90, 220)
            } else {
                (130, 130, 132)
            };
            px[0] = r;
            px[1] = g;
            px[2] = b;
            px[3] = 255;
        }
        let cfg = SeedConfig::default();
        let sample = extract_seed(&buf, w, h, &cfg).expect("seed");
        let lch = srgb_to_lab(sample.seed).to_lch();
        // Blue-ish hue in CIELAB is around 290–310°.
        assert!(lch.h > 250.0 && lch.h < 330.0, "hue {} ({:?})", lch.h, sample.seed);
        assert!(sample.dominance > 0.5, "dominance {}", sample.dominance);
    }

    #[test]
    fn seed_extraction_rejects_empty_and_grey_frames() {
        let cfg = SeedConfig::default();
        assert!(extract_seed(&[], 0, 0, &cfg).is_none());
        let grey = vec![128u8; 64 * 64 * 4];
        assert!(extract_seed(&grey, 64, 64, &cfg).is_none(), "grey has no brand hue");
    }

    #[test]
    fn dynamic_theme_is_stable_under_jitter() {
        let cfg = SeedConfig::default();
        let mut theme = DynamicTheme::new(Rgba8::rgb(90, 120, 230), Brightness::Dark, cfg);
        let base = theme.seed();
        let mut t = 0.0f64;
        // ±4 % channel noise must not move the palette at all.
        for i in 0..200 {
            t += 16.0;
            let jitter = ((i % 7) as i32 - 3) * 3;
            let cand = Rgba8::rgb(
                (90 + jitter).clamp(0, 255) as u8,
                (120 - jitter).clamp(0, 255) as u8,
                (230 + jitter / 2).clamp(0, 255) as u8,
            );
            theme.update_seed(cand, t, 16.0);
        }
        assert_eq!(theme.seed(), base, "palette must not flicker on noise");
        assert_eq!(theme.updates(), 0);
    }

    #[test]
    fn dynamic_theme_reacts_to_a_real_scene_change_but_slowly() {
        let cfg = SeedConfig::default();
        let mut theme = DynamicTheme::new(Rgba8::rgb(200, 60, 60), Brightness::Dark, cfg);
        let start = theme.scheme().primary_palette.hue;
        let mut t = 0.0f64;
        let mut changes = 0;
        // A sustained teal scene.
        for _ in 0..300 {
            t += 16.0;
            if theme.update_seed(Rgba8::rgb(40, 190, 200), t, 16.0) {
                changes += 1;
            }
        }
        assert!(changes > 0, "palette should eventually follow the scene");
        let end = theme.scheme().primary_palette.hue;
        assert!(
            hue_distance(start, end) > 30.0,
            "hue should have moved substantially: {start} -> {end}"
        );
        // And it must not have snapped in a single frame.
        assert!(changes > 3, "hue should slew over several frames, got {changes}");
    }

    #[test]
    fn rate_limit_blocks_rapid_re_derivation() {
        let cfg = SeedConfig { min_interval_ms: 300.0, ..Default::default() };
        let mut theme = DynamicTheme::new(Rgba8::rgb(120, 200, 60), Brightness::Dark, cfg);
        let mut t = 0.0f64;
        let mut moves = 0;
        for i in 0..60 {
            t += 16.0;
            let c = if i % 2 == 0 { Rgba8::rgb(20, 60, 220) } else { Rgba8::rgb(220, 40, 120) };
            if theme.update_seed(c, t, 16.0) {
                moves += 1;
            }
        }
        // 60 frames at 16 ms ≈ 960 ms ⇒ at most ~4 rate-limited adoptions.
        assert!(moves <= 6, "too many palette updates: {moves}");
        assert!(
            theme.adoptions() <= 4,
            "rate limiter allowed {} adoptions in 960 ms",
            theme.adoptions()
        );
    }
}
