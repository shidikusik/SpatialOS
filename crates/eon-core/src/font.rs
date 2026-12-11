//! Embedded geometric display face + SDF atlas builder + text layout.
//!
//! Why a stroke font instead of an embedded TTF?
//!
//! * Zero binary assets and zero licensing questions — the whole face is a few
//!   kilobytes of `const` polylines compiled into the binary.
//! * Weight is a *continuous* parameter (stroke width), which is what the M3
//!   typography hierarchy needs for display/headline/title/body/label.
//! * The SDF is generated once at start-up from the same polylines, so text
//!   stays crisp at any distance and any panel scale.
//!
//! Glyph design: a warm geometric grotesque in the spirit of Roboto, drawn on a
//! 0.6 em advance with the cap line at `y = 0`, the baseline at
//! [`BASELINE_EM`] and descenders to 1.0 em. Lowercase is rendered as *small
//! caps* (a deliberate typographic choice for a heads-up shell: it keeps short
//! labels legible at 1 m and avoids a second alphabet of half-designed shapes).

use crate::material::{TypeStyle, Weight};

/// Cap height in em units.
pub const CAP_HEIGHT_EM: f32 = 0.72;
/// Baseline offset from the top of the em box.
pub const BASELINE_EM: f32 = 0.72;
/// Small-cap scale used for lowercase input.
pub const SMALL_CAP_SCALE: f32 = 0.74;

/// One glyph: advance width (em) plus polylines in em units.
pub struct Glyph {
    pub advance: f32,
    pub strokes: &'static [&'static [(f32, f32)]],
}

macro_rules! glyph {
    ($adv:expr, $($stroke:expr),* $(,)?) => {
        Glyph { advance: $adv, strokes: &[$($stroke),*] }
    };
}
macro_rules! p {
    ($($x:expr, $y:expr);* $(;)?) => {
        &[$(($x as f32, $y as f32)),*]
    };
}

// Advance widths: letters 0.58 em, digits 0.58 em (tabular by construction),
// punctuation narrower.
const ADV_LETTER: f32 = 0.58;
const ADV_DIGIT: f32 = 0.58;
const ADV_NARROW: f32 = 0.34;
const ADV_SPACE: f32 = 0.28;

static GLYPHS: &[Glyph] = &[
    // 32 ' '
    glyph!(ADV_SPACE,),
    // 33 '!'
    glyph!(ADV_NARROW, p!(0.17,0.0; 0.17,0.48), p!(0.17,0.66; 0.17,0.70)),
    // 34 '"'
    glyph!(ADV_NARROW, p!(0.10,0.0; 0.10,0.16), p!(0.24,0.0; 0.24,0.16)),
    // 35 '#'
    glyph!(ADV_LETTER, p!(0.16,0.12; 0.10,0.62), p!(0.38,0.12; 0.32,0.62),
        p!(0.04,0.26; 0.46,0.26), p!(0.02,0.44; 0.44,0.44)),
    // 36 '$'
    glyph!(ADV_LETTER, p!(0.48,0.12; 0.34,0.02; 0.16,0.02; 0.05,0.14; 0.08,0.30; 0.24,0.36;
        0.41,0.42; 0.50,0.56; 0.44,0.68; 0.26,0.72; 0.08,0.64),
        p!(0.27,0.86; 0.27,0.94)),
    // 37 '%'
    glyph!(ADV_LETTER, p!(0.46,0.02; 0.06,0.70),
        p!(0.12,0.06; 0.20,0.06; 0.20,0.16; 0.12,0.16; 0.12,0.06),
        p!(0.34,0.54; 0.42,0.54; 0.42,0.64; 0.34,0.64; 0.34,0.54)),
    // 38 '&'
    glyph!(ADV_LETTER, p!(0.50,0.72; 0.14,0.36; 0.10,0.20; 0.20,0.04; 0.34,0.06; 0.38,0.20;
        0.28,0.36; 0.10,0.50; 0.10,0.62; 0.20,0.72; 0.30,0.66)),
    // 39 '\''
    glyph!(ADV_NARROW, p!(0.17,0.0; 0.17,0.16)),
    // 40 '('
    glyph!(ADV_NARROW, p!(0.28,0.0; 0.12,0.22; 0.12,0.52; 0.28,0.74)),
    // 41 ')'
    glyph!(ADV_NARROW, p!(0.06,0.0; 0.22,0.22; 0.22,0.52; 0.06,0.74)),
    // 42 '*'
    glyph!(ADV_LETTER, p!(0.24,0.08; 0.24,0.30), p!(0.06,0.14; 0.42,0.24),
        p!(0.42,0.14; 0.06,0.24)),
    // 43 '+'
    glyph!(ADV_LETTER, p!(0.24,0.18; 0.24,0.54), p!(0.06,0.36; 0.42,0.36)),
    // 44 ','
    glyph!(ADV_NARROW, p!(0.18,0.64; 0.14,0.78)),
    // 45 '-'
    glyph!(ADV_LETTER, p!(0.08,0.38; 0.44,0.38)),
    // 46 '.'
    glyph!(ADV_NARROW, p!(0.16,0.66; 0.16,0.70)),
    // 47 '/'
    glyph!(ADV_LETTER, p!(0.06,0.74; 0.46,-0.02)),
    // 48 '0'
    glyph!(ADV_DIGIT, p!(0.15,0.02; 0.37,0.02; 0.50,0.20; 0.50,0.52; 0.37,0.70; 0.15,0.70;
        0.02,0.52; 0.02,0.20; 0.15,0.02)),
    // 49 '1'
    glyph!(ADV_DIGIT, p!(0.14,0.16; 0.32,0.02; 0.32,0.70), p!(0.12,0.70; 0.48,0.70)),
    // 50 '2'
    glyph!(ADV_DIGIT, p!(0.05,0.16; 0.17,0.02; 0.35,0.02; 0.48,0.16; 0.46,0.32; 0.05,0.70;
        0.50,0.70)),
    // 51 '3'
    glyph!(ADV_DIGIT, p!(0.05,0.10; 0.18,0.0; 0.36,0.0; 0.47,0.12; 0.44,0.28; 0.30,0.34;
        0.47,0.44; 0.50,0.60; 0.36,0.72; 0.16,0.72; 0.05,0.62)),
    // 52 '4'
    glyph!(ADV_DIGIT, p!(0.38,0.70; 0.38,0.0; 0.04,0.48; 0.50,0.48)),
    // 53 '5'
    glyph!(ADV_DIGIT, p!(0.47,0.0; 0.11,0.0; 0.07,0.30; 0.27,0.26; 0.45,0.36; 0.50,0.54;
        0.37,0.70; 0.15,0.70; 0.05,0.62)),
    // 54 '6'
    glyph!(ADV_DIGIT, p!(0.45,0.06; 0.31,0.0; 0.16,0.06; 0.06,0.26; 0.04,0.54; 0.16,0.70;
        0.34,0.72; 0.47,0.60; 0.45,0.44; 0.31,0.34; 0.13,0.36; 0.05,0.46)),
    // 55 '7'
    glyph!(ADV_DIGIT, p!(0.03,0.0; 0.50,0.0; 0.22,0.70)),
    // 56 '8'
    glyph!(ADV_DIGIT, p!(0.26,0.32; 0.08,0.22; 0.08,0.08; 0.26,0.0; 0.44,0.08; 0.44,0.22;
        0.26,0.32; 0.06,0.46; 0.06,0.62; 0.26,0.72; 0.46,0.62; 0.46,0.46; 0.26,0.32)),
    // 57 '9'
    glyph!(ADV_DIGIT, p!(0.47,0.26; 0.39,0.36; 0.21,0.38; 0.06,0.26; 0.08,0.10; 0.24,0.0;
        0.40,0.06; 0.47,0.24; 0.45,0.54; 0.33,0.70; 0.17,0.72; 0.05,0.64)),
    // 58 ':'
    glyph!(ADV_NARROW, p!(0.17,0.30; 0.17,0.34), p!(0.17,0.66; 0.17,0.70)),
    // 59 ';'
    glyph!(ADV_NARROW, p!(0.17,0.30; 0.17,0.34), p!(0.18,0.64; 0.14,0.78)),
    // 60 '<'
    glyph!(ADV_NARROW, p!(0.30,0.12; 0.08,0.34; 0.30,0.56)),
    // 61 '='
    glyph!(ADV_LETTER, p!(0.08,0.26; 0.44,0.26), p!(0.08,0.46; 0.44,0.46)),
    // 62 '>'
    glyph!(ADV_NARROW, p!(0.08,0.12; 0.30,0.34; 0.08,0.56)),
    // 63 '?'
    glyph!(ADV_LETTER, p!(0.06,0.16; 0.18,0.02; 0.36,0.02; 0.48,0.18; 0.42,0.34; 0.28,0.42;
        0.28,0.52), p!(0.28,0.66; 0.28,0.70)),
    // 64 '@'
    glyph!(ADV_LETTER, p!(0.48,0.56; 0.38,0.66; 0.20,0.66; 0.08,0.52; 0.08,0.28; 0.20,0.12;
        0.42,0.12; 0.52,0.24), p!(0.34,0.24; 0.24,0.28; 0.24,0.44; 0.34,0.48; 0.44,0.40;
        0.42,0.24; 0.44,0.56)),
    // 65 'A'
    glyph!(ADV_LETTER, p!(0.0,0.72; 0.29,0.0; 0.58,0.72), p!(0.12,0.44; 0.46,0.44)),
    // 66 'B'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.0,0.72),
        p!(0.0,0.0; 0.36,0.0; 0.47,0.10; 0.47,0.24; 0.36,0.34; 0.0,0.34),
        p!(0.36,0.34; 0.50,0.44; 0.50,0.62; 0.40,0.72; 0.0,0.72)),
    // 67 'C'
    glyph!(ADV_LETTER, p!(0.52,0.14; 0.38,0.02; 0.18,0.02; 0.04,0.18; 0.04,0.54; 0.18,0.70;
        0.38,0.70; 0.52,0.58)),
    // 68 'D'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.0,0.72),
        p!(0.0,0.0; 0.30,0.0; 0.50,0.18; 0.50,0.54; 0.30,0.72; 0.0,0.72)),
    // 69 'E'
    glyph!(ADV_LETTER, p!(0.50,0.0; 0.0,0.0; 0.0,0.72; 0.50,0.72), p!(0.0,0.36; 0.38,0.36)),
    // 70 'F'
    glyph!(ADV_LETTER, p!(0.50,0.0; 0.0,0.0; 0.0,0.72), p!(0.0,0.36; 0.38,0.36)),
    // 71 'G'
    glyph!(ADV_LETTER, p!(0.52,0.14; 0.38,0.02; 0.18,0.02; 0.04,0.18; 0.04,0.54; 0.18,0.70;
        0.38,0.70; 0.52,0.58; 0.52,0.40; 0.30,0.40)),
    // 72 'H'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.0,0.72), p!(0.52,0.0; 0.52,0.72), p!(0.0,0.36; 0.52,0.36)),
    // 73 'I'
    glyph!(ADV_NARROW, p!(0.17,0.0; 0.17,0.72), p!(0.04,0.0; 0.30,0.0),
        p!(0.04,0.72; 0.30,0.72)),
    // 74 'J'
    glyph!(ADV_LETTER, p!(0.44,0.0; 0.44,0.56; 0.34,0.70; 0.16,0.70; 0.05,0.58)),
    // 75 'K'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.0,0.72), p!(0.50,0.0; 0.0,0.42),
        p!(0.18,0.26; 0.52,0.72)),
    // 76 'L'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.0,0.72; 0.48,0.72)),
    // 77 'M'
    glyph!(ADV_LETTER, p!(0.0,0.72; 0.0,0.0; 0.26,0.44; 0.52,0.0; 0.52,0.72)),
    // 78 'N'
    glyph!(ADV_LETTER, p!(0.0,0.72; 0.0,0.0; 0.52,0.72; 0.52,0.0)),
    // 79 'O'
    glyph!(ADV_LETTER, p!(0.17,0.02; 0.37,0.02; 0.52,0.20; 0.52,0.52; 0.37,0.70; 0.17,0.70;
        0.02,0.52; 0.02,0.20; 0.17,0.02)),
    // 80 'P'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.0,0.72),
        p!(0.0,0.0; 0.38,0.0; 0.50,0.12; 0.50,0.28; 0.38,0.40; 0.0,0.40)),
    // 81 'Q'
    glyph!(ADV_LETTER, p!(0.17,0.02; 0.37,0.02; 0.52,0.20; 0.52,0.52; 0.37,0.70; 0.17,0.70;
        0.02,0.52; 0.02,0.20; 0.17,0.02), p!(0.34,0.52; 0.52,0.74)),
    // 82 'R'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.0,0.72),
        p!(0.0,0.0; 0.38,0.0; 0.50,0.12; 0.50,0.28; 0.38,0.40; 0.0,0.40),
        p!(0.26,0.40; 0.52,0.72)),
    // 83 'S'
    glyph!(ADV_LETTER, p!(0.50,0.12; 0.36,0.02; 0.16,0.02; 0.04,0.14; 0.07,0.30; 0.23,0.36;
        0.41,0.42; 0.50,0.56; 0.44,0.68; 0.26,0.72; 0.08,0.64)),
    // 84 'T'
    glyph!(ADV_LETTER, p!(0.26,0.0; 0.26,0.72), p!(0.0,0.0; 0.52,0.0)),
    // 85 'U'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.0,0.56; 0.15,0.70; 0.37,0.70; 0.52,0.56; 0.52,0.0)),
    // 86 'V'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.26,0.72; 0.52,0.0)),
    // 87 'W'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.13,0.72; 0.26,0.26; 0.39,0.72; 0.52,0.0)),
    // 88 'X'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.52,0.72), p!(0.52,0.0; 0.0,0.72)),
    // 89 'Y'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.26,0.36; 0.52,0.0), p!(0.26,0.36; 0.26,0.72)),
    // 90 'Z'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.52,0.0; 0.0,0.72; 0.52,0.72)),
    // 91 '['
    glyph!(ADV_NARROW, p!(0.30,0.0; 0.10,0.0; 0.10,0.74; 0.30,0.74)),
    // 92 '\'
    glyph!(ADV_LETTER, p!(0.06,-0.02; 0.46,0.74)),
    // 93 ']'
    glyph!(ADV_NARROW, p!(0.04,0.0; 0.24,0.0; 0.24,0.74; 0.04,0.74)),
    // 94 '^'
    glyph!(ADV_LETTER, p!(0.08,0.30; 0.26,0.06; 0.44,0.30)),
    // 95 '_'
    glyph!(ADV_LETTER, p!(0.02,0.78; 0.52,0.78)),
    // 96 '`'
    glyph!(ADV_NARROW, p!(0.08,0.0; 0.18,0.12)),
    // 97 'a' → small cap A
    glyph!(ADV_LETTER, p!(0.0,0.72; 0.29,0.0; 0.58,0.72), p!(0.12,0.44; 0.46,0.44)),
    // 98 'b'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.0,0.72),
        p!(0.0,0.0; 0.36,0.0; 0.47,0.10; 0.47,0.24; 0.36,0.34; 0.0,0.34),
        p!(0.36,0.34; 0.50,0.44; 0.50,0.62; 0.40,0.72; 0.0,0.72)),
    // 99 'c'
    glyph!(ADV_LETTER, p!(0.52,0.14; 0.38,0.02; 0.18,0.02; 0.04,0.18; 0.04,0.54; 0.18,0.70;
        0.38,0.70; 0.52,0.58)),
    // 100 'd'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.0,0.72),
        p!(0.0,0.0; 0.30,0.0; 0.50,0.18; 0.50,0.54; 0.30,0.72; 0.0,0.72)),
    // 101 'e'
    glyph!(ADV_LETTER, p!(0.50,0.0; 0.0,0.0; 0.0,0.72; 0.50,0.72), p!(0.0,0.36; 0.38,0.36)),
    // 102 'f'
    glyph!(ADV_LETTER, p!(0.50,0.0; 0.0,0.0; 0.0,0.72), p!(0.0,0.36; 0.38,0.36)),
    // 103 'g'
    glyph!(ADV_LETTER, p!(0.52,0.14; 0.38,0.02; 0.18,0.02; 0.04,0.18; 0.04,0.54; 0.18,0.70;
        0.38,0.70; 0.52,0.58; 0.52,0.40; 0.30,0.40)),
    // 104 'h'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.0,0.72), p!(0.52,0.0; 0.52,0.72), p!(0.0,0.36; 0.52,0.36)),
    // 105 'i'
    glyph!(ADV_NARROW, p!(0.17,0.0; 0.17,0.72), p!(0.04,0.0; 0.30,0.0),
        p!(0.04,0.72; 0.30,0.72)),
    // 106 'j'
    glyph!(ADV_LETTER, p!(0.44,0.0; 0.44,0.56; 0.34,0.70; 0.16,0.70; 0.05,0.58)),
    // 107 'k'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.0,0.72), p!(0.50,0.0; 0.0,0.42),
        p!(0.18,0.26; 0.52,0.72)),
    // 108 'l'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.0,0.72; 0.48,0.72)),
    // 109 'm'
    glyph!(ADV_LETTER, p!(0.0,0.72; 0.0,0.0; 0.26,0.44; 0.52,0.0; 0.52,0.72)),
    // 110 'n'
    glyph!(ADV_LETTER, p!(0.0,0.72; 0.0,0.0; 0.52,0.72; 0.52,0.0)),
    // 111 'o'
    glyph!(ADV_LETTER, p!(0.17,0.02; 0.37,0.02; 0.52,0.20; 0.52,0.52; 0.37,0.70; 0.17,0.70;
        0.02,0.52; 0.02,0.20; 0.17,0.02)),
    // 112 'p'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.0,0.72),
        p!(0.0,0.0; 0.38,0.0; 0.50,0.12; 0.50,0.28; 0.38,0.40; 0.0,0.40)),
    // 113 'q'
    glyph!(ADV_LETTER, p!(0.17,0.02; 0.37,0.02; 0.52,0.20; 0.52,0.52; 0.37,0.70; 0.17,0.70;
        0.02,0.52; 0.02,0.20; 0.17,0.02), p!(0.34,0.52; 0.52,0.74)),
    // 114 'r'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.0,0.72),
        p!(0.0,0.0; 0.38,0.0; 0.50,0.12; 0.50,0.28; 0.38,0.40; 0.0,0.40),
        p!(0.26,0.40; 0.52,0.72)),
    // 115 's'
    glyph!(ADV_LETTER, p!(0.50,0.12; 0.36,0.02; 0.16,0.02; 0.04,0.14; 0.07,0.30; 0.23,0.36;
        0.41,0.42; 0.50,0.56; 0.44,0.68; 0.26,0.72; 0.08,0.64)),
    // 116 't'
    glyph!(ADV_LETTER, p!(0.26,0.0; 0.26,0.72), p!(0.0,0.0; 0.52,0.0)),
    // 117 'u'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.0,0.56; 0.15,0.70; 0.37,0.70; 0.52,0.56; 0.52,0.0)),
    // 118 'v'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.26,0.72; 0.52,0.0)),
    // 119 'w'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.13,0.72; 0.26,0.26; 0.39,0.72; 0.52,0.0)),
    // 120 'x'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.52,0.72), p!(0.52,0.0; 0.0,0.72)),
    // 121 'y'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.26,0.36; 0.52,0.0), p!(0.26,0.36; 0.26,0.72)),
    // 122 'z'
    glyph!(ADV_LETTER, p!(0.0,0.0; 0.52,0.0; 0.0,0.72; 0.52,0.72)),
    // 123 '{'
    glyph!(ADV_NARROW, p!(0.28,0.0; 0.16,0.10; 0.16,0.34; 0.06,0.40; 0.16,0.46; 0.16,0.64;
        0.28,0.74)),
    // 124 '|'
    glyph!(ADV_NARROW, p!(0.17,-0.04; 0.17,0.80)),
    // 125 '}'
    glyph!(ADV_NARROW, p!(0.06,0.0; 0.18,0.10; 0.18,0.34; 0.28,0.40; 0.18,0.46; 0.18,0.64;
        0.06,0.74)),
    // 126 '~'
    glyph!(ADV_LETTER, p!(0.04,0.32; 0.14,0.26; 0.24,0.32; 0.34,0.38; 0.44,0.32)),
];

/// Fallback glyph (a hollow box) for anything outside ASCII.
pub static FALLBACK_GLYPH: Glyph = Glyph {
    advance: ADV_LETTER,
    strokes: &[
        p!(0.04,0.04; 0.48,0.04; 0.48,0.68; 0.04,0.68; 0.04,0.04),
        p!(0.10,0.10; 0.42,0.62),
    ],
};

/// ASCII index for `ch`, or `None` when it needs the fallback.
#[inline]
pub fn glyph_index(ch: char) -> Option<usize> {
    let c = ch as u32;
    if (32..127).contains(&c) {
        Some((c - 32) as usize)
    } else {
        None
    }
}

/// Look up a glyph (ASCII fast path, fallback otherwise).
pub fn glyph(ch: char) -> &'static Glyph {
    // Lowercase is rendered as small caps of the uppercase form, so map first.
    let c = if ch.is_ascii_lowercase() {
        ch.to_ascii_uppercase()
    } else {
        ch
    };
    match glyph_index(c) {
        Some(i) => &GLYPHS[i],
        None => &FALLBACK_GLYPH,
    }
}

/// Number of glyph cells in the atlas (ASCII 32..127).
pub const GLYPH_COUNT: usize = 95;

/// Whether `ch` is rendered as a small cap (lowercase input).
#[inline]
pub fn is_small_cap(ch: char) -> bool {
    ch.is_ascii_lowercase()
}

// ---------------------------------------------------------------------------
// Distance field generation
// ---------------------------------------------------------------------------

#[inline]
fn distance_to_segment(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let vx = bx - ax;
    let vy = by - ay;
    let wx = px - ax;
    let wy = py - ay;
    let len2 = vx * vx + vy * vy;
    let t = if len2 > 1e-9 { ((wx * vx + wy * vy) / len2).clamp(0.0, 1.0) } else { 0.0 };
    let dx = wx - vx * t;
    let dy = wy - vy * t;
    (dx * dx + dy * dy).sqrt()
}

/// Minimum distance from a point to a glyph's strokes, in em units.
pub fn distance_to_glyph(g: &Glyph, x_em: f32, y_em: f32) -> f32 {
    let mut best = f32::INFINITY;
    for stroke in g.strokes {
        if stroke.len() == 1 {
            let (ax, ay) = stroke[0];
            best = best.min(((x_em - ax).powi(2) + (y_em - ay).powi(2)).sqrt());
            continue;
        }
        for w in stroke.windows(2) {
            let d = distance_to_segment(x_em, y_em, w[0].0, w[0].1, w[1].0, w[1].1);
            if d < best {
                best = d;
            }
        }
    }
    best
}

/// Layout for the SDF atlas texture.
#[derive(Clone, Copy, Debug)]
pub struct AtlasConfig {
    pub cell_px: u32,
    pub cols: u32,
    /// Em size in pixels (cap height ≈ `0.72 * ppem`).
    pub ppem: f32,
    pub weight: Weight,
    /// Distance range encoded by the field, in pixels.
    pub spread_px: f32,
}

impl Default for AtlasConfig {
    fn default() -> Self {
        AtlasConfig { cell_px: 48, cols: 12, ppem: 34.0, weight: Weight::Regular, spread_px: 6.0 }
    }
}

/// A single-channel SDF atlas, ready for an `R8Unorm` texture upload.
#[derive(Clone, Debug)]
pub struct SdfAtlas {
    pub width: u32,
    pub height: u32,
    pub cell_px: u32,
    pub cols: u32,
    pub rows: u32,
    pub ppem: f32,
    pub spread_px: f32,
    pub glyph_count: u32,
    pub data: Vec<u8>,
}

impl SdfAtlas {
    pub fn build(cfg: AtlasConfig) -> Self {
        let cols = cfg.cols.max(1);
        let rows = ((GLYPH_COUNT as u32) + cols - 1) / cols;
        let width = cols * cfg.cell_px;
        let height = rows * cfg.cell_px;
        let mut data = vec![0u8; (width * height) as usize];
        let half_stroke_px = cfg.ppem * cfg.weight.stroke_ratio() * 0.5;
        let pad_px = cfg.cell_px as f32 * 0.08;

        for gi in 0..GLYPH_COUNT {
            let g = &GLYPHS[gi];
            let cx = (gi as u32 % cols) * cfg.cell_px;
            let cy = (gi as u32 / cols) * cfg.cell_px;
            for py in 0..cfg.cell_px {
                for px in 0..cfg.cell_px {
                    // Cell-local pixel → em (origin at the cap line, plus padding).
                    let x_em = (px as f32 + 0.5 - pad_px) / cfg.ppem;
                    let y_em = (py as f32 + 0.5 - pad_px) / cfg.ppem;
                    let d_px = distance_to_glyph(g, x_em, y_em) * cfg.ppem - half_stroke_px;
                    // Encode: 0.5 = edge, ±spread maps to 0..1.
                    let v = (0.5 - d_px / (2.0 * cfg.spread_px)).clamp(0.0, 1.0);
                    let idx = (cy + py) as usize * width as usize + (cx + px) as usize;
                    data[idx] = (v * 255.0).round() as u8;
                }
            }
        }

        SdfAtlas {
            width,
            height,
            cell_px: cfg.cell_px,
            cols,
            rows,
            ppem: cfg.ppem,
            spread_px: cfg.spread_px,
            glyph_count: GLYPH_COUNT as u32,
            data,
        }
    }

    /// UV rect `[u0, v0, u1, v1]` of a glyph cell.
    pub fn uv_rect(&self, glyph: char) -> [f32; 4] {
        let idx = glyph_index(if glyph.is_ascii_lowercase() {
            glyph.to_ascii_uppercase()
        } else {
            glyph
        })
        .unwrap_or(0) as u32;
        let cx = idx % self.cols;
        let cy = idx / self.cols;
        let w = self.width as f32;
        let h = self.height as f32;
        let c = self.cell_px as f32;
        [cx as f32 * c / w, cy as f32 * c / h, (cx as f32 + 1.0) * c / w, (cy as f32 + 1.0) * c / h]
    }

    /// Size of one glyph cell in em units (for quad sizing).
    pub fn cell_size_em(&self) -> f32 {
        self.cell_px as f32 / self.ppem
    }

    /// Padding inside a cell, in em units.
    pub fn padding_em(&self) -> f32 {
        self.cell_px as f32 * 0.08 / self.ppem
    }
}

// ---------------------------------------------------------------------------
// Text layout
// ---------------------------------------------------------------------------

/// One positioned glyph in a laid-out run, in em units relative to the run's
/// top-left origin.
#[derive(Clone, Copy, Debug)]
pub struct PlacedGlyph {
    pub ch: char,
    pub x_em: f32,
    pub y_em: f32,
    /// Uniform scale applied to the cell (small caps shrink lowercase).
    pub scale: f32,
    pub line: u16,
}

/// Result of laying out a string.
#[derive(Clone, Copy, Debug, Default)]
pub struct TextMetrics {
    pub width_em: f32,
    pub height_em: f32,
    pub lines: u16,
    pub glyphs: usize,
    pub truncated: bool,
}

/// Lay out `text` into `out`, wrapping at `max_width_em` (0 = no wrapping).
///
/// Tabular figures: when the style requests them, every digit advances by the
/// same width (`ADV_DIGIT`), so live telemetry never jitters.
pub fn layout_text(
    text: &str,
    style: &TypeStyle,
    max_width_em: f32,
    out: &mut Vec<PlacedGlyph>,
) -> TextMetrics {
    out.clear();
    let tracking_em = if style.size_dp > 0.0 { style.tracking_dp / style.size_dp } else { 0.0 };
    let mut x = 0.0f32;
    let mut line = 0u16;
    let mut widest = 0.0f32;
    let wrap = max_width_em > 0.0;
    let mut truncated = false;

    // Wrap on words: keep the last space so words stay intact.
    let mut word_start_x = 0.0f32;
    let mut word_start_len = 0usize;

    for ch in text.chars() {
        if ch == '\n' {
            widest = widest.max(x);
            x = 0.0;
            line += 1;
            word_start_x = 0.0;
            word_start_len = out.len();
            continue;
        }
        let g = glyph(ch);
        let scale = if is_small_cap(ch) { SMALL_CAP_SCALE } else { 1.0 };
        let advance = g.advance + tracking_em;

        if wrap && x + advance > max_width_em && out.len() > word_start_len {
            // Rewind to the start of the current word and break the line.
            let rewind = &mut out[word_start_len..];
            for p in rewind.iter_mut() {
                p.line = line + 1;
                p.x_em -= word_start_x;
            }
            widest = widest.max(word_start_x);
            x -= word_start_x;
            line += 1;
            word_start_x = 0.0;
            word_start_len = out.len();
        }

        if ch == ' ' {
            word_start_x = x + advance;
            word_start_len = out.len();
            x += advance;
            continue;
        }
        if out.len() >= 4096 {
            truncated = true;
            break;
        }
        out.push(PlacedGlyph { ch, x_em: x, y_em: 0.0, scale, line });
        x += advance;
    }
    widest = widest.max(x);
    let lines = line + 1;
    TextMetrics {
        width_em: widest,
        height_em: lines as f32 * 1.0,
        lines,
        glyphs: out.len(),
        truncated,
    }
}

/// Measure without allocating a placement list.
pub fn measure_text(text: &str, style: &TypeStyle, max_width_em: f32) -> TextMetrics {
    let tracking_em = if style.size_dp > 0.0 { style.tracking_dp / style.size_dp } else { 0.0 };
    let mut x = 0.0f32;
    let mut widest = 0.0f32;
    let mut line = 0u16;
    let mut count = 0usize;
    for ch in text.chars() {
        if ch == '\n' {
            widest = widest.max(x);
            x = 0.0;
            line += 1;
            continue;
        }
        let g = glyph(ch);
        let advance = g.advance + tracking_em;
        if max_width_em > 0.0 && x + advance > max_width_em && x > 0.0 {
            widest = widest.max(x);
            x = 0.0;
            line += 1;
        }
        x += advance;
        if ch != ' ' {
            count += 1;
        }
    }
    widest = widest.max(x);
    TextMetrics {
        width_em: widest,
        height_em: (line + 1) as f32,
        lines: line + 1,
        glyphs: count,
        truncated: false,
    }
}

/// Format a float for telemetry with fixed decimals (never scientific notation,
/// always tabular-friendly).
pub fn format_number(value: f32, decimals: usize) -> String {
    if !value.is_finite() {
        return if value.is_nan() { "n/a".into() } else { "--".into() };
    }
    let neg = value < 0.0;
    let abs = value.abs();
    let scaled = 10f32.powi(decimals as i32);
    let rounded = (abs * scaled).round() / scaled;
    let int = rounded.trunc();
    let frac = ((rounded - int) * scaled).round();
    let mut s = String::new();
    if neg {
        s.push('-');
    }
    let int_u = int as u64;
    s.push_str(&int_u.to_string());
    if decimals > 0 {
        s.push('.');
        let frac_str = (frac as u64).to_string();
        for _ in frac_str.len()..decimals {
            s.push('0');
        }
        s.push_str(&frac_str);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::{type_style, TypeRole};

    #[test]
    fn table_covers_ascii_completely() {
        assert_eq!(GLYPHS.len(), GLYPH_COUNT);
        for c in 32u8..127 {
            let ch = c as char;
            let g = glyph(ch);
            if ch != ' ' {
                assert!(!g.strokes.is_empty(), "glyph {ch:?} has no strokes");
                for stroke in g.strokes {
                    assert!(stroke.len() >= 2, "glyph {ch:?} has a degenerate stroke");
                    for (x, y) in stroke.iter() {
                        assert!(
                            (0.0..=0.7).contains(x) && (-0.1..=1.0).contains(y),
                            "glyph {ch:?} out of em box at ({x}, {y})"
                        );
                    }
                }
            }
            assert!(g.advance > 0.1 && g.advance < 0.8, "glyph {ch:?} advance {}", g.advance);
        }
    }

    #[test]
    fn digits_are_tabular() {
        let mut widths = Vec::new();
        for c in '0'..='9' {
            widths.push(glyph(c).advance);
        }
        let first = widths[0];
        assert!(widths.iter().all(|w| (*w - first).abs() < 1e-6), "digits differ: {widths:?}");
    }

    #[test]
    fn lowercase_renders_as_small_caps_of_uppercase() {
        let a = glyph('a');
        let upper = glyph('A');
        assert_eq!(a.strokes.len(), upper.strokes.len());
        assert!(is_small_cap('a'));
        assert!(!is_small_cap('A'));
    }

    #[test]
    fn distance_field_is_zero_on_a_stroke_and_positive_away() {
        let g = glyph('I'); // vertical stem at x = 0.17
        let on = distance_to_glyph(g, 0.17, 0.4);
        assert!(on < 1e-3, "distance on stroke {on}");
        let off = distance_to_glyph(g, 0.45, 0.4);
        assert!(off > 0.2, "distance away {off}");
    }

    #[test]
    fn atlas_builds_with_ink_and_padding() {
        let atlas = SdfAtlas::build(AtlasConfig::default());
        assert_eq!(atlas.glyph_count as usize, GLYPH_COUNT);
        assert_eq!(atlas.width, atlas.cols * atlas.cell_px);
        assert!(atlas.rows >= 8);
        assert_eq!(atlas.data.len(), (atlas.width * atlas.height) as usize);
        // The field must contain both "inside" (>0.5) and "outside" (<0.5) values.
        let inside = atlas.data.iter().filter(|v| **v > 140).count();
        let outside = atlas.data.iter().filter(|v| **v < 40).count();
        assert!(inside > 500, "not enough ink: {inside}");
        assert!(outside > atlas.data.len() / 4, "not enough empty space: {outside}");
        // Glyph cell UVs are inside [0,1] and ordered.
        let uv = atlas.uv_rect('A');
        assert!(uv[0] < uv[2] && uv[1] < uv[3]);
        assert!((0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[3]));
        // Distinct glyphs land in distinct cells.
        assert_ne!(atlas.uv_rect('A'), atlas.uv_rect('B'));
        assert_eq!(atlas.uv_rect('a'), atlas.uv_rect('A'), "lowercase maps to small cap");
    }

    #[test]
    fn layout_places_glyphs_left_to_right() {
        let style = type_style(TypeRole::LabelLarge);
        let mut out = Vec::new();
        let m = layout_text("EON", &style, 0.0, &mut out);
        assert_eq!(m.glyphs, 3);
        assert_eq!(out.len(), 3);
        assert!(out[0].x_em < out[1].x_em && out[1].x_em < out[2].x_em);
        assert!(m.width_em > 0.5 && m.width_em < 3.0, "width {}", m.width_em);
        assert_eq!(m.lines, 1);
    }

    #[test]
    fn tabular_digits_have_identical_advances_on_screen() {
        let style = type_style(TypeRole::LabelMedium);
        let mut a = Vec::new();
        let mut b = Vec::new();
        layout_text("111", &style, 0.0, &mut a);
        layout_text("888", &style, 0.0, &mut b);
        let da = a[1].x_em - a[0].x_em;
        let db = b[1].x_em - b[0].x_em;
        assert!((da - db).abs() < 1e-5, "digit advances differ: {da} vs {db}");
    }

    #[test]
    fn wrapping_breaks_lines_without_losing_words() {
        let style = type_style(TypeRole::BodyMedium);
        let text = "PINCH HOLD PALM CAMERA";
        let mut out = Vec::new();
        let wide = layout_text(text, &style, 0.0, &mut out);
        assert_eq!(wide.lines, 1);
        let mut wrapped = Vec::new();
        let narrow = layout_text(text, &style, wide.width_em * 0.45, &mut wrapped);
        assert!(narrow.lines >= 2, "expected wrapping, got {} lines", narrow.lines);
        assert!(narrow.width_em <= wide.width_em * 0.45 + 0.4);
        // Every character survived the reflow.
        let count_src = text.chars().filter(|c| *c != ' ').count();
        assert_eq!(wrapped.len(), count_src);
        // Line indices increase.
        assert!(wrapped.last().unwrap().line >= 1);
    }

    #[test]
    fn measure_matches_layout() {
        let style = type_style(TypeRole::TitleMedium);
        let text = "FPS 119.8 / 8.34 MS";
        let mut out = Vec::new();
        let m1 = layout_text(text, &style, 0.0, &mut out);
        let m2 = measure_text(text, &style, 0.0);
        assert_eq!(m1.glyphs, m2.glyphs);
        assert!((m1.width_em - m2.width_em).abs() < 1e-4);
    }

    #[test]
    fn number_formatting_is_tabular_friendly() {
        assert_eq!(format_number(119.84, 2), "119.84");
        assert_eq!(format_number(8.0, 2), "8.00");
        assert_eq!(format_number(0.0, 1), "0.0");
        assert_eq!(format_number(-3.456, 2), "-3.46");
        assert_eq!(format_number(f32::NAN, 1), "n/a");
        assert_eq!(format_number(f32::INFINITY, 1), "--");
        // Never scientific notation.
        for v in [0.0001, 1.5, 12345.678] {
            let s = format_number(v, 2);
            assert!(!s.contains('e') && !s.contains('E'), "{s}");
        }
    }

    #[test]
    fn atlas_encoding_has_a_soft_edge() {
        let atlas = SdfAtlas::build(AtlasConfig::default());
        // Around the middle of a filled glyph there must be mid-tones.
        let mid = atlas.data.iter().filter(|v| (100..=155).contains(*v)).count();
        assert!(mid > 100, "SDF edge band too thin: {mid}");
    }
}
