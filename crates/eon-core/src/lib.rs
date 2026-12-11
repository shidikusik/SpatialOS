//! # `eon-core` — Eon OS Spatial Shell core
//!
//! Everything that can be reasoned about without a GPU, a camera or a sound
//! card lives here, with **zero third-party dependencies**:
//!
//! | module | responsibility |
//! |---|---|
//! | [`geom`] | typed coordinate spaces (`CameraPx`, `NormalizedFrame`, `DisplayNdc`, `WorldSpace`, `PanelLocal`) and the single invertible transform chain |
//! | [`camera`] | capture state machine, stride-aware NV12/YUY2/MJPEG/BGRA→RGBA8 conversion, drop-oldest frame ring |
//! | [`tracking`] | pure-Rust hand segmentation, contour tracing, 21-point landmarks, palm orientation, depth from apparent scale |
//! | [`gesture`] | pinch / air-tap / swipe / grab / hold / rotate / two-hand scale + the launcher chord, with hysteresis, cooldowns and pre-commit feedback |
//! | [`palette`] | Material You tonal palettes, M3 colour roles, WCAG contrast enforcement, dynamic seed extraction with hysteresis |
//! | [`material`] | M3 shape / typography / state-layer / elevation / spring tokens and the SDF maths shared with WGSL |
//! | [`font`] | embedded geometric stroke face, SDF atlas builder, text layout with tabular numerals |
//! | [`shell`] | the spatial window manager and its gesture-only interaction grammar |
//! | [`audio`] | voice synthesis, equal-power panning, distance attenuation, lock-free SPSC queue |
//! | [`sysmon`] | CPU / memory telemetry via FFI on Windows and `/proc` on Linux |
//! | [`diag`] | continuous runtime invariants and the in-world status badge |
//! | [`config`] | the embedded, human-editable configuration format |
//! | [`filter`] | 1€ filter, slew limiters, hysteresis latch, deterministic RNG |

pub mod audio;
pub mod camera;
pub mod config;
pub mod diag;
pub mod filter;
pub mod font;
pub mod geom;
pub mod gesture;
pub mod material;
pub mod palette;
pub mod shell;
pub mod sysmon;
pub mod tracking;

/// Version string shown in the HUD.
pub const VERSION: &str = match option_env!("CARGO_PKG_VERSION") {
    Some(v) => v,
    None => "1.0.0",
};

/// Product name shown in the shell chrome.
pub const PRODUCT: &str = "EON OS SPATIAL";
