//! Build script for the Eon OS Spatial Shell.
//!
//! Responsibilities (all of them compile-time, nothing at run time):
//!
//! * re-run when a shader, asset or the embedded config changes, so
//!   `include_str!`/`include_bytes!` never go stale;
//! * expose build provenance (`EON_BUILD_*`) that the HUD and the inspector
//!   display, so a shipped binary can always be identified;
//! * on Windows, keep the `.exe` free of a console window and DPI-unaware
//!   scaling (the app calls `SetProcessDpiAwarenessContext` at start-up, so no
//!   external manifest file is required).
//!
//! Deliberately dependency-free: no `winres`, no `embed-resource`, no `cc`.

use std::path::Path;
use std::process::Command;

fn main() {
    // --- embedded resources -------------------------------------------------
    let assets = [
        "shaders/scene.wgsl",
        "shaders/passthrough.wgsl",
        "assets/default.toml",
        "assets/README.txt",
    ];
    for a in assets {
        println!("cargo:rerun-if-changed={a}");
    }
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=../eon-core/src");

    // --- provenance ---------------------------------------------------------
    let git = Command::new("git")
        .args(["rev-parse", "--short=8", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unknown".to_string());
    println!("cargo:rustc-env=EON_BUILD_GIT={git}");

    let dirty = Command::new("git")
        .args(["status", "--porcelain", "--untracked-files=no"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| !o.stdout.is_empty())
        .unwrap_or(false);
    println!("cargo:rustc-env=EON_BUILD_DIRTY={}", if dirty { "dirty" } else { "clean" });

    println!("cargo:rustc-env=EON_BUILD_PROFILE={}", std::env::var("PROFILE").unwrap_or_else(|_| "unknown".into()));
    println!(
        "cargo:rustc-env=EON_BUILD_TARGET={}",
        std::env::var("TARGET").unwrap_or_else(|_| "unknown".into())
    );

    // --- platform link hints ------------------------------------------------
    let target = std::env::var("TARGET").unwrap_or_default();
    if target.contains("windows-msvc") {
        // NOTE: the console-less subsystem comes from
        // `#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]`
        // in `main.rs`. Passing a bare `/SUBSYSTEM:WINDOWS` link arg here would
        // also hit the test harness target, where it asks the linker for a
        // `WinMain` that does not exist (LNK2019), so `cargo test -p eon-app`
        // would fail to link. The attribute sets `/ENTRY` correctly and is
        // disabled for debug builds.
        // Large-address awareness for the 64-bit process.
        println!("cargo:rustc-link-arg-bins=/LARGEADDRESSAWARE");
    }

    // Fail early with a readable message if an embedded asset vanished.
    for a in assets {
        if !Path::new(a).exists() {
            panic!("embedded asset missing at build time: {a}");
        }
    }
}
