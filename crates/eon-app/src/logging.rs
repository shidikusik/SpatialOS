//! Minimal, dependency-free logging.
//!
//! The release build has no console (`/SUBSYSTEM:WINDOWS`), so diagnostics go
//! to a log file in the user's local app-data folder *and* to stderr when one
//! exists. Writes are serialised through a single mutex; lines are flushed
//! immediately so a hard crash still leaves the last frames on disk.

use std::fmt::Arguments;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

struct Sink {
    file: Option<File>,
    start: Instant,
    stderr: bool,
}

static SINK: OnceLock<Mutex<Sink>> = OnceLock::new();

/// Directory that holds the log and the optional user config.
pub fn app_data_dir() -> PathBuf {
    if let Ok(local) = std::env::var("LOCALAPPDATA") {
        return PathBuf::from(local).join("EonOS");
    }
    if let Ok(xdg) = std::env::var("XDG_STATE_HOME") {
        return PathBuf::from(xdg).join("eon-os");
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".local/state/eon-os");
    }
    PathBuf::from(".")
}

/// Initialise logging once. Returns the log path when a file was opened.
pub fn init() -> Option<PathBuf> {
    let dir = app_data_dir();
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("eon-os.log");
    let file = OpenOptions::new().create(true).append(true).open(&path).ok();
    let sink = Sink { file, start: Instant::now(), stderr: true };
    let _ = SINK.set(Mutex::new(sink));
    {
        let mut s = lock();
        let wall = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let _ = write!(
            s,
            "\n===== Eon OS Spatial Shell {} ({} {}) start {} =====\n",
            eon_core::VERSION,
            env!("EON_BUILD_GIT"),
            env!("EON_BUILD_PROFILE"),
            wall
        );
    }
    Some(path)
}

fn lock() -> std::sync::MutexGuard<'static, Sink> {
    SINK.get_or_init(|| Mutex::new(Sink { file: None, start: Instant::now(), stderr: true })).lock().unwrap_or_else(|e| e.into_inner())
}

impl Write for Sink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if let Some(f) = self.file.as_mut() {
            f.write_all(buf)?;
            f.flush()?;
        }
        if self.stderr {
            let _ = std::io::stderr().write_all(buf);
        }
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        if let Some(f) = self.file.as_mut() {
            f.flush()?;
        }
        Ok(())
    }
}

/// Write one log line (prefixed with the milliseconds since start).
pub fn write_line(args: Arguments<'_>) {
    let mut s = lock();
    let ms = s.start.elapsed().as_secs_f64() * 1000.0;
    let _ = writeln!(s, "[{:9.3}] {}", ms, args);
}

/// Log a line: `logln!("camera {} opened", idx)`.
#[macro_export]
macro_rules! logln {
    ($($arg:tt)*) => {
        $crate::logging::write_line(format_args!($($arg)*))
    };
}
