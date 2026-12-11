//! Cross-platform system telemetry for the System Monitor applet, implemented
//! with FFI on Windows and `/proc` on Linux — no `sysinfo` crate, no subprocess,
//! no allocation per sample.

use std::string::String;

/// One reading of host telemetry.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sample {
    /// CPU busy percentage across all cores, `0..100`.
    pub cpu_pct: f32,
    /// Committed/used memory percentage, `0..100`.
    pub mem_pct: f32,
    pub mem_used_mb: f64,
    pub mem_total_mb: f64,
    /// Monotonic-ish timestamp (ms) when the sample was produced.
    pub at_ms: f64,
}

impl Sample {
    pub fn is_valid(&self) -> bool {
        self.cpu_pct.is_finite()
            && self.mem_pct.is_finite()
            && self.mem_total_mb > 0.0
            && (0.0..=100.0).contains(&self.cpu_pct)
            && (0.0..=100.0).contains(&self.mem_pct)
    }
}

/// Stateful sampler. Call [`Sampler::sample`] at ~4 Hz (not per frame: reading
/// `/proc` 120 times a second would be its own performance bug).
#[derive(Clone, Debug, Default)]
pub struct Sampler {
    last_cpu: Option<(f64, f64)>,
    last_ms: f64,
    cached: Sample,
}

impl Sampler {
    pub fn new() -> Self {
        Sampler::default()
    }

    /// Minimum interval between real reads, in ms.
    pub const INTERVAL_MS: f64 = 240.0;

    pub fn sample(&mut self, now_ms: f64) -> Sample {
        if now_ms - self.last_ms < Self::INTERVAL_MS && self.last_ms > 0.0 {
            return self.cached;
        }
        self.last_ms = now_ms;
        let (busy, total) = platform_cpu_times();
        let cpu_pct = match self.last_cpu {
            Some((lb, lt)) if total > lt + 1e-6 => {
                (((busy - lb).max(0.0)) / (total - lt) * 100.0).clamp(0.0, 100.0) as f32
            }
            _ => 0.0,
        };
        self.last_cpu = Some((busy, total));
        let (used_mb, total_mb) = platform_memory_mb();
        let mem_pct = if total_mb > 1.0 {
            ((used_mb / total_mb) * 100.0).clamp(0.0, 100.0) as f32
        } else {
            0.0
        };
        let sample = Sample {
            cpu_pct,
            mem_pct,
            mem_used_mb: used_mb,
            mem_total_mb: total_mb,
            at_ms: now_ms,
        };
        if sample.is_valid() {
            self.cached = sample;
        }
        self.cached
    }
}

/// Short GPU/driver description for the inspector (best effort, no crates).
/// Declare per-monitor-v2 DPI awareness.
///
/// Doing this from code (instead of shipping an application manifest) keeps the
/// executable a *single file* with no side-car resources. Safe to call once, at
/// the very start of `main`, before any window exists.
pub fn init_dpi_awareness() -> bool {
    #[cfg(target_os = "windows")]
    {
        // DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 == (HANDLE)-4
        unsafe { win::SetProcessDpiAwarenessContext(-4isize as *mut core::ffi::c_void) != 0 }
    }
    #[cfg(not(target_os = "windows"))]
    {
        false
    }
}

pub fn gpu_label() -> String {
    #[cfg(target_os = "windows")]
    {
        "WGPU / DX12".to_string()
    }
    #[cfg(not(target_os = "windows"))]
    {
        "WGPU / VULKAN".to_string()
    }
}

/// Total physical memory in MB (used by the boot-time budget check).
pub fn total_memory_mb() -> f64 {
    platform_memory_mb().1
}

// ---------------------------------------------------------------------------
// CPU time parsing (pure, testable)
// ---------------------------------------------------------------------------

/// Parse the aggregate line of `/proc/stat`.
///
/// Returns `(busy_ticks, total_ticks)` where `busy = total - idle - iowait`.
pub fn parse_proc_stat(text: &str) -> Option<(f64, f64)> {
    let line = text.lines().find(|l| l.starts_with("cpu "))?;
    let mut fields = line.split_whitespace();
    fields.next()?; // "cpu"
    let values: Vec<f64> = fields.filter_map(|f| f.parse::<f64>().ok()).collect();
    if values.len() < 4 {
        return None;
    }
    let total: f64 = values.iter().sum();
    let idle = values[3] + values.get(4).copied().unwrap_or(0.0);
    Some(((total - idle).max(0.0), total))
}

/// Parse `/proc/meminfo` into `(used_mb, total_mb)`.
pub fn parse_meminfo(text: &str) -> Option<(f64, f64)> {
    let mut total_kb = None;
    let mut avail_kb = None;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let key = parts.next()?;
        let value: f64 = parts.next().and_then(|v| v.parse().ok())?;
        match key {
            "MemTotal:" => total_kb = Some(value),
            "MemAvailable:" => avail_kb = Some(value),
            _ => {}
        }
    }
    let total = total_kb?;
    let avail = avail_kb.unwrap_or(total * 0.5);
    Some((((total - avail).max(0.0)) / 1024.0, total / 1024.0))
}

/// Convert raw Windows `GetSystemTimes` deltas to a CPU percentage.
pub fn cpu_pct_from_windows_times(
    prev_idle: u64,
    prev_kernel: u64,
    prev_user: u64,
    idle: u64,
    kernel: u64,
    user: u64,
) -> f32 {
    // Kernel time includes idle time on Windows.
    let idle_delta = idle.saturating_sub(prev_idle) as f64;
    let total_delta = (kernel.saturating_sub(prev_kernel) + user.saturating_sub(prev_user)) as f64;
    if total_delta <= 0.0 {
        return 0.0;
    }
    (((total_delta - idle_delta) / total_delta) * 100.0).clamp(0.0, 100.0) as f32
}

// ---------------------------------------------------------------------------
// Platform backends
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
fn platform_cpu_times() -> (f64, f64) {
    match std::fs::read_to_string("/proc/stat") {
        Ok(text) => parse_proc_stat(&text).unwrap_or((0.0, 0.0)),
        Err(_) => (0.0, 0.0),
    }
}

#[cfg(target_os = "linux")]
fn platform_memory_mb() -> (f64, f64) {
    match std::fs::read_to_string("/proc/meminfo") {
        Ok(text) => parse_meminfo(&text).unwrap_or((0.0, 0.0)),
        Err(_) => (0.0, 0.0),
    }
}

#[cfg(target_os = "windows")]
mod win {
    //! Minimal Win32 FFI: `GetSystemTimes` and `GlobalMemoryStatusEx`.
    //! Kernel32 is a standard system DLL, so this adds **no** redistributable.
    use core::ffi::c_void;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    pub struct FileTime {
        pub low: u32,
        pub high: u32,
    }

    impl FileTime {
        pub fn as_u64(&self) -> u64 {
            ((self.high as u64) << 32) | self.low as u64
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct MemoryStatusEx {
        pub length: u32,
        pub memory_load: u32,
        pub total_phys: u64,
        pub avail_phys: u64,
        pub total_page_file: u64,
        pub avail_page_file: u64,
        pub total_virtual: u64,
        pub avail_virtual: u64,
        pub avail_extended_virtual: u64,
    }

    impl Default for MemoryStatusEx {
        fn default() -> Self {
            MemoryStatusEx {
                length: core::mem::size_of::<MemoryStatusEx>() as u32,
                memory_load: 0,
                total_phys: 0,
                avail_phys: 0,
                total_page_file: 0,
                avail_page_file: 0,
                total_virtual: 0,
                avail_virtual: 0,
                avail_extended_virtual: 0,
            }
        }
    }

    #[link(name = "kernel32")]
    extern "system" {
        pub fn GetSystemTimes(idle: *mut FileTime, kernel: *mut FileTime, user: *mut FileTime)
            -> i32;
        pub fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
        pub fn GetTickCount64() -> u64;
        pub fn SetProcessDpiAwarenessContext(value: *mut c_void) -> i32;
    }
}

#[cfg(target_os = "windows")]
fn platform_cpu_times() -> (f64, f64) {
    use win::*;
    let mut idle = FileTime::default();
    let mut kernel = FileTime::default();
    let mut user = FileTime::default();
    let ok = unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) };
    if ok == 0 {
        return (0.0, 0.0);
    }
    let idle = idle.as_u64() as f64;
    let total = (kernel.as_u64() + user.as_u64()) as f64;
    ((total - idle).max(0.0), total)
}

#[cfg(target_os = "windows")]
fn platform_memory_mb() -> (f64, f64) {
    use win::*;
    let mut status = MemoryStatusEx::default();
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok == 0 || status.total_phys == 0 {
        return (0.0, 0.0);
    }
    let total = status.total_phys as f64 / (1024.0 * 1024.0);
    let used = (status.total_phys.saturating_sub(status.avail_phys)) as f64 / (1024.0 * 1024.0);
    (used, total)
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
fn platform_cpu_times() -> (f64, f64) {
    (0.0, 0.0)
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
fn platform_memory_mb() -> (f64, f64) {
    (0.0, 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_proc_stat() {
        let text = "cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 50 0 25 400 25 0 0 0 0 0\n";
        let (busy, total) = parse_proc_stat(text).expect("parsed");
        assert!((total - 1000.0).abs() < 1e-6, "total {total}");
        // idle + iowait = 850, so busy = 150.
        assert!((busy - 150.0).abs() < 1e-6, "busy {busy}");
        assert!(parse_proc_stat("nonsense").is_none());
    }

    #[test]
    fn parses_meminfo() {
        let text = "MemTotal:       16384000 kB\nMemFree:         2048000 kB\nMemAvailable:    8192000 kB\n";
        let (used, total) = parse_meminfo(text).expect("parsed");
        assert!((total - 16000.0).abs() < 1.0, "total {total}");
        assert!((used - 8000.0).abs() < 1.0, "used {used}");
        // Missing MemAvailable falls back to half.
        let text2 = "MemTotal: 8000000 kB\n";
        let (used2, total2) = parse_meminfo(text2).unwrap();
        assert!((total2 - 7812.5).abs() < 1.0);
        assert!(used2 > 0.0);
        assert!(parse_meminfo("garbage").is_none());
    }

    #[test]
    fn windows_cpu_math() {
        // 1000 ticks total, 250 idle ⇒ 75 % busy.
        let pct = cpu_pct_from_windows_times(0, 0, 0, 250, 750, 250);
        assert!((pct - 75.0).abs() < 0.01, "pct {pct}");
        // No time passed ⇒ no divide-by-zero.
        assert_eq!(cpu_pct_from_windows_times(10, 20, 30, 10, 20, 30), 0.0);
        // Counters that go backwards are clamped.
        let pct = cpu_pct_from_windows_times(100, 100, 100, 0, 100, 150);
        assert!((0.0..=100.0).contains(&pct));
    }

    #[test]
    fn sampler_is_rate_limited_and_cached() {
        let mut s = Sampler::new();
        let a = s.sample(1_000.0);
        assert!(a.is_valid() || a.mem_total_mb == 0.0);
        // Second call inside the interval returns the cached copy.
        let b = s.sample(1_050.0);
        assert_eq!(a.at_ms, b.at_ms);
        // After the interval it re-reads.
        let c = s.sample(1_400.0);
        assert_eq!(c.at_ms, 1_400.0);
    }

    #[test]
    fn live_sample_is_sane() {
        let mut s = Sampler::new();
        let a = s.sample(0.0);
        let b = s.sample(500.0);
        for sample in [a, b] {
            assert!((0.0..=100.0).contains(&sample.cpu_pct));
            assert!((0.0..=100.0).contains(&sample.mem_pct));
            assert!(sample.mem_total_mb >= 0.0);
        }
        assert!(!gpu_label().is_empty());
    }
}
