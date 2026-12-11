//! Camera capture on a dedicated thread.
//!
//! Backend: `nokhwa` with the *native* input feature — Media Foundation (MSMF)
//! on Windows, V4L2 on Linux. Nothing external is installed or loaded.
//!
//! The thread owns the device and the strict [`Pipeline`] state machine
//! (`Stopped → Opening → WarmingUp → Streaming → Faulted`). It publishes at most
//! one converted frame at a time: if the renderer is late, the newer frame wins
//! and the older one is dropped (never queued, never blocking the camera).
//!
//! Format handling is explicit and stride-aware: NV12 / YUY2 / MJPEG / BGRA8 /
//! RGBA8 all end up as one canonical tightly-packed RGBA8 buffer, which is what
//! the tracker and the texture upload both consume.

use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use eon_core::camera::{
    convert_frame_with, FaultCode, FrameDesc, JpegDecoder, Pipeline, PipelineConfig, PixelFormat,
    YuvMatrix, YuvRange,
};
use eon_core::geom::{Facing, MirrorPolicy};
use nokhwa::utils::{ApiBackend, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType};
use nokhwa::Camera;

use crate::logln;

/// One converted, tightly-packed RGBA8 frame plus everything the rest of the
/// app needs to reason about it.
#[derive(Debug)]
pub struct Frame {
    pub data: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// Monotonic frame counter from the capture thread (drop detection).
    pub seq: u64,
    /// The mirror policy that was active when this frame was captured. The
    /// sampler in the shader and `HandTracker::set_mirror` read the same value.
    pub mirror_x: bool,
    pub format: &'static str,
}

/// Snapshot of capture health, rendered by the Camera Inspector applet.
#[derive(Clone, Debug)]
pub struct Status {
    pub state: &'static str,
    pub detail: String,
    pub camera: String,
    pub format: &'static str,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub fps: f32,
    pub frame_ms: f32,
    pub frames_seen: u64,
    pub frames_accepted: u64,
    pub dropped: u64,
    pub warmup: f32,
    pub mirror: bool,
    pub latency_ms: f32,
    pub error: Option<String>,
}

impl Default for Status {
    fn default() -> Self {
        Status {
            state: "STOPPED",
            detail: String::new(),
            camera: "<none>".into(),
            format: "none",
            width: 0,
            height: 0,
            stride: 0,
            fps: 0.0,
            frame_ms: 0.0,
            frames_seen: 0,
            frames_accepted: 0,
            dropped: 0,
            warmup: 0.0,
            mirror: false,
            latency_ms: 0.0,
            error: None,
        }
    }
}

/// Everything the capture thread needs to open a device.
#[derive(Clone, Debug)]
pub struct CaptureConfig {
    pub index: usize,
    /// Substring filter on the device name ("" = any).
    pub name: String,
    pub facing: Facing,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub warmup_frames: u16,
    pub mirror: MirrorPolicy,
}

impl Default for CaptureConfig {
    fn default() -> Self {
        CaptureConfig {
            index: 0,
            name: String::new(),
            facing: Facing::Unknown,
            width: 1280,
            height: 720,
            fps: 30,
            warmup_frames: 12,
            mirror: MirrorPolicy::Off,
        }
    }
}

enum Cmd {
    Restart,
    Shutdown,
}

struct Shared {
    latest: Mutex<Option<Arc<Frame>>>,
    status: Mutex<Status>,
}

/// Handle held by the app. Dropping it stops the thread.
pub struct Capture {
    shared: Arc<Shared>,
    cfg: Arc<Mutex<CaptureConfig>>,
    tx: Sender<Cmd>,
    join: Option<JoinHandle<()>>,
}

impl Capture {
    pub fn start(cfg: CaptureConfig) -> Capture {
        let shared = Arc::new(Shared {
            latest: Mutex::new(None),
            status: Mutex::new(Status::default()),
        });
        let cfg = Arc::new(Mutex::new(cfg));
        let (tx, rx) = channel();
        let worker_shared = Arc::clone(&shared);
        let worker_cfg = Arc::clone(&cfg);
        let join = thread::Builder::new()
            .name("eon-capture".into())
            .spawn(move || run(worker_shared, worker_cfg, rx))
            .ok();
        Capture { shared, cfg, tx, join }
    }

    /// Take the newest frame, if a new one has arrived since the last call.
    pub fn take_frame(&self) -> Option<Arc<Frame>> {
        let mut guard = match self.shared.latest.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        guard.take()
    }

    pub fn status(&self) -> Status {
        match self.shared.status.lock() {
            Ok(g) => g.clone(),
            Err(p) => p.into_inner().clone(),
        }
    }

    /// Apply a new mirror policy (explicit user action only) and reopen.
    pub fn set_mirror(&self, mirror: MirrorPolicy) {
        if let Ok(mut c) = self.cfg.lock() {
            c.mirror = mirror;
        }
        let _ = self.tx.send(Cmd::Restart);
    }

    /// Force a re-open (device hot-plugged, driver wedged, settings changed).
    pub fn restart(&self) {
        let _ = self.tx.send(Cmd::Restart);
    }

    pub fn config(&self) -> CaptureConfig {
        match self.cfg.lock() {
            Ok(c) => c.clone(),
            Err(p) => p.into_inner().clone(),
        }
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        let _ = self.tx.send(Cmd::Shutdown);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

// ---------------------------------------------------------------------------
// Worker
// ---------------------------------------------------------------------------

fn mono_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn mono_us(start: Instant) -> u64 {
    start.elapsed().as_micros() as u64
}

fn set_status(shared: &Shared, f: impl FnOnce(&mut Status)) {
    if let Ok(mut s) = shared.status.lock() {
        f(&mut s);
    } else if let Err(p) = shared.status.lock() {
        f(&mut p.into_inner());
    }
}

fn publish(shared: &Shared, frame: Arc<Frame>) {
    if let Ok(mut slot) = shared.latest.lock() {
        // Drop-oldest: the renderer always sees the freshest frame.
        *slot = Some(frame);
    }
}

fn run(shared: Arc<Shared>, cfg: Arc<Mutex<CaptureConfig>>, rx: Receiver<Cmd>) {
    let start = Instant::now();
    let mut decoder = JpegDecoderImpl;
    let mut rgba: Vec<u8> = Vec::new();
    let mut seq: u64 = 0;
    let mut backoff_ms: u64 = 250;
    let mut status_due: f64 = 0.0;
    let mut frame_times: [f32; 32] = [0.0; 32];
    let mut frame_time_idx = 0usize;
    let mut last_publish: Option<Instant> = None;

    'outer: loop {
        // ---- commands ------------------------------------------------------
        match rx.try_recv() {
            Ok(Cmd::Shutdown) => break 'outer,
            Ok(Cmd::Restart) => { /* fall through and reopen */ }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => break 'outer,
        }

        let c = match cfg.lock() {
            Ok(g) => g.clone(),
            Err(p) => p.into_inner().clone(),
        };
        let mirror = c.mirror;

        let mut pipeline = Pipeline::new(PipelineConfig {
            warmup_frames: c.warmup_frames.max(1),
            ..PipelineConfig::default()
        });
        let _ = pipeline.begin_open();
        set_status(&shared, |s| {
            s.state = "OPENING";
            s.detail = format!("{}x{} @ {} fps", c.width, c.height, c.fps);
            s.mirror = mirror.is_mirroring();
            s.error = None;
        });

        let opened = open_camera(&c, &shared);
        let mut camera = match opened {
            Ok(cam) => {
                backoff_ms = 250;
                let _ = pipeline.device_opened();
                cam
            }
            Err(e) => {
                let _ = pipeline.fault(FaultCode::OpenFailed, mono_ms(start) as u64);
                set_status(&shared, |s| {
                    s.state = "FAULTED";
                    s.detail = "OPEN FAILED".into();
                    s.error = Some(e.clone());
                    s.dropped = pipeline.counters().frames_dropped_malformed;
                });
                logln!("capture: open failed: {e}; retrying in {backoff_ms} ms");
                thread::sleep(Duration::from_millis(backoff_ms));
                backoff_ms = (backoff_ms * 2).min(4000);
                continue 'outer;
            }
        };

        logln!(
            "capture: streaming {} at {}x{} (mirror={:?})",
            device_label(&c),
            c.width,
            c.height,
            mirror
        );

        // ---- frame loop ----------------------------------------------------
        loop {
            match rx.try_recv() {
                Ok(Cmd::Shutdown) => break 'outer,
                Ok(Cmd::Restart) => break,
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => break 'outer,
            }

            let buf = match camera.frame() {
                Ok(b) => b,
                Err(e) => {
                    let _ = pipeline.fault(FaultCode::StreamStalled, mono_ms(start) as u64);
                    set_status(&shared, |s| {
                        s.state = "FAULTED";
                        s.detail = "STREAM STALLED".into();
                        s.error = Some(e.to_string());
                    });
                    logln!("capture: frame error: {e}");
                    thread::sleep(Duration::from_millis(200));
                    break;
                }
            };

            let now_ms = mono_ms(start);
            let now_us = mono_us(start);
            let res = buf.resolution();
            let (w, h) = (res.width(), res.height());
            let raw_format = buf.source_frame_format();

            let Some(fmt) = map_format(raw_format) else {
                let _ = pipeline.fault(FaultCode::UnsupportedFormat, now_ms as u64);
                set_status(&shared, |s| {
                    s.state = "FAULTED";
                    s.detail = format!("UNSUPPORTED {raw_format:?}");
                    s.error = Some(format!("{raw_format:?} is not convertible"));
                });
                thread::sleep(Duration::from_millis(250));
                break;
            };

            let data = buf.buffer();
            let stride = infer_stride(w, h, fmt, data.len());
            let mut desc = FrameDesc::new(w, h, fmt);
            desc.stride = stride;
            desc.seq = seq;
            desc.timestamp_us = now_us;
            if fmt == PixelFormat::Mjpeg {
                desc.matrix = YuvMatrix::Bt601;
                desc.range = YuvRange::Full;
            }

            let accepted = match pipeline.on_frame(&desc, now_ms as u64, 0) {
                Ok(v) => v,
                Err(e) => {
                    set_status(&shared, |s| {
                        s.error = Some(format!("{e:?}"));
                        s.state = "FAULTED";
                    });
                    continue;
                }
            };

            if !accepted {
                // Warm-up, stale or stopped: drop silently, keep counters fresh.
                if now_ms >= status_due {
                    status_due = now_ms + 250.0;
                    let c = pipeline.counters();
                    let warm = pipeline.state().warmup_progress();
                    let state = if pipeline.state().is_running() {
                        "WARMING UP"
                    } else {
                        pipeline.state().label()
                    };
                    set_status(&shared, |s| {
                        s.state = state;
                        s.warmup = warm;
                        s.frames_seen = c.frames_seen;
                        s.frames_accepted = c.frames_accepted;
                        s.dropped = c.frames_dropped_malformed
                            + c.frames_dropped_stale
                            + c.frames_dropped_warmup;
                        s.width = w;
                        s.height = h;
                        s.stride = stride;
                        s.format = fmt.label();
                    });
                }
                continue;
            }

            // ---- convert to canonical RGBA8 --------------------------------
            let need = desc.rgba_len().unwrap_or(0);
            if need == 0 {
                continue;
            }
            if rgba.len() < need {
                rgba.resize(need, 0);
            }
            if let Err(e) = convert_frame_with(&desc, data, &mut rgba[..need], Some(&mut decoder)) {
                let _ = pipeline.fault(FaultCode::DecodeFailed, now_ms as u64);
                set_status(&shared, |s| {
                    s.error = Some(format!("convert: {e:?}"));
                    s.state = "FAULTED";
                });
                continue;
            }
            seq = seq.wrapping_add(1);

            // ---- pacing statistics ----------------------------------------
            if let Some(prev) = last_publish {
                let dt = prev.elapsed().as_secs_f32() * 1000.0;
                frame_times[frame_time_idx % frame_times.len()] = dt;
                frame_time_idx = frame_time_idx.wrapping_add(1);
            }
            last_publish = Some(Instant::now());

            publish(
                &shared,
                Arc::new(Frame {
                    // The canonical buffer is copied out so the worker can keep
                    // reusing `rgba` without ever copying a half-written frame.
                    data: rgba[..need].to_vec(),
                    width: w,
                    height: h,
                    seq,
                    mirror_x: mirror.is_mirroring(),
                    format: fmt.label(),
                }),
            );

            if now_ms >= status_due {
                status_due = now_ms + 200.0;
                let c = pipeline.counters();
                let samples = frame_times.iter().filter(|v| **v > 0.0).count().max(1);
                let mean = frame_times.iter().sum::<f32>() / samples as f32;
                set_status(&shared, |s| {
                    s.state = pipeline.state().label();
                    s.detail = format!("{}x{} @ {}", w, h, fmt.label());
                    s.format = fmt.label();
                    s.width = w;
                    s.height = h;
                    s.stride = stride;
                    s.warmup = 1.0;
                    s.frame_ms = mean;
                    s.fps = if mean > 0.01 { 1000.0 / mean } else { 0.0 };
                    s.frames_seen = c.frames_seen;
                    s.frames_accepted = c.frames_accepted;
                    s.dropped = c.frames_dropped_malformed
                        + c.frames_dropped_stale
                        + c.frames_dropped_warmup;
                    s.latency_ms = 0.0;
                    s.error = None;
                });
            }
        }

        let _ = camera.stop_stream();
        logln!("capture: stream closed");
    }

    set_status(&shared, |s| {
        s.state = "STOPPED";
        s.detail = "shutdown".into();
    });
    logln!("capture: thread stopped");
}

fn device_label(c: &CaptureConfig) -> String {
    if c.name.is_empty() {
        format!("#{} ({})", c.index, facing_word(c.facing))
    } else {
        format!("\"{}\" ({})", c.name, facing_word(c.facing))
    }
}

fn facing_word(f: Facing) -> &'static str {
    match f {
        Facing::Front => "front",
        Facing::Rear => "rear",
        Facing::External => "external",
        Facing::Unknown => "any",
    }
}

/// Open the explicitly requested device.
///
/// Selection order:
/// 1. exact/substring `camera_name` match (explicit device identity), else
/// 2. first device whose friendly name matches the requested `facing`, else
/// 3. `camera_index` from the config.
///
/// Mirroring is *not* part of selection — it stays the explicit `mirror` key.
fn open_camera(c: &CaptureConfig, shared: &Shared) -> Result<Camera, String> {
    let names = enumerate();
    let mut chosen: Option<(CameraIndex, String)> = None;

    if !c.name.is_empty() {
        let needle = c.name.to_ascii_lowercase();
        chosen = names
            .iter()
            .find(|(_, n)| n.to_ascii_lowercase().contains(&needle))
            .cloned();
    }
    if chosen.is_none() && c.facing != Facing::Unknown {
        let keys: &[&str] = match c.facing {
            Facing::Front => &["front", "user", "selfie", "integrated", "facetime"],
            Facing::Rear => &["rear", "back", "environment", "world"],
            Facing::External => &["usb", "external", "capture", "hdmi", "brio", "elgato"],
            Facing::Unknown => &[],
        };
        chosen = names
            .iter()
            .find(|(_, n)| {
                let l = n.to_ascii_lowercase();
                keys.iter().any(|k| l.contains(k))
            })
            .cloned();
    }
    let (index, label) = match chosen {
        Some(v) => v,
        None => (
            CameraIndex::Index(c.index as u32),
            names
                .get(c.index)
                .map(|(_, n)| n.clone())
                .unwrap_or_else(|| format!("index {}", c.index)),
        ),
    };

    set_status(shared, |s| s.camera = label.clone());

    let formats = [
        FrameFormat::MJPEG,
        FrameFormat::NV12,
        FrameFormat::YUYV,
        FrameFormat::RAWBGR,
        FrameFormat::RAWRGB,
    ];
    // nokhwa's signature is `with_formats(requested, decoder_formats)`.
    let request = RequestedFormat::with_formats(
        RequestedFormatType::AbsoluteHighestFrameRate,
        &formats,
    );
    let mut camera = Camera::new(index, request).map_err(|e| e.to_string())?;
    camera.open_stream().map_err(|e| e.to_string())?;
    Ok(camera)
}

fn enumerate() -> Vec<(CameraIndex, String)> {
    match nokhwa::query(ApiBackend::Auto) {
        Ok(list) => {
            let mut out = Vec::with_capacity(list.len());
            for info in list {
                let name = format!("{} ({})", info.human_name(), info.description());
                out.push((info.index().clone(), name));
            }
            for (i, (_, n)) in out.iter().enumerate() {
                logln!("capture: camera[{i}] = {n}");
            }
            out
        }
        Err(e) => {
            logln!("capture: enumeration failed: {e}");
            Vec::new()
        }
    }
}

/// Map nokhwa's source format to the core converter.
fn map_format(f: FrameFormat) -> Option<PixelFormat> {
    match f {
        FrameFormat::MJPEG => Some(PixelFormat::Mjpeg),
        FrameFormat::NV12 => Some(PixelFormat::Nv12),
        FrameFormat::YUYV => Some(PixelFormat::Yuy2),
        FrameFormat::RAWBGR => Some(PixelFormat::Bgra8),
        FrameFormat::RAWRGB => Some(PixelFormat::Rgba8),
        // Mono formats have no colour information for the tracker's skin
        // classifier; refusing them is better than guessing.
        FrameFormat::GRAY => None,
    }
}

/// Most drivers pad rows to 8/16/32/64 bytes. Infer the real stride from the
/// buffer length instead of assuming `width * bpp`, which is how you get a
/// sheared image on hardware with aligned rows.
fn infer_stride(w: u32, h: u32, fmt: PixelFormat, len: usize) -> u32 {
    let bpp = match fmt {
        PixelFormat::Mjpeg => return w.max(1),
        other => other.bytes_per_pixel().unwrap_or(4),
    };
    let tight = w.saturating_mul(bpp).max(1);
    if h == 0 || len == 0 {
        return tight;
    }
    let mut best = tight;
    for align in [1u32, 4, 8, 16, 32, 64, 128, 256] {
        let s = tight.div_ceil(align) * align;
        let mut d = FrameDesc::new(w, h, fmt);
        d.stride = s;
        let need = d.required_len();
        if need == 0 || need > len {
            continue;
        }
        if need == len {
            // Exact fit: this is certainly the driver's stride.
            return s;
        }
        if s >= best {
            best = s;
        }
    }
    best
}

/// Pure-Rust baseline JPEG decoder (no libjpeg, no image crate).
struct JpegDecoderImpl;

impl JpegDecoder for JpegDecoderImpl {
    fn decode_rgba(&mut self, jpeg: &[u8], out: &mut [u8], dims: (u32, u32)) -> bool {
        let mut dec = match jpeg_decoder::Decoder::new(std::io::Cursor::new(jpeg)) {
            Ok(d) => d,
            Err(_) => return false,
        };
        let pixels = match dec.decode() {
            Ok(p) => p,
            Err(e) => {
                logln!("capture: jpeg decode failed: {e}");
                return false;
            }
        };
        let info = match dec.info() {
            Some(i) => i,
            None => return false,
        };
        let (w, h) = (info.width as usize, info.height as usize);
        // A JPEG of a different size would silently shear the frame: reject it.
        if (w as u32) != dims.0 || (h as u32) != dims.1 || w == 0 || h == 0 {
            return false;
        }
        let need = w * h * 4;
        if out.len() < need {
            return false;
        }
        match info.pixel_format {
            jpeg_decoder::PixelFormat::RGB24 => {
                let n = w * h;
                for i in 0..n {
                    out[i * 4] = pixels[i * 3];
                    out[i * 4 + 1] = pixels[i * 3 + 1];
                    out[i * 4 + 2] = pixels[i * 3 + 2];
                    out[i * 4 + 3] = 255;
                }
                true
            }
            jpeg_decoder::PixelFormat::L8 => {
                let n = w * h;
                for i in 0..n {
                    let v = pixels[i];
                    out[i * 4] = v;
                    out[i * 4 + 1] = v;
                    out[i * 4 + 2] = v;
                    out[i * 4 + 3] = 255;
                }
                true
            }
            other => {
                logln!("capture: unsupported jpeg pixel format {other:?}");
                false
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stride_inference_prefers_exact_fit() {
        // 1280 px * 3 bytes (YUY2 = 2 bpp → 2560) padded to 2560 exactly.
        let w = 1280u32;
        let h = 720u32;
        let bpp = PixelFormat::Yuy2.bytes_per_pixel().unwrap();
        let tight = (w * bpp) as usize;
        assert_eq!(infer_stride(w, h, PixelFormat::Yuy2, tight * h as usize), w * bpp);
        // Padded to 16 bytes: 1280*2 = 2560 which is already 16-aligned, so pad
        // a width that is not: 1366*2 = 2732 → 2736.
        let w2 = 1366u32;
        let padded = 2736u32;
        let len = padded as usize * h as usize;
        assert_eq!(infer_stride(w2, h, PixelFormat::Yuy2, len), padded);
        // NV12: stride * h * 1.5 bytes.
        let w3 = 1920u32;
        let s = 1920u32;
        let nv12_len = s as usize * 1080 + s as usize * 540;
        assert_eq!(infer_stride(w3, 1080, PixelFormat::Nv12, nv12_len), s);
    }

    #[test]
    fn compressed_frames_report_width_as_stride() {
        assert_eq!(infer_stride(640, 480, PixelFormat::Mjpeg, 1234), 640);
    }
}
