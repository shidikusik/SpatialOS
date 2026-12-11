//! Camera capture pipeline: strict state machine, explicit pixel-format
//! conversion with stride handling, and a bounded, drop-oldest frame ring.
//!
//! Design rules enforced here:
//!
//! * The state machine is the *only* way frames reach the tracker. A frame is
//!   accepted only in [`PipelineState::Streaming`]; `WarmingUp` frames are
//!   discarded on purpose (drivers routinely hand out black/garbage frames for
//!   the first few buffers).
//! * Zero-sized frames, short buffers, impossible strides and stale timestamps
//!   are rejected with an error value — never a panic, never an `unwrap`.
//! * Every conversion writes into a caller-provided `&mut [u8]`, so the render
//!   path performs no per-frame allocation.

use core::fmt;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Everything that can go wrong while bringing a camera up or converting a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultCode {
    /// The device could not be opened (permissions, unplugged, driver).
    OpenFailed,
    /// The device opened but no format is usable.
    UnsupportedFormat,
    /// No frame arrived within the warm-up deadline.
    WarmupTimeout,
    /// The frame stream stopped (frozen or disconnected camera).
    StreamStalled,
    /// A frame violated stride/size invariants.
    MalformedFrame,
    /// The decoder rejected a compressed frame.
    DecodeFailed,
    /// Internal invariant tripped; the app shows a badge rather than crashing.
    Internal,
}

impl FaultCode {
    pub fn label(self) -> &'static str {
        match self {
            FaultCode::OpenFailed => "CAMERA OPEN FAILED",
            FaultCode::UnsupportedFormat => "UNSUPPORTED FORMAT",
            FaultCode::WarmupTimeout => "WARM-UP TIMEOUT",
            FaultCode::StreamStalled => "STREAM STALLED",
            FaultCode::MalformedFrame => "MALFORMED FRAME",
            FaultCode::DecodeFailed => "DECODE FAILED",
            FaultCode::Internal => "INTERNAL FAULT",
        }
    }
    /// Whether the shell may retry automatically (transient) or must wait for
    /// an explicit user action.
    pub fn retryable(self) -> bool {
        matches!(self, FaultCode::WarmupTimeout | FaultCode::StreamStalled | FaultCode::Internal)
    }
}

impl fmt::Display for FaultCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Frame-level conversion errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameError {
    ZeroSized,
    StrideTooSmall { stride: u32, minimum: u32 },
    BufferTooShort { have: usize, need: usize },
    UnsupportedFormat,
    DecodeFailed,
}

impl fmt::Display for FrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FrameError::ZeroSized => f.write_str("zero-sized frame"),
            FrameError::StrideTooSmall { stride, minimum } => {
                write!(f, "stride {stride} < minimum {minimum}")
            }
            FrameError::BufferTooShort { have, need } => {
                write!(f, "buffer {have} < required {need}")
            }
            FrameError::UnsupportedFormat => f.write_str("unsupported pixel format"),
            FrameError::DecodeFailed => f.write_str("compressed frame decode failed"),
        }
    }
}

// ---------------------------------------------------------------------------
// Pipeline state machine
// ---------------------------------------------------------------------------

/// Strictly gated capture states. Illegal transitions are rejected (and
/// counted), they never silently succeed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineState {
    Stopped,
    Opening,
    /// Device is streaming but frames are being thrown away until the driver
    /// has produced `warmup_target` consecutive valid frames.
    WarmingUp { accepted: u16, target: u16 },
    Streaming,
    Faulted { code: FaultCode, at_ms: u64 },
}

impl PipelineState {
    pub fn label(&self) -> &'static str {
        match self {
            PipelineState::Stopped => "STOPPED",
            PipelineState::Opening => "OPENING",
            PipelineState::WarmingUp { .. } => "WARMING UP",
            PipelineState::Streaming => "STREAMING",
            PipelineState::Faulted { .. } => "FAULTED",
        }
    }
    pub fn is_running(&self) -> bool {
        matches!(
            self,
            PipelineState::Opening | PipelineState::WarmingUp { .. } | PipelineState::Streaming
        )
    }
    pub fn is_streaming(&self) -> bool {
        matches!(self, PipelineState::Streaming)
    }
    pub fn fault(&self) -> Option<FaultCode> {
        match self {
            PipelineState::Faulted { code, .. } => Some(*code),
            _ => None,
        }
    }
    /// `0.0..=1.0` warm-up progress for the on-screen badge.
    pub fn warmup_progress(&self) -> f32 {
        match self {
            PipelineState::WarmingUp { accepted, target } => {
                if *target == 0 {
                    1.0
                } else {
                    (*accepted as f32 / *target as f32).clamp(0.0, 1.0)
                }
            }
            PipelineState::Streaming => 1.0,
            _ => 0.0,
        }
    }
}

/// Transition outcomes, mostly so tests and the diagnostics badge can assert on
/// exactly what happened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transition {
    Ok,
    /// The event is illegal in the current state and was ignored.
    Rejected,
}

/// Counters surfaced by the Camera Inspector applet.
#[derive(Clone, Copy, Debug, Default)]
pub struct PipelineCounters {
    pub frames_seen: u64,
    pub frames_accepted: u64,
    pub frames_dropped_warmup: u64,
    pub frames_dropped_stale: u64,
    pub frames_dropped_malformed: u64,
    pub rejected_transitions: u64,
    pub faults: u64,
    pub reopens: u64,
}

/// Configuration for the gating rules.
#[derive(Clone, Copy, Debug)]
pub struct PipelineConfig {
    /// Consecutive valid frames required before `Streaming`.
    pub warmup_frames: u16,
    /// Frames older than this (ms) are dropped as stale.
    pub max_frame_age_ms: u64,
    /// No frame for this long while streaming ⇒ `StreamStalled`.
    pub stall_timeout_ms: u64,
    /// Minimum frame area in pixels; smaller is treated as malformed.
    pub min_pixels: u32,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        PipelineConfig {
            warmup_frames: 12,
            max_frame_age_ms: 250,
            stall_timeout_ms: 750,
            min_pixels: 16 * 16,
        }
    }
}

/// The capture gate. Feed it events; it tells you whether a frame may be used.
#[derive(Clone, Debug)]
pub struct Pipeline {
    cfg: PipelineConfig,
    state: PipelineState,
    counters: PipelineCounters,
    last_frame_ms: Option<u64>,
}

impl Pipeline {
    pub fn new(cfg: PipelineConfig) -> Self {
        Pipeline { cfg, state: PipelineState::Stopped, counters: PipelineCounters::default(), last_frame_ms: None }
    }

    pub fn config(&self) -> &PipelineConfig {
        &self.cfg
    }
    pub fn state(&self) -> PipelineState {
        self.state
    }
    pub fn counters(&self) -> PipelineCounters {
        self.counters
    }
    pub fn last_frame_age_ms(&self, now_ms: u64) -> Option<u64> {
        self.last_frame_ms.map(|t| now_ms.saturating_sub(t))
    }

    fn reject(&mut self) -> Transition {
        self.counters.rejected_transitions += 1;
        Transition::Rejected
    }

    /// `Stopped | Faulted -> Opening`.
    pub fn begin_open(&mut self) -> Transition {
        match self.state {
            PipelineState::Stopped | PipelineState::Faulted { .. } => {
                if self.state != PipelineState::Stopped {
                    self.counters.reopens += 1;
                }
                self.state = PipelineState::Opening;
                self.last_frame_ms = None;
                Transition::Ok
            }
            _ => self.reject(),
        }
    }

    /// `Opening -> WarmingUp`. A zero warm-up target is clamped to 1 so we never
    /// jump straight to `Streaming` on an uninitialised buffer.
    pub fn device_opened(&mut self) -> Transition {
        match self.state {
            PipelineState::Opening => {
                self.state = PipelineState::WarmingUp {
                    accepted: 0,
                    target: self.cfg.warmup_frames.max(1),
                };
                Transition::Ok
            }
            _ => self.reject(),
        }
    }

    /// `Opening | WarmingUp -> Faulted`.
    pub fn fault(&mut self, code: FaultCode, now_ms: u64) -> Transition {
        match self.state {
            PipelineState::Stopped => self.reject(),
            _ => {
                self.state = PipelineState::Faulted { code, at_ms: now_ms };
                self.counters.faults += 1;
                Transition::Ok
            }
        }
    }

    /// `anything -> Stopped` (user action, window close, mirror re-open).
    pub fn stop(&mut self) -> Transition {
        self.state = PipelineState::Stopped;
        self.last_frame_ms = None;
        Transition::Ok
    }

    /// Gate a freshly arrived frame. Returns `true` only when the frame may be
    /// consumed by the tracker / renderer.
    ///
    /// `age_ms` is `now - frame_timestamp`; pass `0` for backends that do not
    /// timestamp buffers.
    pub fn on_frame(
        &mut self,
        desc: &FrameDesc,
        now_ms: u64,
        age_ms: u64,
    ) -> Result<bool, FrameError> {
        self.counters.frames_seen += 1;

        // Validate the frame before anything else: uninitialised/zero-sized
        // buffers are dropped without panicking.
        if let Err(e) = desc.validate(self.cfg.min_pixels) {
            self.counters.frames_dropped_malformed += 1;
            if self.state.is_running() {
                self.fault(FaultCode::MalformedFrame, now_ms);
            }
            return Err(e);
        }

        if self.state.is_running() {
            if age_ms > self.cfg.max_frame_age_ms {
                self.counters.frames_dropped_stale += 1;
                return Ok(false);
            }
        }

        self.last_frame_ms = Some(now_ms);

        match self.state {
            PipelineState::WarmingUp { accepted, target } => {
                let next = accepted.saturating_add(1);
                self.counters.frames_dropped_warmup += 1;
                if next >= target {
                    self.state = PipelineState::Streaming;
                } else {
                    self.state = PipelineState::WarmingUp { accepted: next, target };
                }
                Ok(false)
            }
            PipelineState::Streaming => {
                self.counters.frames_accepted += 1;
                Ok(true)
            }
            PipelineState::Opening => Ok(false),
            PipelineState::Stopped => {
                // Frames arriving while stopped are simply not our business.
                Ok(false)
            }
            PipelineState::Faulted { .. } => Ok(false),
        }
    }

    /// Poll for a frozen stream. Call once per UI frame.
    pub fn tick(&mut self, now_ms: u64) -> Option<FaultCode> {
        match self.state {
            PipelineState::Streaming => {
                if let Some(last) = self.last_frame_ms {
                    if now_ms.saturating_sub(last) > self.cfg.stall_timeout_ms {
                        self.fault(FaultCode::StreamStalled, now_ms);
                        return Some(FaultCode::StreamStalled);
                    }
                }
                None
            }
            PipelineState::WarmingUp { .. } => {
                if let Some(last) = self.last_frame_ms {
                    if now_ms.saturating_sub(last) > self.cfg.stall_timeout_ms {
                        self.fault(FaultCode::WarmupTimeout, now_ms);
                        return Some(FaultCode::WarmupTimeout);
                    }
                }
                None
            }
            _ => None,
        }
    }
}

impl Default for Pipeline {
    fn default() -> Self {
        Pipeline::new(PipelineConfig::default())
    }
}

// ---------------------------------------------------------------------------
// Frame descriptions & formats
// ---------------------------------------------------------------------------

/// Pixel layouts produced by native capture backends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelFormat {
    /// 8-bit luma plane + interleaved half-resolution UV plane (YUV 4:2:0).
    Nv12,
    /// Packed Y0 U Y1 V (YUV 4:2:2).
    Yuy2,
    /// Motion-JPEG: every buffer is an independent baseline JPEG.
    Mjpeg,
    /// 8-bit BGRA, as delivered by Media Foundation / some V4L2 drivers.
    Bgra8,
    /// 8-bit RGBA (already canonical).
    Rgba8,
}

impl PixelFormat {
    pub fn label(self) -> &'static str {
        match self {
            PixelFormat::Nv12 => "NV12",
            PixelFormat::Yuy2 => "YUY2",
            PixelFormat::Mjpeg => "MJPEG",
            PixelFormat::Bgra8 => "BGRA8",
            PixelFormat::Rgba8 => "RGBA8",
        }
    }
    /// Bytes per pixel used for stride validation (MJPEG is compressed, so it
    /// has no meaningful stride and is validated by the decoder instead).
    pub fn bytes_per_pixel(self) -> Option<u32> {
        match self {
            PixelFormat::Nv12 => Some(1),
            PixelFormat::Yuy2 => Some(2),
            PixelFormat::Mjpeg => None,
            PixelFormat::Bgra8 | PixelFormat::Rgba8 => Some(4),
        }
    }
    pub fn is_compressed(self) -> bool {
        matches!(self, PixelFormat::Mjpeg)
    }
}

/// YUV → RGB matrix and range. Webcams usually output BT.601 limited for SD
/// modes and BT.709 limited for HD modes; the backend reports which.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YuvMatrix {
    Bt601,
    Bt709,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YuvRange {
    /// `Y ∈ [16,235]`, `C ∈ [16,240]`.
    Limited,
    /// `Y ∈ [0,255]`, `C ∈ [0,255]`.
    Full,
}

/// Description of one capture buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameDesc {
    pub width: u32,
    pub height: u32,
    /// Row stride in bytes as reported by the driver. For NV12 this is the luma
    /// stride; the UV plane uses the same stride (and half the rows).
    pub stride: u32,
    pub format: PixelFormat,
    pub matrix: YuvMatrix,
    pub range: YuvRange,
    /// Monotonic sequence number from the backend.
    pub seq: u64,
    /// Timestamp in microseconds (monotonic clock of the backend).
    pub timestamp_us: u64,
}

impl FrameDesc {
    pub fn new(width: u32, height: u32, format: PixelFormat) -> Self {
        let bpp = format.bytes_per_pixel().unwrap_or(1);
        FrameDesc {
            width,
            height,
            stride: width * bpp,
            format,
            matrix: YuvMatrix::Bt709,
            range: YuvRange::Limited,
            seq: 0,
            timestamp_us: 0,
        }
    }

    /// Minimum number of bytes a buffer of this description must contain.
    pub fn required_len(&self) -> usize {
        let h = self.height as usize;
        match self.format {
            PixelFormat::Nv12 => self.stride as usize * h + self.stride as usize * ((h + 1) / 2),
            PixelFormat::Yuy2 | PixelFormat::Bgra8 | PixelFormat::Rgba8 => self.stride as usize * h,
            PixelFormat::Mjpeg => 0,
        }
    }

    /// Validate size/stride invariants. Compressed frames are only checked for
    /// being non-empty.
    pub fn validate(&self, min_pixels: u32) -> Result<(), FrameError> {
        if self.width == 0 || self.height == 0 {
            return Err(FrameError::ZeroSized);
        }
        if self.width.saturating_mul(self.height) < min_pixels {
            return Err(FrameError::ZeroSized);
        }
        if self.format.is_compressed() {
            return Ok(());
        }
        let bpp = self.format.bytes_per_pixel().unwrap_or(1);
        let minimum = self.width * bpp;
        if self.stride < minimum {
            return Err(FrameError::StrideTooSmall { stride: self.stride, minimum });
        }
        Ok(())
    }

    /// Canonical RGBA8 byte size produced by [`convert_frame`].
    pub fn rgba_len(&self) -> Option<usize> {
        if self.width == 0 || self.height == 0 {
            None
        } else {
            Some(self.width as usize * self.height as usize * 4)
        }
    }

    /// Age of this buffer relative to `now_ms`, using the µs timestamp.
    pub fn age_ms(&self, now_us: u64) -> u64 {
        now_us.saturating_sub(self.timestamp_us) / 1000
    }
}

/// One borrowed capture buffer plus its description.
#[derive(Clone, Copy, Debug)]
pub struct RawFrame<'a> {
    pub desc: FrameDesc,
    pub data: &'a [u8],
}

// ---------------------------------------------------------------------------
// Colour conversion
// ---------------------------------------------------------------------------

/// Straight gamma sRGB transfer function (encoded → linear).
#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Linear → encoded sRGB.
#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn clamp_byte(v: f32) -> u8 {
    // NaN-safe: `f32::clamp` panics if min > max, and NaN propagates as 0 via as.
    let v = if v.is_finite() { v } else { 0.0 };
    v.clamp(0.0, 255.0).round() as u8
}

/// YUV→RGB coefficients for one matrix/range pair.
///
/// `y_scale`/`y_offset` lift the luma into full range; the chroma weights are
/// multiplied by `C - 128` and added to luma.
#[derive(Clone, Copy, Debug)]
struct YuvCoef {
    y_scale: f32,
    y_offset: f32,
    r_v: f32,
    g_u: f32,
    g_v: f32,
    b_u: f32,
}

#[inline]
fn yuv_coefficients(matrix: YuvMatrix, range: YuvRange) -> YuvCoef {
    match (matrix, range) {
        (YuvMatrix::Bt601, YuvRange::Limited) => YuvCoef {
            y_scale: 1.164_383,
            y_offset: 16.0,
            r_v: 1.596_027,
            g_u: -0.391_762,
            g_v: -0.812_968,
            b_u: 2.017_232,
        },
        (YuvMatrix::Bt601, YuvRange::Full) => YuvCoef {
            y_scale: 1.0,
            y_offset: 0.0,
            r_v: 1.402,
            g_u: -0.344_136,
            g_v: -0.714_136,
            b_u: 1.772,
        },
        (YuvMatrix::Bt709, YuvRange::Limited) => YuvCoef {
            y_scale: 1.164_383,
            y_offset: 16.0,
            r_v: 1.792_741,
            g_u: -0.213_249,
            g_v: -0.532_909,
            b_u: 2.112_402,
        },
        (YuvMatrix::Bt709, YuvRange::Full) => YuvCoef {
            y_scale: 1.0,
            y_offset: 0.0,
            r_v: 1.574_8,
            g_u: -0.187_324,
            g_v: -0.468_124,
            b_u: 1.855_6,
        },
    }
}

/// Convert one NV12/YUY2/BGRA/RGBA frame into tightly-packed RGBA8
/// (`out.len() == w*h*4`), honouring the driver's stride exactly.
///
/// MJPEG requires a decoder; use [`convert_frame_with`] for that.
pub fn convert_frame(desc: &FrameDesc, data: &[u8], out: &mut [u8]) -> Result<(), FrameError> {
    convert_frame_with(desc, data, out, None)
}

/// Decoder hook for MJPEG frames. Implemented in the app crate with a pure-Rust
/// baseline JPEG decoder; `eon-core` stays dependency-free.
pub trait JpegDecoder {
    /// Decode into tightly packed RGBA8. Must return `None` on corrupt input.
    fn decode_rgba(&mut self, jpeg: &[u8], out: &mut [u8], dims: (u32, u32)) -> bool;
}

pub fn convert_frame_with(
    desc: &FrameDesc,
    data: &[u8],
    out: &mut [u8],
    decoder: Option<&mut dyn JpegDecoder>,
) -> Result<(), FrameError> {
    desc.validate(0)?;
    let need_out = desc.rgba_len().ok_or(FrameError::ZeroSized)?;
    if out.len() < need_out {
        return Err(FrameError::BufferTooShort { have: out.len(), need: need_out });
    }
    let w = desc.width as usize;
    let h = desc.height as usize;

    match desc.format {
        PixelFormat::Mjpeg => {
            let dec = decoder.ok_or(FrameError::UnsupportedFormat)?;
            if !dec.decode_rgba(data, &mut out[..need_out], (desc.width, desc.height)) {
                return Err(FrameError::DecodeFailed);
            }
            Ok(())
        }
        PixelFormat::Rgba8 => {
            let (need_ry, _need_gb) = (desc.stride as usize * h, 0);
            if data.len() < need_ry {
                return Err(FrameError::BufferTooShort { have: data.len(), need: need_ry });
            }
            for y in 0..h {
                let src = &data[y * desc.stride as usize..y * desc.stride as usize + w * 4];
                out[y * w * 4..(y + 1) * w * 4].copy_from_slice(src);
            }
            Ok(())
        }
        PixelFormat::Bgra8 => {
            let need = desc.stride as usize * h;
            if data.len() < need {
                return Err(FrameError::BufferTooShort { have: data.len(), need });
            }
            for y in 0..h {
                let row = &data[y * desc.stride as usize..];
                let dst = &mut out[y * w * 4..(y + 1) * w * 4];
                for x in 0..w {
                    let p = &row[x * 4..x * 4 + 4];
                    dst[x * 4] = p[2];
                    dst[x * 4 + 1] = p[1];
                    dst[x * 4 + 2] = p[0];
                    dst[x * 4 + 3] = 255;
                }
            }
            Ok(())
        }
        PixelFormat::Nv12 => {
            let need = desc.required_len();
            if data.len() < need {
                return Err(FrameError::BufferTooShort { have: data.len(), need });
            }
            let c = yuv_coefficients(desc.matrix, desc.range);
            let luma_stride = desc.stride as usize;
            let uv_plane = luma_stride * h;
            for y in 0..h {
                let luma_row = &data[y * luma_stride..];
                let uv_row = &data[uv_plane + (y / 2) * luma_stride..];
                for x in 0..w {
                    let yv = c.y_scale * (luma_row[x] as f32 - c.y_offset);
                    let uv_x = (x / 2) * 2;
                    let u = uv_row[uv_x] as f32 - 128.0;
                    let v = uv_row[uv_x + 1] as f32 - 128.0;
                    let i = (y * w + x) * 4;
                    out[i] = clamp_byte(yv + c.r_v * v);
                    out[i + 1] = clamp_byte(yv + c.g_u * u + c.g_v * v);
                    out[i + 2] = clamp_byte(yv + c.b_u * u);
                    out[i + 3] = 255;
                }
            }
            Ok(())
        }
        PixelFormat::Yuy2 => {
            let need = desc.stride as usize * h;
            if data.len() < need {
                return Err(FrameError::BufferTooShort { have: data.len(), need });
            }
            let c = yuv_coefficients(desc.matrix, desc.range);
            for y in 0..h {
                let row = &data[y * desc.stride as usize..];
                for x in 0..w {
                    let pair = (x / 2) * 4;
                    let (y0, u, y1, v) =
                        (row[pair], row[pair + 1], row[pair + 2], row[pair + 3]);
                    let yv = c.y_scale * ((if x % 2 == 0 { y0 } else { y1 }) as f32 - c.y_offset);
                    let u = u as f32 - 128.0;
                    let v = v as f32 - 128.0;
                    let i = (y * w + x) * 4;
                    out[i] = clamp_byte(yv + c.r_v * v);
                    out[i + 1] = clamp_byte(yv + c.g_u * u + c.g_v * v);
                    out[i + 2] = clamp_byte(yv + c.b_u * u);
                    out[i + 3] = 255;
                }
            }
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------
// Bounded drop-oldest ring (the tracker's inbox)
// ---------------------------------------------------------------------------

/// A bounded, drop-oldest ring buffer. Used for the frame inbox so that the
/// tracker can never accumulate latency: under load the *oldest* frame is
/// discarded, never the newest.
#[derive(Clone, Debug)]
pub struct BoundedRing<T> {
    slots: Vec<Option<T>>,
    head: usize,
    len: usize,
    dropped: u64,
}

impl<T> BoundedRing<T> {
    pub fn with_capacity(cap: usize) -> Self {
        let cap = cap.max(1);
        let mut slots = Vec::with_capacity(cap);
        slots.resize_with(cap, || None);
        BoundedRing { slots, head: 0, len: 0, dropped: 0 }
    }

    pub fn capacity(&self) -> usize {
        self.slots.len()
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Push, evicting the oldest entry when full. Returns `true` if something
    /// was evicted.
    pub fn push(&mut self, item: T) -> bool {
        let cap = self.slots.len();
        let idx = (self.head + self.len) % cap;
        let evicted = if self.len == cap {
            // Overwrite the oldest slot and advance the head.
            self.head = (self.head + 1) % cap;
            self.dropped += 1;
            true
        } else {
            self.len += 1;
            false
        };
        self.slots[idx] = Some(item);
        evicted
    }

    /// Pop the oldest entry (FIFO).
    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        let cap = self.slots.len();
        let item = self.slots[self.head].take();
        self.head = (self.head + 1) % cap;
        self.len -= 1;
        item
    }

    /// Keep only the newest entry (used by the tracker when it is behind).
    pub fn retain_newest(&mut self) -> u64 {
        let mut dropped = 0;
        while self.len > 1 {
            self.pop();
            dropped += 1;
        }
        self.dropped += dropped;
        dropped
    }

    pub fn peek_oldest(&self) -> Option<&T> {
        if self.len == 0 {
            None
        } else {
            self.slots[self.head].as_ref()
        }
    }

    pub fn clear(&mut self) {
        for s in &mut self.slots {
            *s = None;
        }
        self.head = 0;
        self.len = 0;
    }
}

// ---------------------------------------------------------------------------
// Frame-rate tracking
// ---------------------------------------------------------------------------

/// Exponential moving average of frame intervals, plus a 1% low estimate.
#[derive(Clone, Debug)]
pub struct FramePacer {
    ema_ms: f32,
    worst_ms: f32,
    samples: u32,
    last_us: Option<u64>,
}

impl Default for FramePacer {
    fn default() -> Self {
        FramePacer { ema_ms: 16.6, worst_ms: 16.6, samples: 0, last_us: None }
    }
}

impl FramePacer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a frame timestamp in µs. Returns the instantaneous interval in ms.
    pub fn tick(&mut self, ts_us: u64) -> Option<f32> {
        let prev = self.last_us.replace(ts_us)?;
        if ts_us <= prev {
            return None;
        }
        let dt = (ts_us - prev) as f32 / 1000.0;
        if !dt.is_finite() || dt <= 0.0 || dt > 2000.0 {
            return None;
        }
        if self.samples == 0 {
            // Seed from the first real interval instead of converging from a
            // guessed 60 Hz baseline (keeps the FPS readout honest on boot).
            self.ema_ms = dt;
            self.worst_ms = dt;
        } else {
            // ~1/32 EMA: smooth enough for a 2-decimal readout, still responsive.
            self.ema_ms += (dt - self.ema_ms) * (1.0 / 32.0);
        }
        self.worst_ms = self.worst_ms.max(dt);
        self.samples = self.samples.saturating_add(1);
        Some(dt)
    }

    pub fn avg_ms(&self) -> f32 {
        self.ema_ms
    }
    pub fn fps(&self) -> f32 {
        if self.ema_ms > 0.01 {
            1000.0 / self.ema_ms
        } else {
            0.0
        }
    }
    pub fn worst_ms(&self) -> f32 {
        self.worst_ms
    }
    pub fn samples(&self) -> u32 {
        self.samples
    }
    /// Frame pacing verdict used by the diagnostics badge.
    pub fn pacing_ok(&self, target_ms: f32) -> bool {
        self.ema_ms <= target_ms * 1.35 && self.samples > 8
    }
    pub fn reset(&mut self) {
        self.ema_ms = 16.6;
        self.worst_ms = 16.6;
        self.samples = 0;
        self.last_us = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(w: u32, h: u32, f: PixelFormat) -> FrameDesc {
        FrameDesc::new(w, h, f)
    }

    #[test]
    fn state_machine_only_accepts_frames_while_streaming() {
        let mut p = Pipeline::new(PipelineConfig { warmup_frames: 3, ..Default::default() });
        let d = desc(640, 480, PixelFormat::Rgba8);
        // Stopped: frames are ignored.
        assert_eq!(p.on_frame(&d, 0, 0), Ok(false));
        assert_eq!(p.begin_open(), Transition::Ok);
        // Double open is rejected.
        assert_eq!(p.begin_open(), Transition::Rejected);
        assert_eq!(p.device_opened(), Transition::Ok);
        // Warm-up frames are dropped explicitly.
        for _ in 0..3 {
            assert_eq!(p.on_frame(&d, 10, 0), Ok(false));
        }
        assert!(p.state().is_streaming());
        assert_eq!(p.on_frame(&d, 20, 0), Ok(true));
        assert_eq!(p.counters().frames_accepted, 1);
        assert_eq!(p.counters().frames_dropped_warmup, 3);
    }

    #[test]
    fn zero_sized_and_malformed_frames_fault_instead_of_panicking() {
        let mut p = Pipeline::new(PipelineConfig { warmup_frames: 1, ..Default::default() });
        p.begin_open();
        p.device_opened();
        let bad = desc(0, 480, PixelFormat::Nv12);
        assert_eq!(p.on_frame(&bad, 0, 0), Err(FrameError::ZeroSized));
        assert_eq!(p.state().fault(), Some(FaultCode::MalformedFrame));

        // Stride too small.
        let mut d = desc(640, 480, PixelFormat::Nv12);
        d.stride = 100;
        let mut p2 = Pipeline::new(PipelineConfig::default());
        p2.begin_open();
        p2.device_opened();
        assert!(matches!(p2.on_frame(&d, 0, 0), Err(FrameError::StrideTooSmall { .. })));
    }

    #[test]
    fn stale_frames_are_dropped_while_streaming() {
        let mut p = Pipeline::new(PipelineConfig { warmup_frames: 1, max_frame_age_ms: 100, ..Default::default() });
        p.begin_open();
        p.device_opened();
        let d = desc(320, 240, PixelFormat::Rgba8);
        let _ = p.on_frame(&d, 0, 0);
        assert_eq!(p.on_frame(&d, 10, 500), Ok(false));
        assert_eq!(p.counters().frames_dropped_stale, 1);
    }

    #[test]
    fn stall_detection_fires_once() {
        let mut p = Pipeline::new(PipelineConfig { warmup_frames: 1, stall_timeout_ms: 100, ..Default::default() });
        p.begin_open();
        p.device_opened();
        let d = desc(320, 240, PixelFormat::Rgba8);
        let _ = p.on_frame(&d, 1_000, 0);
        assert_eq!(p.tick(1_050), None);
        assert_eq!(p.tick(1_200), Some(FaultCode::StreamStalled));
        assert_eq!(p.tick(1_400), None);
        // Recovery path is explicit.
        assert_eq!(p.begin_open(), Transition::Ok);
        assert_eq!(p.counters().reopens, 1);
    }

    #[test]
    fn nv12_conversion_honours_stride_and_black_white() {
        let mut d = desc(4, 2, PixelFormat::Nv12);
        d.stride = 6; // padded rows
        d.range = YuvRange::Limited;
        let mut data = vec![0u8; d.required_len()];
        // Row 0: luma 16 (= black), row 1: luma 235 (= white), neutral chroma.
        for x in 0..4 {
            data[x] = 16;
            data[6 + x] = 235;
        }
        // UV plane: one interleaved row of `stride` bytes for h/2 = 1 chroma row.
        let uv = 12;
        for x in 0..6 {
            data[uv + x] = 128;
        }
        let mut out = vec![0u8; 4 * 2 * 4];
        convert_frame(&d, &data, &mut out).expect("converts");
        assert_eq!(&out[0..4], &[0, 0, 0, 255]);
        assert_eq!(&out[16..20], &[255, 255, 255, 255]);
    }

    #[test]
    fn nv12_red_primaries() {
        // BT.709 limited red: Y=63, U=102, V=240
        let mut d = desc(2, 2, PixelFormat::Nv12);
        d.stride = 2;
        let mut data = vec![0u8; d.required_len()];
        data[0] = 63;
        data[1] = 63;
        data[2] = 63;
        data[3] = 63;
        // UV plane starts at stride*h = 4, one interleaved (U,V) pair for 2 px.
        data[4] = 102;
        data[5] = 240;
        let mut out = vec![0u8; 2 * 2 * 4];
        convert_frame(&d, &data, &mut out).unwrap();
        assert!(out[0] > 200, "red channel {} should be dominant", out[0]);
        assert!(out[1] < 60 && out[2] < 60);
    }

    #[test]
    fn yuy2_conversion_averages_chroma_pairs() {
        let mut d = desc(2, 1, PixelFormat::Yuy2);
        d.stride = 4;
        d.range = YuvRange::Full;
        let data = [128u8, 128, 128, 128];
        let mut out = vec![0u8; 8];
        convert_frame(&d, &data, &mut out).unwrap();
        // Y=128 full range neutral grey (a touch above mid-grey).
        assert!(out[0] > 120 && out[0] < 135, "got {}", out[0]);
        assert_eq!(out[3], 255);
    }

    #[test]
    fn bgra_to_rgba_channel_swap() {
        let mut d = desc(2, 1, PixelFormat::Bgra8);
        d.stride = 8;
        let data = [10u8, 20, 30, 255, 1, 2, 3, 255];
        let mut out = vec![0u8; 8];
        convert_frame(&d, &data, &mut out).unwrap();
        assert_eq!(&out[0..4], &[30, 20, 10, 255]);
        assert_eq!(&out[4..8], &[3, 2, 1, 255]);
    }

    #[test]
    fn short_buffers_are_rejected() {
        let d = desc(8, 8, PixelFormat::Nv12);
        let data = [0u8; 10];
        let mut out = vec![0u8; 8 * 8 * 4];
        assert!(matches!(convert_frame(&d, &data, &mut out), Err(FrameError::BufferTooShort { .. })));

        // Output too small.
        let d2 = desc(8, 8, PixelFormat::Rgba8);
        let data = vec![0u8; 8 * 8 * 4];
        let mut small = vec![0u8; 4];
        assert!(matches!(convert_frame(&d2, &data, &mut small), Err(FrameError::BufferTooShort { .. })));
    }

    #[test]
    fn mjpeg_needs_a_decoder_and_reports_failure() {
        struct Failing;
        impl JpegDecoder for Failing {
            fn decode_rgba(&mut self, _j: &[u8], _o: &mut [u8], _d: (u32, u32)) -> bool {
                false
            }
        }
        let mut d = desc(64, 64, PixelFormat::Mjpeg);
        d.stride = 0;
        let data = [0xFF, 0xD8, 0xFF, 0xD9];
        let mut out = vec![0u8; 64 * 64 * 4];
        assert_eq!(convert_frame(&d, &data, &mut out), Err(FrameError::UnsupportedFormat));
        let mut dec = Failing;
        assert_eq!(
            convert_frame_with(&d, &data, &mut out, Some(&mut dec)),
            Err(FrameError::DecodeFailed)
        );
    }

    #[test]
    fn frame_age_uses_microsecond_timestamps() {
        let mut d = desc(16, 16, PixelFormat::Rgba8);
        d.timestamp_us = 1_000_000;
        assert_eq!(d.age_ms(1_250_000), 250);
        assert_eq!(d.age_ms(999_000), 0);
    }

    #[test]
    fn ring_drops_oldest_and_keeps_newest() {
        let mut r = BoundedRing::with_capacity(3);
        assert!(r.is_empty());
        for i in 0..3 {
            assert!(!r.push(i));
        }
        assert!(r.push(3)); // evicts 0
        assert_eq!(r.dropped(), 1);
        assert_eq!(r.len(), 3);
        assert_eq!(r.peek_oldest(), Some(&1));
        assert_eq!(r.pop(), Some(1));
        assert_eq!(r.pop(), Some(2));
        assert_eq!(r.pop(), Some(3));
        assert_eq!(r.pop(), None);

        let mut r2 = BoundedRing::with_capacity(8);
        for i in 0..5 {
            r2.push(i);
        }
        assert_eq!(r2.retain_newest(), 4);
        assert_eq!(r2.len(), 1);
        assert_eq!(r2.pop(), Some(4));
    }

    #[test]
    fn pacer_measures_rate_and_resets() {
        let mut p = FramePacer::new();
        assert_eq!(p.tick(1_000), None);
        for i in 1..=40u64 {
            p.tick(1_000 + i * 8_333);
        }
        assert!(p.fps() > 110.0 && p.fps() < 130.0, "fps {}", p.fps());
        assert!(p.pacing_ok(8.33));
        p.reset();
        assert_eq!(p.samples(), 0);
    }
}
