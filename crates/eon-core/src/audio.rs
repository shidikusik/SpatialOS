//! Spatial interaction audio: voice synthesis, equal-power panning, distance
//! attenuation and the lock-free single-producer/single-consumer queue that
//! carries events from the UI thread to the audio callback.
//!
//! The audio thread never locks, never allocates and never blocks: the UI
//! thread pushes [`SoundEvent`]s into an [`SpscProducer`], the callback pops
//! them at the top of each block and renders into the output buffers. If the
//! queue is full the *oldest* event is dropped (the UI already showed the
//! feedback visually by then).

use core::cell::UnsafeCell;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::shell::SoundKind;

// ---------------------------------------------------------------------------
// Lock-free SPSC ring
// ---------------------------------------------------------------------------

struct RingInner<T, const N: usize> {
    slots: [UnsafeCell<MaybeUninit<T>>; N],
    /// Next write index (monotonic, wrapped by producer only).
    write: AtomicUsize,
    /// Next read index (monotonic, wrapped by consumer only).
    read: AtomicUsize,
    pub dropped: AtomicUsize,
}

// SAFETY: the ring hands out at most one producer and one consumer handle, and
// the slots they touch are disjoint by construction (write index < read + N).
unsafe impl<T: Send, const N: usize> Send for RingInner<T, N> {}
unsafe impl<T: Send, const N: usize> Sync for RingInner<T, N> {}

/// The producer half of a lock-free SPSC queue.
pub struct SpscProducer<T: Copy, const N: usize> {
    inner: Arc<RingInner<T, N>>,
}

/// The consumer half of a lock-free SPSC queue.
pub struct SpscConsumer<T: Copy, const N: usize> {
    inner: Arc<RingInner<T, N>>,
}

/// Create a connected producer/consumer pair.
pub fn spsc<T: Copy + Send, const N: usize>() -> (SpscProducer<T, N>, SpscConsumer<T, N>) {
    let inner = Arc::new(RingInner {
        slots: core::array::from_fn(|_| UnsafeCell::new(MaybeUninit::uninit())),
        write: AtomicUsize::new(0),
        read: AtomicUsize::new(0),
        dropped: AtomicUsize::new(0),
    });
    (SpscProducer { inner: inner.clone() }, SpscConsumer { inner })
}

impl<T: Copy, const N: usize> SpscProducer<T, N> {
    /// Push a value. Returns `false` when the queue is full (value dropped).
    pub fn push(&self, value: T) -> bool {
        let write = self.inner.write.load(Ordering::Relaxed);
        let read = self.inner.read.load(Ordering::Acquire);
        if write.wrapping_sub(read) >= N {
            self.inner.dropped.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        // SAFETY: the slot at `write % N` is not being read: the consumer only
        // reads slots in [read, write), and we just verified there is room.
        unsafe {
            let slot = self.inner.slots[write % N].get();
            slot.write(MaybeUninit::new(value));
        }
        self.inner.write.store(write.wrapping_add(1), Ordering::Release);
        true
    }

    pub fn len(&self) -> usize {
        self.inner
            .write
            .load(Ordering::Relaxed)
            .wrapping_sub(self.inner.read.load(Ordering::Acquire))
            .min(N)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn dropped(&self) -> usize {
        self.inner.dropped.load(Ordering::Relaxed)
    }
}

impl<T: Copy, const N: usize> SpscConsumer<T, N> {
    /// Pop the oldest value.
    pub fn pop(&self) -> Option<T> {
        let read = self.inner.read.load(Ordering::Relaxed);
        let write = self.inner.write.load(Ordering::Acquire);
        if read == write {
            return None;
        }
        // SAFETY: the producer publishes a slot only after writing it, and only
        // we advance `read`, so this slot is fully initialised and ours.
        let value = unsafe { (*self.inner.slots[read % N].get()).assume_init() };
        self.inner.read.store(read.wrapping_add(1), Ordering::Release);
        Some(value)
    }

    pub fn len(&self) -> usize {
        self.inner
            .write
            .load(Ordering::Acquire)
            .wrapping_sub(self.inner.read.load(Ordering::Relaxed))
            .min(N)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn dropped(&self) -> usize {
        self.inner.dropped.load(Ordering::Relaxed)
    }
}

// ---------------------------------------------------------------------------
// Sound design
// ---------------------------------------------------------------------------

/// A fully resolved sound request (already in world terms).
#[derive(Clone, Copy, Debug)]
pub struct SoundEvent {
    pub kind: SoundKind,
    /// `-1..1` equal-power pan, derived from the world x position.
    pub pan: f32,
    /// Distance from the listener in metres (attenuates and darkens).
    pub distance_m: f32,
    /// Extra gain multiplier from the UI.
    pub gain: f32,
    /// Absolute pitch in Hz; `0.0` means "use the voice's designed frequency".
    /// Set by the synth applet so pads play their actual scale degrees.
    pub freq_hz: f32,
}

impl SoundEvent {
    pub fn new(kind: SoundKind, pan: f32, distance_m: f32, gain: f32) -> Self {
        SoundEvent {
            kind,
            pan: pan.clamp(-1.0, 1.0),
            distance_m: distance_m.max(0.0),
            gain: gain.clamp(0.0, 2.0),
            freq_hz: 0.0,
        }
    }

    /// A pitched one-shot (synth pads). Frequencies outside `20..=8000` Hz are
    /// clamped: a bad pad index must never produce a silent or screeching voice.
    pub fn pitched(
        kind: SoundKind,
        freq_hz: f32,
        pan: f32,
        distance_m: f32,
        gain: f32,
    ) -> Self {
        let mut ev = SoundEvent::new(kind, pan, distance_m, gain);
        ev.freq_hz = if freq_hz.is_finite() {
            freq_hz.clamp(20.0, 8000.0)
        } else {
            0.0
        };
        ev
    }

    /// Pitched variant positioned in world space (used by the synth applet).
    pub fn pitched_from_world(kind: SoundKind, freq_hz: f32, world_x: f32, world_z: f32, gain: f32) -> Self {
        let mut ev = SoundEvent::from_world(kind, world_x, world_z, gain);
        ev.freq_hz = if freq_hz.is_finite() {
            freq_hz.clamp(20.0, 8000.0)
        } else {
            0.0
        };
        ev
    }

    /// Derive a sound event from a world position, so audio and visuals agree.
    pub fn from_world(kind: SoundKind, world_x: f32, world_z: f32, gain: f32) -> Self {
        // The listener sits at the origin looking down -z.
        let distance = (world_x * world_x + world_z * world_z).sqrt().max(0.05);
        let pan = (world_x / (distance * 0.9)).clamp(-1.0, 1.0);
        SoundEvent::new(kind, pan, distance, gain)
    }
}

/// Equal-power pan gains for `pan ∈ [-1, 1]`.
pub fn pan_gains(pan: f32) -> (f32, f32) {
    let p = ((pan.clamp(-1.0, 1.0) + 1.0) * 0.5) * core::f32::consts::FRAC_PI_2;
    (p.cos(), p.sin())
}

/// Distance attenuation `1 / (1 + d/ref)`, the classic inverse-distance rolloff
/// with a near-field reference so close sounds stay clean.
pub fn distance_gain(distance_m: f32) -> f32 {
    let d = distance_m.max(0.0);
    (1.0 / (1.0 + d / 0.85)).clamp(0.0, 1.0)
}

/// One-pole low-pass used both as a "distance damping" filter and as the synth
/// tone control.
#[derive(Clone, Copy, Debug, Default)]
pub struct OnePole {
    coeff: f32,
    z: f32,
}

impl OnePole {
    /// Set the cutoff (Hz) and return the smoothing coefficient.
    pub fn set_cutoff(&mut self, cutoff_hz: f32, sample_rate: f32) -> f32 {
        let nyquist = (sample_rate * 0.5).max(1.0);
        let c = (cutoff_hz / nyquist).clamp(1e-4, 0.999);
        let a = 1.0 - (-2.0 * core::f32::consts::PI * c).exp();
        self.coeff = a;
        a
    }

    pub fn process(&mut self, x: f32) -> f32 {
        let a = self.coeff.clamp(1e-4, 1.0);
        self.z += a * (x - self.z);
        if !self.z.is_finite() {
            self.z = 0.0;
        }
        self.z
    }

    pub fn reset(&mut self) {
        self.z = 0.0;
    }
}

// ---------------------------------------------------------------------------
// Voices
// ---------------------------------------------------------------------------

/// Oscillator shapes used by the UI sounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wave {
    Sine,
    Triangle,
    Square,
    Noise,
}

/// Per-sound design parameters.
#[derive(Clone, Copy, Debug)]
pub struct VoiceSpec {
    pub wave: Wave,
    pub freq_hz: f32,
    /// Pitch glide multiplier reached at the end of the envelope (1 = none).
    pub pitch_end: f32,
    pub attack_ms: f32,
    pub decay_ms: f32,
    pub sustain: f32,
    /// How long the sustain plateau lasts before the release stage begins.
    /// Every UI sound is a one-shot: nothing sustains indefinitely.
    pub hold_ms: f32,
    pub release_ms: f32,
    pub cutoff_hz: f32,
    /// Post-envelope gain.
    pub gain: f32,
}

impl VoiceSpec {
    pub fn for_kind(kind: SoundKind) -> VoiceSpec {
        match kind {
            SoundKind::HoverTick => VoiceSpec {
                wave: Wave::Sine,
                freq_hz: 2100.0,
                pitch_end: 1.35,
                attack_ms: 1.0,
                decay_ms: 18.0,
                sustain: 0.0,
                hold_ms: 0.0,
                release_ms: 12.0,
                cutoff_hz: 7000.0,
                gain: 0.10,
            },
            SoundKind::PinchSnap => VoiceSpec {
                wave: Wave::Triangle,
                freq_hz: 1150.0,
                pitch_end: 0.82,
                attack_ms: 0.6,
                decay_ms: 34.0,
                sustain: 0.05,
                hold_ms: 18.0,
                release_ms: 28.0,
                cutoff_hz: 5200.0,
                gain: 0.22,
            },
            SoundKind::MenuBloom => VoiceSpec {
                wave: Wave::Sine,
                freq_hz: 392.0,
                pitch_end: 1.5,
                attack_ms: 40.0,
                decay_ms: 220.0,
                sustain: 0.25,
                hold_ms: 90.0,
                release_ms: 320.0,
                cutoff_hz: 4200.0,
                gain: 0.26,
            },
            SoundKind::ReleaseThud => VoiceSpec {
                wave: Wave::Sine,
                freq_hz: 96.0,
                pitch_end: 0.62,
                attack_ms: 1.0,
                decay_ms: 90.0,
                sustain: 0.0,
                hold_ms: 0.0,
                release_ms: 110.0,
                cutoff_hz: 420.0,
                gain: 0.32,
            },
            SoundKind::SheetSlide => VoiceSpec {
                wave: Wave::Noise,
                freq_hz: 700.0,
                pitch_end: 1.9,
                attack_ms: 12.0,
                decay_ms: 140.0,
                sustain: 0.1,
                hold_ms: 60.0,
                release_ms: 180.0,
                cutoff_hz: 2600.0,
                gain: 0.14,
            },
            SoundKind::SynthNote => VoiceSpec {
                wave: Wave::Triangle,
                freq_hz: 220.0,
                pitch_end: 1.0,
                attack_ms: 4.0,
                decay_ms: 110.0,
                sustain: 0.42,
                hold_ms: 70.0,
                release_ms: 340.0,
                cutoff_hz: 3400.0,
                gain: 0.34,
            },
            SoundKind::ErrorBuzz => VoiceSpec {
                wave: Wave::Square,
                freq_hz: 110.0,
                pitch_end: 1.0,
                attack_ms: 2.0,
                decay_ms: 160.0,
                sustain: 0.4,
                hold_ms: 80.0,
                release_ms: 120.0,
                cutoff_hz: 900.0,
                gain: 0.16,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EnvStage {
    Idle,
    Attack,
    Decay,
    Sustain,
    Release,
}

/// A single synth voice.
#[derive(Clone, Copy, Debug)]
pub struct Voice {
    spec: VoiceSpec,
    stage: EnvStage,
    phase: f32,
    env: f32,
    elapsed_s: f32,
    /// Resolved start frequency (designed default or a caller-supplied pitch).
    base_freq_hz: f32,
    freq_hz: f32,
    pitch_end: f32,
    gain_l: f32,
    gain_r: f32,
    filter: OnePole,
    noise_state: u32,
    active: bool,
}

impl Voice {
    pub const IDLE: Voice = Voice {
        spec: VoiceSpec {
            wave: Wave::Sine,
            freq_hz: 440.0,
            pitch_end: 1.0,
            attack_ms: 1.0,
            decay_ms: 1.0,
            sustain: 0.0,
            hold_ms: 0.0,
            release_ms: 1.0,
            cutoff_hz: 8000.0,
            gain: 1.0,
        },
        stage: EnvStage::Idle,
        phase: 0.0,
        env: 0.0,
        elapsed_s: 0.0,
        base_freq_hz: 440.0,
        freq_hz: 440.0,
        pitch_end: 1.0,
        gain_l: 0.0,
        gain_r: 0.0,
        filter: OnePole { coeff: 0.5, z: 0.0 },
        noise_state: 0x1234_5678,
        active: false,
    };

    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Start this voice for a sound event.
    pub fn trigger(&mut self, ev: SoundEvent, sample_rate: f32) {
        let spec = VoiceSpec::for_kind(ev.kind);
        let (gl, gr) = pan_gains(ev.pan);
        let att = distance_gain(ev.distance_m);
        // Close sounds stay bright, distant ones get darker (distance damping).
        let cutoff = spec.cutoff_hz * (0.35 + 0.65 * att);
        *self = Voice {
            spec,
            stage: EnvStage::Attack,
            phase: 0.0,
            env: 0.0,
            elapsed_s: 0.0,
            base_freq_hz: if ev.freq_hz > 0.0 { ev.freq_hz } else { spec.freq_hz },
            freq_hz: if ev.freq_hz > 0.0 { ev.freq_hz } else { spec.freq_hz },
            pitch_end: spec.pitch_end,
            gain_l: gl * att * ev.gain,
            gain_r: gr * att * ev.gain,
            filter: OnePole { coeff: 0.5, z: 0.0 },
            noise_state: 0x9E37_79B9 ^ (ev.kind as u32).wrapping_mul(2654435761),
            active: true,
        };
        self.filter.set_cutoff(cutoff.max(120.0), sample_rate);
    }

    fn next_noise(&mut self) -> f32 {
        // xorshift32 → float in [-1, 1)
        let mut x = self.noise_state.max(1);
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.noise_state = x;
        (x as f32 / u32::MAX as f32) * 2.0 - 1.0
    }

    fn oscillator(&mut self) -> f32 {
        let phase = self.phase;
        match self.spec.wave {
            Wave::Sine => (phase * core::f32::consts::TAU).sin(),
            Wave::Triangle => {
                let t = phase * 4.0;
                if t < 1.0 {
                    t
                } else if t < 3.0 {
                    2.0 - t
                } else {
                    t - 4.0
                }
            }
            Wave::Square => {
                if phase < 0.5 {
                    0.55
                } else {
                    -0.55
                }
            }
            Wave::Noise => self.next_noise() * 0.7,
        }
    }

    /// Render one sample; returns `(left, right)`.
    pub fn render(&mut self, sample_rate: f32) -> (f32, f32) {
        if !self.active {
            return (0.0, 0.0);
        }
        let dt = 1.0 / sample_rate.max(8000.0);
        self.elapsed_s += dt;

        // --- envelope ---
        let attack = (self.spec.attack_ms * 0.001).max(1e-4);
        let decay = (self.spec.decay_ms * 0.001).max(1e-4);
        let release = (self.spec.release_ms * 0.001).max(1e-4);
        match self.stage {
            EnvStage::Attack => {
                self.env += dt / attack;
                if self.env >= 1.0 {
                    self.env = 1.0;
                    self.stage = EnvStage::Decay;
                }
            }
            EnvStage::Decay => {
                let k = (-dt / decay * 4.0).exp();
                self.env = self.spec.sustain + (self.env - self.spec.sustain) * k;
                if (self.env - self.spec.sustain).abs() < 0.01 {
                    self.stage = EnvStage::Sustain;
                }
            }
            EnvStage::Sustain => {
                // One-shot semantics: the plateau lasts `hold_ms`, then release.
                let hold = (attack + decay + self.spec.hold_ms * 0.001).max(0.0);
                if self.spec.sustain <= 0.001 || self.elapsed_s >= hold {
                    self.stage = EnvStage::Release;
                }
            }
            EnvStage::Release => {
                self.env *= (-dt / release * 6.0).exp();
                if self.env < 0.0008 {
                    self.active = false;
                    self.stage = EnvStage::Idle;
                    return (0.0, 0.0);
                }
            }
            EnvStage::Idle => return (0.0, 0.0),
        }

        // --- pitch glide ---
        let life = (self.spec.attack_ms + self.spec.decay_ms + self.spec.release_ms) * 0.001;
        let progress = (self.elapsed_s / life.max(1e-3)).clamp(0.0, 1.0);
        // Glide is relative to the *resolved* start pitch, so a synth note keeps
        // its scale degree instead of snapping back to the designed default.
        self.freq_hz = self.base_freq_hz * (1.0 + (self.pitch_end - 1.0) * progress);
        self.phase += self.freq_hz * dt;
        if self.phase >= 1.0 {
            self.phase -= self.phase.floor();
        }

        let raw = self.oscillator() * self.env * self.spec.gain;
        let filtered = self.filter.process(raw);
        (filtered * self.gain_l, filtered * self.gain_r)
    }
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

/// The audio renderer. Owned by the audio callback thread.
pub struct AudioEngine {
    sample_rate: f32,
    voices: [Voice; 16],
    next_voice: usize,
    master: f32,
    limiter_state: f32,
    pub rendered_frames: u64,
    pub events_played: u64,
}

impl AudioEngine {
    pub fn new(sample_rate: f32) -> Self {
        AudioEngine {
            sample_rate: sample_rate.max(8000.0),
            voices: [Voice::IDLE; 16],
            next_voice: 0,
            master: 0.75,
            limiter_state: 0.0,
            rendered_frames: 0,
            events_played: 0,
        }
    }

    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    pub fn active_voices(&self) -> usize {
        self.voices.iter().filter(|v| v.is_active()).count()
    }

    /// Play an event. Oldest voice is stolen when all 16 are busy.
    pub fn play(&mut self, ev: SoundEvent) {
        // Prefer an idle voice.
        let idx = self
            .voices
            .iter()
            .position(|v| !v.is_active())
            .unwrap_or_else(|| {
                let i = self.next_voice % self.voices.len();
                self.next_voice = self.next_voice.wrapping_add(1);
                i
            });
        self.voices[idx].trigger(ev, self.sample_rate);
        self.events_played = self.events_played.saturating_add(1);
    }

    /// Drain a consumer queue into the engine, then render `frames` samples.
    pub fn render<const N: usize>(
        &mut self,
        consumer: &SpscConsumer<SoundEvent, N>,
        left: &mut [f32],
        right: &mut [f32],
    ) {
        while let Some(ev) = consumer.pop() {
            self.play(ev);
        }
        let frames = left.len().min(right.len());
        for i in 0..frames {
            let mut l = 0.0;
            let mut r = 0.0;
            for v in self.voices.iter_mut() {
                let (a, b) = v.render(self.sample_rate);
                l += a;
                r += b;
            }
            // Gentle soft-clip limiter keeps the master out of the rails.
            let peak = l.abs().max(r.abs());
            self.limiter_state += (peak - self.limiter_state) * 0.002;
            let headroom = if self.limiter_state > 1.0 {
                1.0 / self.limiter_state
            } else {
                1.0
            };
            let g = self.master * headroom;
            left[i] = soft_clip(l * g);
            right[i] = soft_clip(r * g);
            self.rendered_frames += 1;
        }
        // Zero any remainder so a mismatched buffer never carries click noise.
        for s in left.iter_mut().skip(frames) {
            *s = 0.0;
        }
        for s in right.iter_mut().skip(frames) {
            *s = 0.0;
        }
    }
}

/// `tanh`-ish soft clipper, cheap enough for 48 kHz stereo.
#[inline]
pub fn soft_clip(x: f32) -> f32 {
    let x = if x.is_finite() { x } else { 0.0 };
    let a = x.clamp(-3.0, 3.0);
    a * (27.0 + a * a) / (27.0 + 9.0 * a * a)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spsc_preserves_order_and_reports_overflow() {
        let (tx, rx) = spsc::<u32, 4>();
        assert!(tx.is_empty());
        for i in 0..4 {
            assert!(tx.push(i));
        }
        assert!(!tx.push(99), "queue must reject when full");
        assert_eq!(tx.dropped(), 1);
        for i in 0..4 {
            assert_eq!(rx.pop(), Some(i));
        }
        assert_eq!(rx.pop(), None);
        // Wrap-around.
        for i in 10..20 {
            assert!(tx.push(i));
            assert_eq!(rx.pop(), Some(i));
        }
    }

    #[test]
    fn spsc_works_across_threads() {
        let (tx, rx) = spsc::<u32, 64>();
        let handle = std::thread::spawn(move || {
            let mut expected = 0;
            while expected < 500 {
                if let Some(v) = rx.pop() {
                    assert_eq!(v, expected);
                    expected += 1;
                }
            }
            expected
        });
        let mut sent = 0;
        while sent < 500 {
            if tx.push(sent) {
                sent += 1;
            }
        }
        assert_eq!(handle.join().unwrap(), 500);
    }

    #[test]
    fn equal_power_panning() {
        let (l0, r0) = pan_gains(0.0);
        assert!((l0 - r0).abs() < 1e-6);
        let (l, r) = pan_gains(-1.0);
        assert!(l > 0.99 && r < 0.01);
        let (l, r) = pan_gains(1.0);
        assert!(r > 0.99 && l < 0.01);
        // Constant power across the sweep.
        for p in [-1.0, -0.5, 0.0, 0.25, 0.75, 1.0] {
            let (l, r) = pan_gains(p);
            let power = l * l + r * r;
            assert!((power - 1.0).abs() < 1e-4, "pan {p} power {power}");
        }
    }

    #[test]
    fn distance_attenuation_is_monotonic() {
        let mut prev = distance_gain(0.0);
        assert!(prev > 0.99);
        for i in 1..40 {
            let g = distance_gain(i as f32 * 0.1);
            assert!(g <= prev, "gain rose at {}", i as f32 * 0.1);
            prev = g;
        }
        assert!(distance_gain(10.0) < 0.1);
        assert!(distance_gain(-5.0) <= 1.0);
    }

    #[test]
    fn every_sound_kind_sounds_finite_and_decays() {
        for kind in [
            SoundKind::HoverTick,
            SoundKind::PinchSnap,
            SoundKind::MenuBloom,
            SoundKind::ReleaseThud,
            SoundKind::SheetSlide,
            SoundKind::ErrorBuzz,
        ] {
            let mut engine = AudioEngine::new(48_000.0);
            engine.play(SoundEvent::new(kind, 0.0, 0.8, 1.0));
            let mut l = vec![0.0f32; 48_000];
            let mut r = vec![0.0f32; 48_000];
            let (tx, rx) = spsc::<SoundEvent, 8>();
            drop(tx);
            engine.render(&rx, &mut l, &mut r);
            assert!(l.iter().all(|s| s.is_finite()), "{kind:?} produced NaN");
            assert!(r.iter().all(|s| s.is_finite()));
            assert!(l.iter().any(|s| s.abs() > 1e-4), "{kind:?} was silent");
            assert!(l.iter().all(|s| s.abs() <= 1.0 + 1e-3), "{kind:?} clipped");
            // Everything decays away inside two seconds.
            assert!(l[44_000..].iter().all(|s| s.abs() < 1e-3), "{kind:?} never decayed");
            assert_eq!(engine.active_voices(), 0, "{kind:?} left a voice running");
        }
    }

    #[test]
    fn queue_events_reach_the_renderer() {
        let (tx, rx) = spsc::<SoundEvent, 8>();
        let mut engine = AudioEngine::new(48_000.0);
        assert!(tx.push(SoundEvent::new(SoundKind::HoverTick, -0.5, 0.7, 1.0)));
        assert!(tx.push(SoundEvent::from_world(SoundKind::ReleaseThud, 0.4, -0.9, 1.0)));
        let mut l = [0.0f32; 256];
        let mut r = [0.0f32; 256];
        engine.render(&rx, &mut l, &mut r);
        assert_eq!(engine.events_played, 2);
        assert!(engine.active_voices() >= 1);
        assert!(rx.is_empty());
    }

    #[test]
    fn world_position_maps_to_pan_and_distance() {
        let left = SoundEvent::from_world(SoundKind::HoverTick, -0.6, -0.8, 1.0);
        assert!(left.pan < -0.3, "pan {}", left.pan);
        assert!(left.distance_m > 0.8);
        let right = SoundEvent::from_world(SoundKind::HoverTick, 0.6, -0.8, 1.0);
        assert!(right.pan > 0.3);
        let centre = SoundEvent::from_world(SoundKind::HoverTick, 0.0, -0.8, 1.0);
        assert!(centre.pan.abs() < 1e-6);
        assert!((centre.distance_m - 0.8).abs() < 1e-5);
    }

    #[test]
    fn voice_stealing_is_bounded() {
        let mut engine = AudioEngine::new(48_000.0);
        for _ in 0..100 {
            engine.play(SoundEvent::new(SoundKind::MenuBloom, 0.0, 0.5, 1.0));
        }
        assert!(engine.active_voices() <= 16);
        let mut l = [0.0f32; 64];
        let mut r = [0.0f32; 64];
        let (tx, rx) = spsc::<SoundEvent, 4>();
        drop(tx);
        engine.render(&rx, &mut l, &mut r);
        assert!(l.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
    }

    #[test]
    fn limiter_keeps_a_loud_stack_in_range() {
        let mut engine = AudioEngine::new(48_000.0);
        for i in 0..16 {
            engine.play(SoundEvent::new(SoundKind::PinchSnap, (i as f32 / 8.0) - 1.0, 0.2, 2.0));
        }
        let (tx, rx) = spsc::<SoundEvent, 4>();
        drop(tx);
        let mut l = vec![0.0f32; 2048];
        let mut r = vec![0.0f32; 2048];
        engine.render(&rx, &mut l, &mut r);
        assert!(l.iter().all(|s| s.abs() <= 1.0));
        assert!(r.iter().all(|s| s.abs() <= 1.0));
    }
    #[test]
    fn pitched_event_plays_requested_frequency() {
        let sr = 48_000.0f32;
        let mut v = Voice::IDLE;
        v.trigger(SoundEvent::pitched(SoundKind::SynthNote, 880.0, 0.0, 0.6, 1.0), sr);
        let mut last = 0.0f32;
        let mut crossings = 0u32;
        let mut peak = 0.0f32;
        for _ in 0..12_000 {
            let (l, _r) = v.render(sr);
            peak = peak.max(l.abs());
            if (l >= 0.0) != (last >= 0.0) {
                crossings += 1;
            }
            last = l;
        }
        // 0.25 s of 880 Hz ⇒ ≈ 440 sign changes.
        let expected = 2.0 * 880.0 * 0.25;
        assert!((crossings as f32 - expected).abs() < expected * 0.12, "crossings={crossings}");
        assert!(peak > 0.005, "voice must be audible, peak={peak}");
    }

    #[test]
    fn pitched_event_clamps_absurd_frequencies() {
        let ev = SoundEvent::pitched(SoundKind::SynthNote, 1.0e9, 0.0, 0.5, 1.0);
        assert!(ev.freq_hz <= 8000.0 && ev.freq_hz >= 20.0);
        let nan = SoundEvent::pitched(SoundKind::SynthNote, f32::NAN, 0.0, 0.5, 1.0);
        assert_eq!(nan.freq_hz, 0.0);
        // 0 means "use the designed frequency" and stays in range.
        let plain = SoundEvent::new(SoundKind::SynthNote, 0.0, 0.5, 1.0);
        assert_eq!(plain.freq_hz, 0.0);
    }

}
