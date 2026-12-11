//! Signal conditioning for hand telemetry: the 1€ filter, slew limiters and a
//! deterministic PRNG used by the procedural assets and tests.
//!
//! Everything here is allocation-free and `f32`-only so it can run inside the
//! tracking worker without touching the allocator.

/// First-order low-pass with a cutoff expressed in Hz.
#[derive(Clone, Copy, Debug)]
struct LowPass {
    y: f32,
    primed: bool,
}

impl LowPass {
    const fn new() -> Self {
        LowPass { y: 0.0, primed: false }
    }

    fn alpha(cutoff_hz: f32, dt: f32) -> f32 {
        let cutoff = cutoff_hz.max(0.01);
        let tau = 1.0 / (2.0 * core::f32::consts::PI * cutoff);
        1.0 / (1.0 + tau / dt.max(1e-5))
    }

    fn filter(&mut self, x: f32, alpha: f32) -> f32 {
        if !self.primed {
            self.y = x;
            self.primed = true;
        } else {
            self.y += alpha * (x - self.y);
        }
        self.y
    }

    fn reset(&mut self) {
        self.y = 0.0;
        self.primed = false;
    }
}

/// The 1€ filter (Casiez et al. 2012) — adaptive low-pass: heavy smoothing when
/// the signal is slow, light smoothing when it moves fast, so it removes jitter
/// without adding perceptible lag.
///
/// Used for palm position, finger tips, estimated depth and cursor velocity.
#[derive(Clone, Debug)]
pub struct OneEuroFilter {
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    x: LowPass,
    dx: LowPass,
    last: Option<f32>,
    last_t: f32,
    primed_t: bool,
}

impl OneEuroFilter {
    /// `min_cutoff` Hz: lower = smoother at rest (0.8–1.5 is good for hands).
    /// `beta`: higher = less lag on fast motion (0.007–0.05 for normalised units).
    pub fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        OneEuroFilter {
            min_cutoff,
            beta,
            d_cutoff,
            x: LowPass::new(),
            dx: LowPass::new(),
            last: None,
            last_t: 0.0,
            primed_t: false,
        }
    }

    /// Sensible defaults for normalised-frame coordinates (units per second are
    /// large because the frame is 1.0 wide).
    pub fn for_hands() -> Self {
        Self::new(1.2, 6.0, 1.0)
    }

    /// Sensible defaults for depth in metres.
    pub fn for_depth() -> Self {
        Self::new(0.8, 0.6, 1.0)
    }

    pub fn reset(&mut self) {
        self.x.reset();
        self.dx.reset();
        self.last = None;
        self.primed_t = false;
    }

    pub fn min_cutoff(&self) -> f32 {
        self.min_cutoff
    }

    /// Filter one sample. `t_sec` is a monotonic timestamp in seconds.
    pub fn filter(&mut self, value: f32, t_sec: f32) -> f32 {
        if !value.is_finite() {
            return self.last.unwrap_or(0.0);
        }
        let dt = if self.primed_t {
            (t_sec - self.last_t).clamp(1e-4, 0.5)
        } else {
            self.primed_t = true;
            1.0 / 90.0
        };
        self.last_t = t_sec;

        // Derivative (filtered with a fixed cutoff).
        let d = match self.last {
            Some(prev) => (value - prev) / dt,
            None => 0.0,
        };
        let d_hat = self.dx.filter(d, LowPass::alpha(self.d_cutoff, dt));

        // Adaptive cutoff.
        let cutoff = self.min_cutoff + self.beta * d_hat.abs();
        let y = self.x.filter(value, LowPass::alpha(cutoff, dt));
        self.last = Some(value);
        y
    }

    /// Last *input* sample (unfiltered).
    pub fn raw(&self) -> Option<f32> {
        self.last
    }
}

/// Limits how fast a value may change (units per second). Used to clamp depth
/// velocity so a mis-estimated scale jump can never teleport the UI.
#[derive(Clone, Copy, Debug)]
pub struct SlewLimiter {
    max_rate: f32,
    value: Option<f32>,
}

impl SlewLimiter {
    pub fn new(max_rate: f32) -> Self {
        SlewLimiter { max_rate: max_rate.max(1e-6), value: None }
    }

    pub fn reset(&mut self) {
        self.value = None;
    }

    pub fn value(&self) -> Option<f32> {
        self.value
    }

    pub fn update(&mut self, target: f32, dt: f32) -> f32 {
        let target = if target.is_finite() { target } else { 0.0 };
        let dt = dt.clamp(0.0, 0.25);
        let next = match self.value {
            None => target,
            Some(v) => {
                let max_delta = self.max_rate * dt;
                let delta = (target - v).clamp(-max_delta, max_delta);
                v + delta
            }
        };
        self.value = Some(next);
        next
    }
}

/// Rate limiter that only lets a value through when it has stayed put for a
/// while — used for palette seed changes (prevents tonal flicker).
#[derive(Clone, Copy, Debug)]
pub struct HysteresisLatch<T: Copy + PartialEq> {
    current: T,
    candidate: T,
    held_ms: f64,
    hold_ms: f64,
    epsilon: f32,
    /// Value that has to be exceeded before the latch re-arms.
    rearm_eps: f32,
}

impl<T: Copy + PartialEq> HysteresisLatch<T> {
    pub fn new(initial: T, hold_ms: f64, epsilon: f32, rearm_eps: f32) -> Self {
        HysteresisLatch {
            current: initial,
            candidate: initial,
            held_ms: 0.0,
            hold_ms,
            epsilon,
            rearm_eps,
        }
    }

    pub fn current(&self) -> T {
        self.current
    }

    /// Feed a candidate; returns the committed value.
    pub fn update<V: Fn(T, T) -> f32>(&mut self, candidate: T, dt_ms: f64, distance: V) -> T {
        let d = distance(candidate, self.candidate);
        if d > self.epsilon {
            self.candidate = candidate;
            self.held_ms = 0.0;
        } else {
            self.held_ms += dt_ms;
        }
        let moved = distance(candidate, self.current);
        if self.held_ms >= self.hold_ms && moved > self.rearm_eps {
            self.current = candidate;
            self.held_ms = 0.0;
        }
        self.current
    }
}

/// xorshift64* — deterministic, tiny, good enough for procedural assets,
/// dithering and test fixtures. No external crates, no OS entropy.
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[0,1)`.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32
    }

    /// Uniform in `[-1,1)`.
    pub fn signed(&mut self) -> f32 {
        self.next_f32() * 2.0 - 1.0
    }

    pub fn range_f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.next_f32()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn variance(samples: &[f32]) -> f32 {
        let n = samples.len() as f32;
        let mean = samples.iter().sum::<f32>() / n;
        samples.iter().map(|s| (s - mean) * (s - mean)).sum::<f32>() / n
    }

    #[test]
    fn one_euro_reduces_jitter() {
        let mut rng = Rng::new(7);
        let mut f = OneEuroFilter::for_hands();
        let truth = 0.5;
        let mut noisy = Vec::new();
        let mut filtered = Vec::new();
        for i in 0..300 {
            let n = rng.signed() * 0.02;
            let t = i as f32 / 90.0;
            noisy.push(truth + n);
            filtered.push(f.filter(truth + n, t));
        }
        // Ignore the priming samples.
        let nv = variance(&noisy[40..]);
        let fv = variance(&filtered[40..]);
        assert!(fv < nv * 0.5, "filtered variance {fv} should be well below {nv}");
        // ...and stay near the truth.
        let last = *filtered.last().unwrap();
        assert!((last - truth).abs() < 0.01, "last {last}");
    }

    #[test]
    fn one_euro_tracks_a_step_without_lagging_forever() {
        let mut f = OneEuroFilter::new(1.0, 12.0, 1.0);
        for i in 0..60 {
            f.filter(0.0, i as f32 / 90.0);
        }
        let mut v = 0.0;
        for i in 60..120 {
            v = f.filter(0.8, i as f32 / 90.0);
        }
        assert!(v > 0.79, "should converge to the new value, got {v}");
    }

    #[test]
    fn one_euro_ignores_nan_and_infinity() {
        let mut f = OneEuroFilter::for_hands();
        assert_eq!(f.filter(f32::NAN, 0.0), 0.0);
        let a = f.filter(0.4, 0.1);
        let b = f.filter(f32::INFINITY, 0.2);
        assert!(b.is_finite());
        assert!((a - b).abs() < 0.2);
    }

    #[test]
    fn slew_limiter_clamps_velocity() {
        let mut s = SlewLimiter::new(1.0); // 1 unit / second
        assert_eq!(s.update(1.0, 0.1), 1.0); // first sample passes through
        let v = s.update(5.0, 0.1); // can only move 0.1
        assert!((v - 1.1).abs() < 1e-5, "got {v}");
        let v2 = s.update(0.0, 0.1);
        assert!((v2 - 1.0).abs() < 1e-5, "got {v2}");
        // A huge dt cannot teleport either.
        let v3 = s.update(100.0, 10.0);
        assert!(v3 <= 1.25 + 1e-4, "got {v3}");
    }

    #[test]
    fn hysteresis_latch_needs_stability() {
        let mut latch = HysteresisLatch::new(0u32, 400.0, 0.02, 0.05);
        let dist = |a: u32, b: u32| (a as f32 - b as f32).abs();
        // Jittering candidates never commit.
        for i in 0..50 {
            let cand = if i % 2 == 0 { 10 } else { 40 };
            assert_eq!(latch.update(cand, 16.0, dist), 0);
        }
        // A stable candidate commits after the hold time.
        let mut committed = 0;
        for _ in 0..30 {
            committed = latch.update(60, 16.0, dist);
        }
        assert_eq!(committed, 60);
    }

    #[test]
    fn rng_is_deterministic_and_in_range() {
        let mut a = Rng::new(42);
        let mut b = Rng::new(42);
        for _ in 0..100 {
            let x = a.next_f32();
            assert_eq!(x, b.next_f32());
            assert!((0.0..1.0).contains(&x));
        }
        let mut r = Rng::new(9);
        for _ in 0..1000 {
            let s = r.signed();
            assert!((-1.0..1.0).contains(&s));
        }
        assert_ne!(Rng::new(1).next_u64(), Rng::new(2).next_u64());
    }
}
