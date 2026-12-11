//! Hand-tracking + gesture worker.
//!
//! Camera frames arrive from the capture thread through a **bounded ring of
//! depth 2 that drops the oldest** entry: if tracking ever falls behind, the
//! shell works on fresh hands instead of a backlog of stale ones.
//!
//! The worker owns the [`HandTracker`] and the [`GestureEngine`]. It publishes
//! one packet of results at a time; the render thread takes it exactly once.
//! Gesture *recognition* therefore never runs on the render thread, and the
//! shell's `on_gesture` is still the only mutator of shell state.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use eon_core::gesture::{GestureConfig, GestureEngine, GestureFrame};
use eon_core::tracking::{Hand, HandTracker, TrackerConfig};

use crate::capture::Frame;
use crate::logln;

/// How many frames may wait for the tracker before the oldest is dropped.
const RING: usize = 2;

/// Results of processing one camera frame.
pub struct Packet {
    /// Gesture events + pre-commit feedback for exactly this frame.
    pub frame: GestureFrame,
    pub hands: [Option<Hand>; 2],
    pub confidence: f32,
    pub produced_ms: f64,
    pub tracker_fps: f32,
    pub mirror: bool,
    pub depth_m: f32,
    pub hands_present: u8,
    pub tracker_ms: f32,
    pub rejected: bool,
}

/// Cheap counters the HUD can read without locking the packet.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub frames_in: u64,
    pub frames_processed: u64,
    pub frames_dropped: u64,
    pub events: u64,
    pub feedback_overflow: u32,
}

struct Inbox {
    queue: VecDeque<Arc<Frame>>,
    shutdown: bool,
}

struct Shared {
    inbox: Mutex<Inbox>,
    wake: Condvar,
    latest: Mutex<Option<Packet>>,
    stats: Mutex<Stats>,
}

/// Handle held by the app.
pub struct Tracker {
    shared: Arc<Shared>,
    dropped: Arc<AtomicU64>,
    join: Option<JoinHandle<()>>,
}

impl Tracker {
    pub fn start(tracker_cfg: TrackerConfig, gesture_cfg: GestureConfig) -> Tracker {
        assert!(
            gesture_cfg.validate(),
            "GestureConfig invariants violated — refusing to start with hysteresis that cannot work"
        );
        let shared = Arc::new(Shared {
            inbox: Mutex::new(Inbox { queue: VecDeque::with_capacity(RING), shutdown: false }),
            wake: Condvar::new(),
            latest: Mutex::new(None),
            stats: Mutex::new(Stats::default()),
        });
        let dropped = Arc::new(AtomicU64::new(0));
        let worker = Arc::clone(&shared);
        let dropped_worker = Arc::clone(&dropped);
        let join = thread::Builder::new()
            .name("eon-tracker".into())
            .spawn(move || run(worker, dropped_worker, tracker_cfg, gesture_cfg))
            .ok();
        Tracker { shared, dropped, join }
    }

    /// Hand a freshly captured frame to the worker (never blocks).
    pub fn submit(&self, frame: Arc<Frame>) {
        if let Ok(mut inbox) = self.shared.inbox.lock() {
            while inbox.queue.len() >= RING {
                inbox.queue.pop_front();
                self.dropped.fetch_add(1, Ordering::Relaxed);
            }
            inbox.queue.push_back(frame);
        }
        self.shared.wake.notify_one();
    }

    /// Take the newest result packet, if the worker produced a new one.
    pub fn take_packet(&self) -> Option<Packet> {
        match self.shared.latest.lock() {
            Ok(mut g) => g.take(),
            Err(p) => p.into_inner().take(),
        }
    }

    pub fn stats(&self) -> Stats {
        let mut s = match self.shared.stats.lock() {
            Ok(g) => *g,
            Err(p) => *p.into_inner(),
        };
        s.frames_dropped = s.frames_dropped.saturating_add(self.dropped.load(Ordering::Relaxed));
        s
    }

}

impl Drop for Tracker {
    fn drop(&mut self) {
        if let Ok(mut inbox) = self.shared.inbox.lock() {
            inbox.shutdown = true;
        }
        self.shared.wake.notify_all();
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

fn run(
    shared: Arc<Shared>,
    dropped: Arc<AtomicU64>,
    tracker_cfg: TrackerConfig,
    gesture_cfg: GestureConfig,
) {
    let mut tracker = HandTracker::new(tracker_cfg);
    let mut engine = GestureEngine::new(gesture_cfg);
    let start = Instant::now();
    let mut last_ms = 0.0f64;
    let mut ema_ms = 0.0f32;
    let mut mirror = tracker_cfg.mirror_x;
    let mut stats = Stats::default();

    loop {
        // ---- wait for work ------------------------------------------------
        let frame = {
            let mut inbox = match shared.inbox.lock() {
                Ok(g) => g,
                Err(p) => p.into_inner(),
            };
            loop {
                if inbox.shutdown {
                    return;
                }
                if let Some(f) = inbox.queue.pop_back() {
                    // Everything older than this frame is stale by definition.
                    while inbox.queue.pop_front().is_some() {
                        dropped.fetch_add(1, Ordering::Relaxed);
                    }
                    break f;
                }
                inbox = match shared.wake.wait_timeout(inbox, std::time::Duration::from_millis(250)) {
                    Ok((g, _)) => g,
                    Err(p) => p.into_inner().0,
                };
            }
        };

        // ---- process ------------------------------------------------------
        let now_ms = start.elapsed().as_secs_f64() * 1000.0;
        let dt_s = if last_ms > 0.0 {
            ((now_ms - last_ms) / 1000.0).clamp(0.001, 0.25) as f32
        } else {
            1.0 / 30.0
        };
        last_ms = now_ms;
        stats.frames_in += 1;

        if frame.mirror_x != mirror {
            tracker.set_mirror(frame.mirror_x);
            mirror = frame.mirror_x;
            // A mirror flip changes handedness; do not carry gestures across it.
            engine.reset();
        }

        let t0 = Instant::now();
        let out = tracker.process(
            &frame.data,
            frame.width,
            frame.height,
            (now_ms / 1000.0) as f32,
            dt_s,
        );
        let gframe = engine.update(&out.hands, now_ms as f32, GestureFrame::new());
        let tracker_ms = t0.elapsed().as_secs_f32() * 1000.0;
        ema_ms = if ema_ms == 0.0 { tracker_ms } else { ema_ms * 0.9 + tracker_ms * 0.1 };

        stats.frames_processed += 1;
        stats.events = stats.events.saturating_add(gframe.iter().count() as u64);
        stats.feedback_overflow = stats.feedback_overflow.saturating_add(gframe.overflow);

        let (depth_m, conf) = {
            let mut d = 0.0f32;
            let mut c = 0.0f32;
            for h in out.hands.iter().flatten() {
                d = d.max(h.depth_m);
                c = c.max(h.confidence);
            }
            (d, c)
        };

        if out.rejected {
            logln!("tracker: rejected a malformed frame ({}x{})", frame.width, frame.height);
        }

        let packet = Packet {
            frame: gframe,
            hands: out.hands,
            confidence: conf,
            produced_ms: now_ms,
            tracker_fps: if ema_ms > 0.01 { 1000.0 / ema_ms } else { 0.0 },
            mirror,
            depth_m,
            hands_present: out.hand_count as u8,
            tracker_ms,
            rejected: out.rejected,
        };

        if let Ok(mut slot) = shared.latest.lock() {
            // Drop-oldest: if the renderer never consumed the previous packet,
            // its events are superseded (they would be double-fired otherwise).
            *slot = Some(packet);
        }
        if let Ok(mut s) = shared.stats.lock() {
            *s = stats;
        }
    }
}
