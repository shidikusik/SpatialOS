//! Lock-free audio output.
//!
//! The UI thread only ever *pushes* [`SoundEvent`]s into a bounded SPSC ring
//! (never blocks, never allocates). The cpal callback drains that ring into a
//! 16-voice engine and renders straight into the device buffer, so a dropped
//! frame in the renderer can never cause an audio glitch, and a slow audio
//! device can never stall the UI thread.

use cpal::traits::StreamTrait;
use eon_core::audio::{spsc, AudioEngine, SoundEvent, SpscConsumer, SpscProducer};


/// Ring capacity: ~0.3 s of UI sounds at 120 Hz — far more than needed.
pub const QUEUE: usize = 512;
/// Largest chunk rendered per inner loop (keeps the callback allocation-free).
const CHUNK: usize = 2048;

/// Handle used by the render loop.
pub struct Audio {
    producer: SpscProducer<SoundEvent, QUEUE>,
    stream: Option<cpal::Stream>,
    device_name: String,
    sample_rate: u32,
    channels: u16,
    master_gain: f32,
    enabled: bool,
}

impl Audio {
    /// Open the default output device. Failure is *not* fatal: the shell runs
    /// silently and reports it on the diagnostics badge.
    pub fn new(enabled: bool, master_gain: f32) -> Audio {
        let (producer, consumer) = spsc::<SoundEvent, QUEUE>();
        let mut out = Audio {
            producer,
            stream: None,
            device_name: "<none>".to_string(),
            sample_rate: 48_000,
            channels: 2,
            master_gain: master_gain.clamp(0.0, 1.5),
            enabled,
        };
        if !enabled {
            logln!("audio: disabled by configuration");
            return out;
        }
        match open_stream(consumer) {
            Ok(stream) => {
                let name = stream.0.clone();
                let sr = stream.1;
                let ch = stream.2;
                out.device_name = name;
                out.sample_rate = sr;
                out.channels = ch;
                out.stream = Some(stream.3);
                logln!("audio: {} @ {} Hz, {} ch", out.device_name, sr, ch);
                if let Err(e) = out.play() {
                    logln!("audio: could not start stream: {e}");
                }
            }
            Err(e) => {
                logln!("audio: no output device ({e}); running silent");
            }
        }
        out
    }

    fn play(&self) -> Result<(), String> {
        match self.stream.as_ref() {
            Some(s) => s.play().map_err(|e| e.to_string()),
            None => Err("no stream".into()),
        }
    }

    /// Queue a sound. Returns `false` when the ring is full (the event is
    /// dropped and counted — audio never back-pressures the renderer).
    pub fn push(&self, ev: SoundEvent) -> bool {
        if !self.available() {
            return false;
        }
        self.producer.push(ev)
    }

    pub fn available(&self) -> bool {
        self.enabled && self.stream.is_some()
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn channels(&self) -> u16 {
        self.channels
    }

    pub fn master_gain(&self) -> f32 {
        self.master_gain
    }

    pub fn queue_len(&self) -> usize {
        self.producer.len()
    }

    pub fn dropped(&self) -> usize {
        self.producer.dropped()
    }
}

type StreamBundle = (String, u32, u16, cpal::Stream);

fn open_stream(consumer: SpscConsumer<SoundEvent, QUEUE>) -> Result<StreamBundle, String> {
    use cpal::traits::{DeviceTrait, HostTrait};

    let host = cpal::default_host();
    let device = host
        .default_output_device()
        .ok_or_else(|| "no default output device".to_string())?;
    let name = device.name().unwrap_or_else(|_| "<unknown>".to_string());
    let supported = device
        .default_output_config()
        .map_err(|e| format!("default_output_config: {e}"))?;
    let sample_format = supported.sample_format();
    let config: cpal::StreamConfig = supported.into();
    let channels = config.channels;
    let sample_rate = config.sample_rate.0;

    let stream = match sample_format {
        cpal::SampleFormat::F32 => build::<f32>(&device, &config, consumer),
        cpal::SampleFormat::I16 => build::<i16>(&device, &config, consumer),
        cpal::SampleFormat::U16 => build::<u16>(&device, &config, consumer),
        other => return Err(format!("unsupported sample format {other:?}")),
    }
    .map_err(|e| format!("build_output_stream: {e}"))?;

    Ok((name, sample_rate, channels, stream))
}

fn build<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    consumer: SpscConsumer<SoundEvent, QUEUE>,
) -> Result<cpal::Stream, cpal::BuildStreamError>
where
    T: cpal::SizedSample + cpal::FromSample<f32>,
{
    use cpal::traits::DeviceTrait;

    let channels = config.channels.max(1) as usize;
    let sample_rate = config.sample_rate.0 as f32;
    let mut engine = AudioEngine::new(sample_rate);
    let mut left = vec![0.0f32; CHUNK];
    let mut right = vec![0.0f32; CHUNK];

    device.build_output_stream(
        config,
        move |data: &mut [T], _info: &cpal::OutputCallbackInfo| {
            let frames = data.len() / channels;
            let mut done = 0usize;
            while done < frames {
                let n = (frames - done).min(CHUNK);
                engine.render(&consumer, &mut left[..n], &mut right[..n]);
                for i in 0..n {
                    let base = (done + i) * channels;
                    // Mono devices get the equal-power sum, not just the left
                    // channel, so nothing disappears on a laptop speaker.
                    let mut v = if channels == 1 { (left[i] + right[i]) * 0.7071 } else { left[i] };
                    data[base] = T::from_sample(v);
                    if channels >= 2 {
                        v = right[i];
                        data[base + 1] = T::from_sample(v);
                        for c in 2..channels {
                            data[base + c] = T::from_sample(0.0f32);
                        }
                    }
                }
                done += n;
            }
        },
        move |err| {
            logln!("audio: stream error: {err}");
        },
        None,
    )
}
