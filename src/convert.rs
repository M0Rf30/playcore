// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sample format conversion utilities, the real-time sample queue and the click-free gain ramp
//! shared by audio output backends.

use crate::control::{MAX_GAIN, OutputControl};
use crate::dsd::{DOP_IDLE_BYTE, DOP_MARKER_1, dop_word, next_dop_marker};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, SyncSender};

/// Convert f32 samples to s16le bytes, writing into the provided buffer.
/// The buffer is cleared and filled with the converted bytes.
pub fn samples_to_s16le_into(samples: &[f32], buf: &mut Vec<u8>) {
    buf.clear();
    buf.reserve(samples.len() * 2);
    for &s in samples {
        let v = f32_to_i16(s);
        buf.extend_from_slice(&v.to_le_bytes());
    }
}

/// Convert interleaved f32 PCM samples (range −1.0…+1.0) to little-endian
/// signed 16-bit bytes.
pub fn samples_to_s16le(samples: &[f32]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(samples.len() * 2);
    samples_to_s16le_into(samples, &mut buf);
    buf
}

/// Clamp, scale and round a single f32 sample to `i16` range (`±i16::MAX`).
///
/// Rounds to nearest rather than truncating toward zero, so quiet material has no
/// ±1 LSB dead zone. No dither is applied. `NaN` maps to 0.
#[inline]
pub fn f32_to_i16(val: f32) -> i16 {
    (val.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round() as i16
}

/// Clamp, scale and round a single f32 sample to `i32` range (`±i32::MAX`).
///
/// Scaled in `f64`: `i32::MAX` is not representable in `f32`, so an `f32` multiply would round
/// full scale up to 2^31 and rely on the saturating cast. `NaN` maps to 0.
#[inline]
pub fn f32_to_i32(val: f32) -> i32 {
    (f64::from(val.clamp(-1.0, 1.0)) * f64::from(i32::MAX)).round() as i32
}

/// Largest positive 24-bit signed sample value.
pub const I24_MAX: i32 = 0x007F_FFFF;

/// Clamp, scale and round a single f32 sample to the signed 24-bit range
/// (`±`[`I24_MAX`]), returned sign-extended in an `i32`. `NaN` maps to 0.
///
/// Use [`i24_to_le_bytes`] to pack the result for a packed 24-bit (`S24_3LE`) device.
#[inline]
pub fn f32_to_i24(val: f32) -> i32 {
    (f64::from(val.clamp(-1.0, 1.0)) * f64::from(I24_MAX)).round() as i32
}

/// The three little-endian bytes of the low 24 bits of `val` (packed `S24_3LE`).
#[inline]
pub fn i24_to_le_bytes(val: i32) -> [u8; 3] {
    let b = val.to_le_bytes();
    [b[0], b[1], b[2]]
}

/// Linear amplitude factor of a gain in decibels (replay gain).
#[inline]
pub fn db_to_linear(db: f32) -> f32 {
    10.0_f32.powf(db / 20.0)
}

/// A chunk of interleaved samples tagged with the [`OutputControl`] flush
/// generation it was produced under.
///
/// Every backend's real-time callback compares this against the live
/// generation and drops the chunk (or the still-unconsumed tail of it) the
/// instant it is OLDER than the live generation, rather than playing out
/// stale audio. A chunk tagged with a generation newer than the one the
/// callback last observed (a flush racing the callback) is kept.
pub struct Chunk<T> {
    pub generation: u64,
    pub samples: Vec<T>,
}

impl<T> Chunk<T> {
    pub fn new(generation: u64, samples: Vec<T>) -> Self {
        Self {
            generation,
            samples,
        }
    }
}

/// DoP idle state of a [`SampleBuffer`]: marker-alternating `0x69` payload.
struct DopSilence<T> {
    /// Marker byte of the next silent frame.
    next_marker: u8,
    /// Channels already emitted of the current silent frame.
    phase: usize,
    to_word: fn(T) -> i32,
    from_word: fn(i32) -> T,
}

/// Click-free pause state of a [`SampleBuffer`]: a gain that ramps to 0 on
/// pause and back to 1 on resume, one step per FRAME so all channels share it.
struct PauseFade<T> {
    /// Ramp position in frames, `0..=frames`; the gain is `pos / frames`, so
    /// both ends are exactly silent / unity with no float drift.
    pos: u32,
    /// Frames in a full 0..1 swing (5 ms (`RAMP_MS`)).
    frames: u32,
    scale: fn(T, f32) -> T,
}

impl<T> PauseFade<T> {
    #[inline]
    fn gain(&self) -> f32 {
        self.pos as f32 / self.frames as f32
    }

    /// Advance one frame toward silence (`down`) or unity.
    #[inline]
    fn step(&mut self, down: bool) {
        self.pos = if down {
            self.pos.saturating_sub(1)
        } else {
            (self.pos + 1).min(self.frames)
        };
    }
}

/// A bounded sample buffer fed from a `SyncSender`/`Receiver` channel,
/// pause- and flush-generation-aware via a shared [`OutputControl`].
///
/// Used inside output real-time callbacks (cpal, PipeWire) and the DoP
/// callback to decouple the decoder thread from the real-time audio thread.
///
/// * **Pause**: while `control.is_paused()`, [`Self::next_sample`] returns
///   silence WITHOUT touching the current buffer position or draining the
///   channel — so resume continues exactly where audio stopped, matching MPD.
///   By default the cut to silence (and back) is immediate, so a pause or
///   resume mid-waveform can click. An `f32` buffer built with
///   [`SampleBuffer::with_pause_fade`] instead ramps linearly to zero over
///   5 ms (`RAMP_MS`) on pause and back up on resume. The fade-out keeps CONSUMING
///   real samples (they are audible, so they advance the position and count in
///   `played_frames`); the hold-position guarantee applies from the moment the
///   ramp reaches zero, and resume continues from there. Integer and DoP
///   streams are never faded (quantised / DSD bits must stay exact): they keep
///   the immediate cut, see [`SampleBuffer::with_dop_silence`].
/// * **Flush**: every sample compares the in-hand buffer's generation (and
///   any freshly-received chunk's generation) against `control.generation()`;
///   a buffer older than the live generation is dropped instantly (not played
///   to its end) and stale queued chunks are skipped without stalling.
/// * **Accounting**: every real (non-silence, non-paused) sample advances a
///   frame counter; once a full frame (all channels) has been emitted,
///   `control.played_frames()` is incremented under the generation of the chunk
///   the frame came from — so a frame of audio flushed away concurrently can
///   never count towards the new generation. This is the basis for
///   audible-elapsed reporting.
/// * **Real-time safety**: spent chunk `Vec`s are never freed on the audio
///   thread when a recycler is attached ([`Self::with_recycler`]); without
///   one they are dropped (freed) in [`Self::next_sample`].
pub struct SampleBuffer<T> {
    rx: Receiver<Chunk<T>>,
    control: Arc<OutputControl>,
    buffer: Vec<T>,
    buffer_generation: u64,
    pos: usize,
    channels: usize,
    frame_phase: usize,
    recycle: Option<SyncSender<Vec<T>>>,
    dop: Option<DopSilence<T>>,
    fade: Option<PauseFade<T>>,
}

impl<T: Default + Copy> SampleBuffer<T> {
    /// Create a new buffer backed by the receiving end of a `sync_channel`.
    /// `channels` is used only to turn consumed samples into played FRAMES
    /// for `control.played_frames()` accounting (and DoP silence framing).
    pub fn new(rx: Receiver<Chunk<T>>, control: Arc<OutputControl>, channels: usize) -> Self {
        Self {
            rx,
            control,
            buffer: Vec::new(),
            buffer_generation: 0,
            pos: 0,
            channels: channels.max(1),
            frame_phase: 0,
            recycle: None,
            dop: None,
            fade: None,
        }
    }

    /// Hand every spent chunk `Vec` (cleared, capacity retained) back to the
    /// producer through `recycle` instead of freeing it on the real-time
    /// thread. The hand-back uses `try_send`: if the recycle channel is full
    /// or closed the `Vec` is dropped, so size the channel to the number of
    /// chunks in flight (queue depth plus a couple).
    #[must_use]
    pub fn with_recycler(mut self, recycle: SyncSender<Vec<T>>) -> Self {
        self.recycle = Some(recycle);
        self
    }

    #[inline]
    fn recycle(&self, mut spent: Vec<T>) {
        if spent.capacity() == 0 {
            return;
        }
        if let Some(tx) = &self.recycle {
            spent.clear();
            // Full / disconnected: the Vec comes back in the error and is dropped.
            let _ = tx.try_send(spent);
        }
    }

    #[inline]
    fn install(&mut self, chunk: Chunk<T>) {
        let old = std::mem::replace(&mut self.buffer, chunk.samples);
        self.recycle(old);
        self.buffer_generation = chunk.generation;
        self.pos = 0;
    }

    /// The value returned while paused or on underrun: `T::default()`, or an
    /// idle DoP word when [`Self::with_dop_silence`] was applied.
    #[inline]
    fn silence(&mut self) -> T {
        match &mut self.dop {
            None => T::default(),
            Some(d) => {
                let word = dop_word(d.next_marker, DOP_IDLE_BYTE, DOP_IDLE_BYTE);
                d.phase += 1;
                if d.phase >= self.channels {
                    d.phase = 0;
                    d.next_marker = next_dop_marker(d.next_marker);
                }
                (d.from_word)(word)
            }
        }
    }

    /// Return the next sample, refilling from the channel when the current
    /// chunk is exhausted. Returns silence (`T::default()`, or idle DoP words
    /// with [`Self::with_dop_silence`]) while paused, on underrun, or
    /// immediately after dropping a stale-generation chunk with nothing fresh
    /// yet queued.
    #[inline]
    pub fn next_sample(&mut self) -> T {
        let generation = self.control.generation();

        // The in-hand buffer was produced under an older generation (a
        // flush happened) — drop the unconsumed tail instantly instead of
        // playing it out. Checked UNCONDITIONALLY (even while paused): a
        // flush means "this queued audio is garbage" and must drain a
        // paused pipeline too, otherwise a stop issued while paused (which
        // never resumes to let the normal drain-at-playback-rate run) would
        // leave upstream `SyncSender::send` calls blocked forever waiting
        // for room that a permanently-silent, non-draining pause would
        // never free. The dropped tail may end mid-frame; restart frame
        // accounting so later frame boundaries stay aligned.
        if self.pos < self.buffer.len() && self.buffer_generation < generation {
            self.pos = self.buffer.len();
            self.frame_phase = 0;
        }

        let paused = self.control.is_paused();
        // Paused with the fade-out still audible: keep playing (ramping down)
        // instead of holding. Everything else paused holds position.
        if paused && self.fade.as_ref().is_none_or(|f| f.pos == 0) {
            return self.hold_paused(generation);
        }

        while self.pos >= self.buffer.len() {
            match self.rx.try_recv() {
                // Stale chunk queued before the flush: drop and keep
                // looking without stalling the callback.
                Ok(chunk) if chunk.generation < generation => self.recycle(chunk.samples),
                Ok(chunk) => self.install(chunk),
                Err(_) => {
                    // Underrun: nothing left to fade, go straight to hold.
                    if paused && let Some(f) = &mut self.fade {
                        f.pos = 0;
                    }
                    return self.silence();
                }
            }
        }

        let raw = self.buffer[self.pos];
        self.pos += 1;

        if let Some(d) = &mut self.dop {
            // Keep the idle marker alternating seamlessly after real audio.
            d.next_marker = next_dop_marker(((d.to_word)(raw) >> 24) as u8);
            d.phase = 0;
        }

        let val = match &self.fade {
            Some(f) => (f.scale)(raw, f.gain()),
            None => raw,
        };

        self.frame_phase += 1;
        if self.frame_phase >= self.channels {
            self.frame_phase = 0;
            self.control.add_played_frames(self.buffer_generation, 1);
            if let Some(f) = &mut self.fade {
                f.step(paused);
            }
        }

        val
    }

    /// Paused and silent: hold position. A CURRENT-generation buffer is left
    /// exactly where it is (not advanced, not re-queued) so resume continues
    /// from this same sample. Stale-generation chunks still sitting in the
    /// channel are actively drained and discarded (bounded by the channel's
    /// capacity, non-blocking) so a flush frees the pipeline even without a
    /// resume in between — see [`Self::next_sample`].
    #[inline]
    fn hold_paused(&mut self, generation: u64) -> T {
        while self.pos >= self.buffer.len() {
            match self.rx.try_recv() {
                Ok(chunk) if chunk.generation < generation => self.recycle(chunk.samples),
                Ok(chunk) => {
                    // A current-generation chunk arrived while paused: take
                    // it out of the channel (freeing a slot) but do NOT
                    // consume any of it — held at position 0 until resume.
                    self.install(chunk);
                    break;
                }
                Err(_) => break, // nothing queued right now
            }
        }
        self.silence()
    }
}

impl SampleBuffer<i32> {
    /// Carry a DoP stream: pause and underrun emit DoP idle frames (the
    /// `0x69` DSD idle pattern under an alternating `0x05`/`0xFA` marker, one
    /// marker per frame of all channels) instead of all-zero words, so the DAC
    /// stays locked to DSD. The marker phase continues from the last real
    /// frame played. After silence the real stream resumes with the
    /// producer's own marker phase, which can break alternation for a frame.
    #[must_use]
    pub fn with_dop_silence(mut self) -> Self {
        self.dop = Some(DopSilence {
            next_marker: DOP_MARKER_1,
            phase: 0,
            to_word: |s| s,
            from_word: |w| w,
        });
        self
    }
}

impl SampleBuffer<f32> {
    /// Fade out over 5 ms (`RAMP_MS`) on pause and in over 5 ms (`RAMP_MS`) on resume
    /// instead of cutting to silence, so pausing mid-waveform does not click.
    /// `sample_rate` is the output device rate. The fade is linear and applied
    /// per frame (every channel of a frame shares one gain). A buffer created
    /// while the control is already paused starts silent and fades in on
    /// resume.
    #[must_use]
    pub fn with_pause_fade(mut self, sample_rate: u32) -> Self {
        let frames = ((sample_rate.max(1) as f32) * (RAMP_MS / 1000.0))
            .round()
            .max(1.0) as u32;
        self.fade = Some(PauseFade {
            pos: if self.control.is_paused() { 0 } else { frames },
            frames,
            scale: |s, g| s * g,
        });
        self
    }
}

/// Ramps a live gain target smoothly over a few milliseconds so a volume
/// change never clicks. Operates purely in the f32 domain; callers quantize
/// afterwards for integer output formats.
pub struct GainRamp {
    current: f32,
    /// Maximum change in gain per output (interleaved) sample.
    step: f32,
}

/// Ramp duration: long enough to silence a click, short enough that a
/// volume command is inaudibly close to instant.
const RAMP_MS: f32 = 5.0;

impl GainRamp {
    /// `sample_rate` is the output device rate; `channels` the interleaved
    /// channel count (the ramp step is expressed per interleaved sample);
    /// `initial_gain` the gain to start at — pass the live
    /// [`OutputControl::gain`] so a stream opened at a low volume does not
    /// start at full scale and ramp down.
    pub fn new(sample_rate: u32, channels: usize, initial_gain: f32) -> Self {
        let frames = (sample_rate.max(1) as f32) * (RAMP_MS / 1000.0);
        let interleaved = (frames * channels.max(1) as f32).max(1.0);
        let current = if initial_gain.is_finite() {
            initial_gain.clamp(0.0, MAX_GAIN)
        } else {
            1.0
        };
        Self {
            current,
            step: 1.0 / interleaved,
        }
    }

    /// Advance the ramp one (interleaved) sample toward `target` and return
    /// `raw * ramped_gain`.
    #[inline]
    pub fn apply(&mut self, raw: f32, target: f32) -> f32 {
        if self.current < target {
            self.current = (self.current + self.step).min(target);
        } else if self.current > target {
            self.current = (self.current - self.step).max(target);
        }
        raw * self.current
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc::sync_channel;

    fn control() -> Arc<OutputControl> {
        Arc::new(OutputControl::new())
    }

    #[test]
    fn samples_to_s16le_clamps() {
        let samples = [0.0_f32, 1.0, -1.0, 1.5, -1.5];
        let bytes = samples_to_s16le(&samples);
        assert_eq!(bytes.len(), 10);
        assert_eq!(i16::from_le_bytes([bytes[0], bytes[1]]), 0);
        assert_eq!(i16::from_le_bytes([bytes[2], bytes[3]]), i16::MAX);
        assert_eq!(i16::from_le_bytes([bytes[4], bytes[5]]), -i16::MAX);
        assert_eq!(i16::from_le_bytes([bytes[6], bytes[7]]), i16::MAX);
        assert_eq!(i16::from_le_bytes([bytes[8], bytes[9]]), -i16::MAX);
    }

    #[test]
    fn samples_to_s16le_into_reusable() {
        let samples = [0.0_f32, 1.0, -1.0, 1.5, -1.5];
        let mut buf = Vec::new();

        samples_to_s16le_into(&samples, &mut buf);
        assert_eq!(buf.len(), 10);
        assert_eq!(i16::from_le_bytes([buf[0], buf[1]]), 0);
        assert_eq!(i16::from_le_bytes([buf[2], buf[3]]), i16::MAX);

        let samples2 = [0.5_f32, -0.5];
        samples_to_s16le_into(&samples2, &mut buf);
        assert_eq!(buf.len(), 4);
        assert!(buf.capacity() >= 4);
    }

    #[test]
    fn f32_to_i16_basic() {
        assert_eq!(f32_to_i16(0.0), 0);
        assert_eq!(f32_to_i16(1.0), i16::MAX);
        assert_eq!(f32_to_i16(-1.0), -i16::MAX);
    }

    #[test]
    fn f32_to_i32_basic() {
        assert_eq!(f32_to_i32(0.0), 0);
        assert_eq!(f32_to_i32(1.0), i32::MAX);
        assert_eq!(f32_to_i32(-1.0), -i32::MAX);
        assert_eq!(f32_to_i32(2.0), i32::MAX);
    }

    #[test]
    fn db_to_linear_matches_amplitude_ratio() {
        assert!((db_to_linear(0.0) - 1.0).abs() < 1e-6);
        assert!((db_to_linear(-6.0206) - 0.5).abs() < 1e-4);
        assert!((db_to_linear(20.0) - 10.0).abs() < 1e-4);
    }

    #[test]
    fn sample_buffer_refill() {
        let (tx, rx) = sync_channel::<Chunk<f32>>(2);
        let ctl = control();
        let mut buf = SampleBuffer::new(rx, ctl, 1);

        tx.send(Chunk::new(0, vec![1.0, 2.0])).unwrap();
        tx.send(Chunk::new(0, vec![3.0])).unwrap();

        assert_eq!(buf.next_sample(), 1.0);
        assert_eq!(buf.next_sample(), 2.0);
        assert_eq!(buf.next_sample(), 3.0);
    }

    #[test]
    fn sample_buffer_underrun_returns_silence() {
        let (_tx, rx) = sync_channel::<Chunk<f32>>(1);
        let ctl = control();
        let mut buf = SampleBuffer::new(rx, ctl, 1);

        assert_eq!(buf.next_sample(), 0.0);
    }

    #[test]
    fn sample_buffer_i32_silence() {
        let (_tx, rx) = sync_channel::<Chunk<i32>>(1);
        let ctl = control();
        let mut buf: SampleBuffer<i32> = SampleBuffer::new(rx, ctl, 1);

        assert_eq!(buf.next_sample(), 0);
    }

    /// Pause holds position: no samples drain from the channel and no
    /// silence "eats into" the current buffer while paused; resume
    /// continues from exactly the same index.
    #[test]
    fn pause_holds_position_and_resume_continues_exactly() {
        let (tx, rx) = sync_channel::<Chunk<f32>>(4);
        let ctl = control();
        let mut buf = SampleBuffer::new(rx, Arc::clone(&ctl), 1);

        tx.send(Chunk::new(0, vec![1.0, 2.0, 3.0])).unwrap();
        assert_eq!(buf.next_sample(), 1.0);

        ctl.set_paused(true);
        for _ in 0..5 {
            assert_eq!(buf.next_sample(), 0.0, "paused output must be silence");
        }

        ctl.set_paused(false);
        // Must resume at sample index 1 (value 2.0), not skip ahead or
        // restart, and no extra chunk needed to be sent.
        assert_eq!(buf.next_sample(), 2.0);
        assert_eq!(buf.next_sample(), 3.0);
    }

    /// A flush (generation bump) drops both a partially-consumed in-hand
    /// buffer and any older-generation chunks still queued, without
    /// stalling on underrun.
    #[test]
    fn flush_drops_stale_partial_and_queued_chunks() {
        let (tx, rx) = sync_channel::<Chunk<f32>>(4);
        let ctl = control();
        let mut buf = SampleBuffer::new(rx, Arc::clone(&ctl), 1);

        // Queue two generation-0 chunks and consume one sample of the first.
        tx.send(Chunk::new(0, vec![9.0, 9.0, 9.0])).unwrap();
        tx.send(Chunk::new(0, vec![9.0, 9.0])).unwrap();
        assert_eq!(buf.next_sample(), 9.0);

        // Flush: bump the generation and enqueue fresh gen-1 audio.
        ctl.flush();
        tx.send(Chunk::new(1, vec![5.0, 6.0])).unwrap();

        // The remaining gen-0 tail and the whole second gen-0 chunk must be
        // dropped; the very next sample is the fresh gen-1 audio.
        assert_eq!(buf.next_sample(), 5.0);
        assert_eq!(buf.next_sample(), 6.0);
    }

    /// A flush issued WHILE PAUSED must still drain (and discard) a full,
    /// stale-generation backlog — not just hold position — otherwise a stop
    /// issued right after a pause (which never resumes to let the normal
    /// at-playback-rate drain run) would leave an upstream bounded
    /// `SyncSender::send` blocked forever with nothing ever freeing a slot
    /// (PLAY-latency regression guard).
    #[test]
    fn flush_while_paused_drains_full_backlog_without_resuming() {
        let (tx, rx) = sync_channel::<Chunk<f32>>(3);
        let ctl = control();
        let mut buf = SampleBuffer::new(rx, Arc::clone(&ctl), 1);

        // Fill the bounded channel to capacity with stale (gen-0) chunks —
        // simulates a full pipeline built up before pause.
        for _ in 0..3 {
            tx.try_send(Chunk::new(0, vec![9.0]))
                .expect("channel has room");
        }
        ctl.set_paused(true);

        // Pause pulls at most ONE chunk out of the channel into its local
        // holding buffer (freeing exactly one slot) and then stops — it
        // must NOT keep draining the rest of a full backlog just because
        // it's paused.
        assert_eq!(buf.next_sample(), 0.0, "paused output is silent");
        tx.try_send(Chunk::new(0, vec![9.0]))
            .expect("pause frees exactly one slot by holding one chunk");
        assert!(
            tx.try_send(Chunk::new(0, vec![9.0])).is_err(),
            "plain pause must not drain further once holding a buffer"
        );

        // Now flush while STILL paused (mirrors stop-while-paused): the
        // backlog must drain so the channel has room again, without ever
        // resuming.
        ctl.flush();
        assert_eq!(
            buf.next_sample(),
            0.0,
            "still paused: draining a flushed backlog must not become audible"
        );
        tx.try_send(Chunk::new(ctl.generation(), vec![1.0]))
            .expect("flush-while-paused must have freed room in the channel");

        // Resume: the fresh post-flush chunk (not any stale gen-0 audio) is
        // what plays.
        ctl.set_paused(false);
        assert_eq!(buf.next_sample(), 1.0);
    }

    /// `played_frames` increments once per full frame (all channels), not
    /// per interleaved sample, and does not advance while paused or on
    /// underrun.
    #[test]
    fn played_frames_counts_frames_not_samples() {
        let (tx, rx) = sync_channel::<Chunk<f32>>(2);
        let ctl = control();
        let mut buf = SampleBuffer::new(rx, Arc::clone(&ctl), 2); // stereo

        tx.send(Chunk::new(0, vec![1.0, 2.0, 3.0, 4.0])).unwrap(); // 2 frames

        assert_eq!(buf.next_sample(), 1.0);
        assert_eq!(ctl.played_frames(), 0, "half a frame consumed so far");
        assert_eq!(buf.next_sample(), 2.0);
        assert_eq!(ctl.played_frames(), 1);
        assert_eq!(buf.next_sample(), 3.0);
        assert_eq!(buf.next_sample(), 4.0);
        assert_eq!(ctl.played_frames(), 2);

        // Underrun samples must not count as played.
        assert_eq!(buf.next_sample(), 0.0);
        assert_eq!(ctl.played_frames(), 2);

        // Nor must paused samples.
        ctl.set_paused(true);
        assert_eq!(buf.next_sample(), 0.0);
        assert_eq!(ctl.played_frames(), 2);
    }

    // ── Pause fade ───────────────────────────────────────────────────────

    /// 1000 Hz: the 5 ms ramp is 5 frames.
    fn fade_buf(
        channels: usize,
    ) -> (
        std::sync::mpsc::SyncSender<Chunk<f32>>,
        Arc<OutputControl>,
        SampleBuffer<f32>,
    ) {
        let (tx, rx) = sync_channel::<Chunk<f32>>(4);
        let ctl = control();
        let buf = SampleBuffer::new(rx, Arc::clone(&ctl), channels).with_pause_fade(1000);
        (tx, ctl, buf)
    }

    #[test]
    fn pause_fades_out_linearly_then_holds_and_resume_fades_in() {
        let (tx, ctl, mut buf) = fade_buf(1);
        tx.send(Chunk::new(0, vec![1.0; 40])).unwrap();

        assert_eq!(buf.next_sample(), 1.0);
        ctl.set_paused(true);
        let down: Vec<f32> = (0..7).map(|_| buf.next_sample()).collect();
        let expect = [1.0, 0.8, 0.6, 0.4, 0.2, 0.0, 0.0];
        for (o, e) in down.iter().zip(expect) {
            assert!((o - e).abs() < 1e-5, "fade-out {down:?}");
        }
        // 1 (before pause) + 5 audible fade-out frames consumed; the rest holds.
        assert_eq!(ctl.played_frames(), 6);
        for _ in 0..10 {
            assert_eq!(buf.next_sample(), 0.0);
        }
        assert_eq!(
            ctl.played_frames(),
            6,
            "held: nothing consumed while silent"
        );

        ctl.set_paused(false);
        let up: Vec<f32> = (0..7).map(|_| buf.next_sample()).collect();
        let expect = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.0];
        for (o, e) in up.iter().zip(expect) {
            assert!((o - e).abs() < 1e-5, "fade-in {up:?}");
        }
        // Position continued from the end of the fade-out, no sample repeated or lost.
        assert_eq!(ctl.played_frames(), 13);
    }

    #[test]
    fn pause_fade_resume_continues_after_the_consumed_fade_samples() {
        let (tx, ctl, mut buf) = fade_buf(1);
        let ramp: Vec<f32> = (0..40).map(|i| (i + 1) as f32).collect();
        tx.send(Chunk::new(0, ramp)).unwrap();
        assert_eq!(buf.next_sample(), 1.0);
        ctl.set_paused(true);
        // Fade-out reads samples 2..=6 (scaled), then silence.
        for _ in 0..5 {
            buf.next_sample();
        }
        assert_eq!(buf.next_sample(), 0.0);
        ctl.set_paused(false);
        // Resume at sample 7 (index 6) with gain 0, then 0.2*8, ...
        assert_eq!(buf.next_sample(), 0.0);
        assert!((buf.next_sample() - 0.2 * 8.0).abs() < 1e-4);
    }

    #[test]
    fn pause_fade_is_per_frame_across_channels() {
        let (tx, ctl, mut buf) = fade_buf(2);
        tx.send(Chunk::new(0, vec![1.0; 40])).unwrap();
        ctl.set_paused(true);
        // Both channels of a frame share a gain.
        let l0 = buf.next_sample();
        let r0 = buf.next_sample();
        let l1 = buf.next_sample();
        let r1 = buf.next_sample();
        assert_eq!((l0, r0), (1.0, 1.0));
        assert!((l1 - 0.8).abs() < 1e-5 && l1 == r1);
        // Ends silent on a frame boundary: 5 frames = 10 samples consumed.
        for _ in 0..6 {
            buf.next_sample();
        }
        assert_eq!(ctl.played_frames(), 5);
        assert_eq!(buf.next_sample(), 0.0);
        assert_eq!(ctl.played_frames(), 5);
    }

    #[test]
    fn pause_fade_underrun_while_fading_goes_silent_immediately() {
        let (tx, ctl, mut buf) = fade_buf(1);
        tx.send(Chunk::new(0, vec![1.0, 1.0])).unwrap();
        assert_eq!(buf.next_sample(), 1.0);
        ctl.set_paused(true);
        assert!((buf.next_sample() - 1.0).abs() < 1e-5);
        assert_eq!(buf.next_sample(), 0.0); // underrun mid-fade
        // New audio arriving while paused is held, not played.
        tx.send(Chunk::new(0, vec![7.0; 4])).unwrap();
        assert_eq!(buf.next_sample(), 0.0);
        ctl.set_paused(false);
        assert_eq!(buf.next_sample(), 0.0, "fade-in starts from zero");
    }

    #[test]
    fn pause_fade_starts_silent_when_paused_and_reverses_mid_fade_in() {
        let (tx, rx) = sync_channel::<Chunk<f32>>(2);
        let ctl = control();
        ctl.set_paused(true);
        let mut buf = SampleBuffer::new(rx, Arc::clone(&ctl), 1).with_pause_fade(1000);
        tx.send(Chunk::new(0, vec![1.0; 20])).unwrap();
        assert_eq!(buf.next_sample(), 0.0, "created paused: starts silent");
        assert_eq!(ctl.played_frames(), 0);

        ctl.set_paused(false);
        let up: Vec<f32> = (0..3).map(|_| buf.next_sample()).collect();
        assert!((up[2] - 0.4).abs() < 1e-5, "{up:?}");
        // Pausing mid fade-in ramps down from the current gain, not from 1.0.
        ctl.set_paused(true);
        let down: Vec<f32> = (0..3).map(|_| buf.next_sample()).collect();
        assert!((down[0] - 0.6).abs() < 1e-5, "{down:?}");
        assert!((down[2] - 0.2).abs() < 1e-5, "{down:?}");
    }

    /// Without `with_pause_fade` (integer / DoP / default) the cut stays immediate.
    #[test]
    fn integer_buffer_pause_is_an_immediate_cut() {
        let (tx, rx) = sync_channel::<Chunk<i32>>(2);
        let ctl = control();
        let mut buf: SampleBuffer<i32> = SampleBuffer::new(rx, Arc::clone(&ctl), 1);
        tx.send(Chunk::new(0, vec![100, 200, 300])).unwrap();
        assert_eq!(buf.next_sample(), 100);
        ctl.set_paused(true);
        assert_eq!(buf.next_sample(), 0);
        ctl.set_paused(false);
        assert_eq!(buf.next_sample(), 200);
    }

    /// A frame consumed from a chunk of an old generation must not be counted
    /// after `flush()`: the callback read the generation, flush ran, then the
    /// frame was attributed.
    #[test]
    fn played_frame_of_flushed_chunk_is_not_counted_after_flush() {
        let (tx, rx) = sync_channel::<Chunk<f32>>(4);
        let ctl = control();
        let mut buf = SampleBuffer::new(rx, Arc::clone(&ctl), 1);
        tx.send(Chunk::new(0, vec![1.0; 4])).unwrap();
        assert_eq!(buf.next_sample(), 1.0);
        assert_eq!(ctl.played_frames(), 1);

        ctl.flush();
        // The in-hand gen-0 tail is dropped; fresh audio counts from zero.
        tx.send(Chunk::new(1, vec![2.0; 2])).unwrap();
        assert_eq!(buf.next_sample(), 2.0);
        assert_eq!(ctl.played_frames(), 1);
        // Late attribution under the old generation (what a racing callback does).
        ctl.add_played_frames(0, 1);
        assert_eq!(ctl.played_frames(), 1);
    }

    // ── GainRamp ─────────────────────────────────────────────────────────

    #[test]
    fn gain_ramp_reaches_target_and_applies_multiplicatively() {
        let mut ramp = GainRamp::new(1000, 1, 1.0); // 1000 Hz -> 5 samples to ramp
        let mut out = 0.0;
        for _ in 0..100 {
            out = ramp.apply(1.0, 0.5);
        }
        assert!(
            (out - 0.5).abs() < 1e-6,
            "ramp must settle at target, got {out}"
        );
    }

    #[test]
    fn gain_ramp_does_not_jump_instantly() {
        let mut ramp = GainRamp::new(48_000, 2, 1.0); // long ramp in sample terms
        let first = ramp.apply(1.0, 0.0);
        assert!(
            first > 0.9,
            "gain must not jump to the target on the very first sample (got {first})"
        );
    }

    #[test]
    fn gain_ramp_starts_at_initial_gain() {
        let mut ramp = GainRamp::new(48_000, 2, 0.1);
        assert_eq!(
            ramp.apply(1.0, 0.1),
            0.1,
            "a stream opened at gain 0.1 must not start at full scale"
        );
        // Non-finite initial gain falls back to unity rather than poisoning the ramp.
        let mut ramp = GainRamp::new(48_000, 2, f32::NAN);
        assert_eq!(ramp.apply(1.0, 1.0), 1.0);
    }

    #[test]
    fn gain_ramp_slope_and_timing() {
        // 1000 Hz mono: RAMP_MS 5 ms -> 5 interleaved samples for a full 0..1 swing.
        let mut ramp = GainRamp::new(1000, 1, 1.0);
        let out: Vec<f32> = (0..6).map(|_| ramp.apply(1.0, 0.0)).collect();
        let expect = [0.8, 0.6, 0.4, 0.2, 0.0, 0.0];
        for (o, e) in out.iter().zip(expect) {
            assert!((o - e).abs() < 1e-5, "got {out:?}");
        }
        // Stereo doubles the number of interleaved samples per ramp.
        let mut ramp = GainRamp::new(1000, 2, 0.0);
        let out: Vec<f32> = (0..10).map(|_| ramp.apply(1.0, 1.0)).collect();
        assert!((out[4] - 0.5).abs() < 1e-5, "got {out:?}");
        assert!((out[9] - 1.0).abs() < 1e-5, "got {out:?}");
    }

    // ── Conversion rounding ──────────────────────────────────────────────

    #[test]
    fn integer_conversions_round_to_nearest() {
        // 0.6 LSB: truncation would give 0 / 32766 / -0.
        assert_eq!(f32_to_i16(0.6 / 32767.0), 1);
        assert_eq!(f32_to_i16(-0.6 / 32767.0), -1);
        assert_eq!(f32_to_i16(0.4 / 32767.0), 0);
        assert_eq!(f32_to_i16(0.99999), i16::MAX);
        assert_eq!(f32_to_i16(-0.99999), -i16::MAX);
        assert_eq!(f32_to_i16(f32::NAN), 0);

        assert_eq!(f32_to_i32(0.4 / 2147483648.0), 0);
        assert_eq!(f32_to_i32(0.6 / 2147483648.0), 1);
        assert_eq!(f32_to_i32(-0.6 / 2147483648.0), -1);
        assert_eq!(f32_to_i32(1.0), i32::MAX);
        assert_eq!(f32_to_i32(f32::NAN), 0);
    }

    #[test]
    fn i24_conversion_range_and_packing() {
        assert_eq!(f32_to_i24(0.0), 0);
        assert_eq!(f32_to_i24(1.0), I24_MAX);
        assert_eq!(f32_to_i24(-1.0), -I24_MAX);
        assert_eq!(f32_to_i24(3.0), I24_MAX);
        assert_eq!(f32_to_i24(0.6 / I24_MAX as f32), 1);
        assert_eq!(f32_to_i24(f32::NAN), 0);
        assert_eq!(i24_to_le_bytes(I24_MAX), [0xFF, 0xFF, 0x7F]);
        assert_eq!(i24_to_le_bytes(-1), [0xFF, 0xFF, 0xFF]);
        assert_eq!(i24_to_le_bytes(0x0012_3456), [0x56, 0x34, 0x12]);
    }

    // ── Generation semantics ─────────────────────────────────────────────

    /// A chunk tagged with a generation newer than the one the callback
    /// loaded (flush racing the callback) must be kept, not treated as stale.
    #[test]
    fn newer_generation_chunk_is_not_dropped() {
        let (tx, rx) = sync_channel::<Chunk<f32>>(2);
        let ctl = control();
        let mut buf = SampleBuffer::new(rx, Arc::clone(&ctl), 1);

        tx.send(Chunk::new(7, vec![4.0, 5.0])).unwrap();
        assert_eq!(ctl.generation(), 0);
        assert_eq!(buf.next_sample(), 4.0);
        assert_eq!(buf.next_sample(), 5.0);

        // Also while paused: the newer chunk is held, then played on resume.
        tx.send(Chunk::new(9, vec![6.0])).unwrap();
        ctl.set_paused(true);
        assert_eq!(buf.next_sample(), 0.0);
        ctl.set_paused(false);
        assert_eq!(buf.next_sample(), 6.0);
    }

    /// Dropping a mid-frame tail on flush restarts frame accounting.
    #[test]
    fn flush_mid_frame_resets_frame_phase() {
        let (tx, rx) = sync_channel::<Chunk<f32>>(2);
        let ctl = control();
        let mut buf = SampleBuffer::new(rx, Arc::clone(&ctl), 2);

        tx.send(Chunk::new(0, vec![1.0, 2.0, 3.0, 4.0])).unwrap();
        assert_eq!(buf.next_sample(), 1.0); // half a frame

        ctl.flush();
        tx.send(Chunk::new(1, vec![7.0, 8.0])).unwrap();
        assert_eq!(buf.next_sample(), 7.0);
        assert_eq!(
            ctl.played_frames(),
            0,
            "first sample of a fresh stereo frame must not complete a frame"
        );
        assert_eq!(buf.next_sample(), 8.0);
        assert_eq!(ctl.played_frames(), 1);
    }

    // ── Recycling ────────────────────────────────────────────────────────

    #[test]
    fn spent_and_stale_vecs_are_returned_to_the_producer() {
        let (tx, rx) = sync_channel::<Chunk<f32>>(4);
        let (rtx, rrx) = sync_channel::<Vec<f32>>(4);
        let ctl = control();
        let mut buf = SampleBuffer::new(rx, Arc::clone(&ctl), 1).with_recycler(rtx);

        let mut first = Vec::with_capacity(16);
        first.extend([1.0, 2.0]);
        tx.send(Chunk::new(0, first)).unwrap();
        tx.send(Chunk::new(0, vec![3.0])).unwrap();
        assert_eq!(buf.next_sample(), 1.0);
        assert_eq!(buf.next_sample(), 2.0);
        assert!(rrx.try_recv().is_err(), "nothing spent yet");
        // Exhausting the first chunk recycles it on refill.
        assert_eq!(buf.next_sample(), 3.0);
        let back = rrx.try_recv().expect("spent Vec handed back");
        assert!(back.is_empty());
        assert!(back.capacity() >= 16);

        // A stale queued chunk is recycled rather than freed in the callback.
        ctl.flush();
        tx.send(Chunk::new(0, vec![9.0; 8])).unwrap();
        tx.send(Chunk::new(1, vec![5.0])).unwrap();
        assert_eq!(buf.next_sample(), 5.0);
        let mut got = 0;
        while let Ok(v) = rrx.try_recv() {
            assert!(v.is_empty());
            got += 1;
        }
        assert_eq!(got, 2, "stale queued chunk and the spent in-hand chunk");
    }

    #[test]
    fn full_recycle_channel_does_not_block_or_panic() {
        let (tx, rx) = sync_channel::<Chunk<f32>>(4);
        let (rtx, rrx) = sync_channel::<Vec<f32>>(1);
        let mut buf = SampleBuffer::new(rx, control(), 1).with_recycler(rtx);
        for i in 0..4 {
            tx.send(Chunk::new(0, vec![i as f32])).unwrap();
        }
        for i in 0..4 {
            assert_eq!(buf.next_sample(), i as f32);
        }
        assert_eq!(rrx.try_iter().count(), 1);
    }

    // ── DoP silence ──────────────────────────────────────────────────────

    fn marker(word: i32) -> u8 {
        (word >> 24) as u8
    }

    #[test]
    fn dop_silence_alternates_marker_per_frame_with_idle_payload() {
        let (_tx, rx) = sync_channel::<Chunk<i32>>(1);
        let mut buf = SampleBuffer::new(rx, control(), 2).with_dop_silence();
        let words: Vec<i32> = (0..8).map(|_| buf.next_sample()).collect();
        let markers: Vec<u8> = words.iter().map(|&w| marker(w)).collect();
        assert_eq!(markers, [0x05, 0x05, 0xFA, 0xFA, 0x05, 0x05, 0xFA, 0xFA]);
        for w in words {
            assert_eq!((w >> 16) & 0xFF, 0x69);
            assert_eq!((w >> 8) & 0xFF, 0x69);
            assert_eq!(w & 0xFF, 0);
        }
    }

    #[test]
    fn dop_silence_continues_marker_phase_after_real_audio_and_while_paused() {
        let (tx, rx) = sync_channel::<Chunk<i32>>(2);
        let ctl = control();
        let mut buf = SampleBuffer::new(rx, Arc::clone(&ctl), 1).with_dop_silence();
        let real = |m: u8| (i32::from(m) << 24) | (0x12 << 16) | (0x34 << 8);
        let real_a = (0xFAu32 << 24) as i32 | (0x12 << 16) | (0x34 << 8);
        tx.send(Chunk::new(0, vec![real(0x05), real_a])).unwrap();
        assert_eq!(buf.next_sample(), real(0x05));
        assert_eq!(buf.next_sample(), real_a);
        // Underrun: last real marker was 0xFA, idle continues with 0x05.
        assert_eq!(marker(buf.next_sample()), 0x05);
        assert_eq!(marker(buf.next_sample()), 0xFA);

        // Pause also emits idle DoP, not zeros.
        ctl.set_paused(true);
        let w = buf.next_sample();
        assert_ne!(w, 0);
        assert_eq!(marker(w), 0x05);
        assert_eq!((w >> 16) & 0xFF, 0x69);
    }

    #[test]
    fn plain_i32_silence_stays_zero() {
        let (_tx, rx) = sync_channel::<Chunk<i32>>(1);
        let mut buf: SampleBuffer<i32> = SampleBuffer::new(rx, control(), 2);
        assert_eq!(buf.next_sample(), 0);
    }
}
