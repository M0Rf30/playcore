// SPDX-License-Identifier: MIT OR Apache-2.0

//! Lock-free, allocation-free control block shared between the engine's
//! async API and every audio output's real-time callback.
//!
//! Pause / flush / gain must reach the audio thread instantly, without
//! waiting for the decode thread to notice on its next loop turn — that is
//! the whole point of this type. Every field is a plain atomic; there is no
//! mutex and no allocation on the hot path (methods here are called from the
//! cpal / PipeWire / DoP real-time callback on every sample).
//!
//! One [`OutputControl`] is owned by the application's playback engine
//! for its entire lifetime (not per-song, not per-`MultiOutput`) and cloned
//! into every backend constructed for it. That way `pause()` / `seek()` /
//! `set_volume()` act on the SAME control block the real-time callback reads,
//! regardless of whether the output was rebuilt or a cached one was reused
//! (e.g. gapless `next`/`previous` reusing the same open device).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

/// Largest linear gain [`OutputControl::set_gain`] accepts (+12 dB).
pub const MAX_GAIN: f32 = 4.0;

/// Bits of [`SharedState::played`] holding the frame count; the generation tag
/// occupies the bits above. 40 bits is ~1.1e12 frames (over 30 years at 384 kHz).
const FRAME_BITS: u32 = 40;
const FRAME_MASK: u64 = (1 << FRAME_BITS) - 1;
/// Width of the generation tag packed above the frame count.
const TAG_MASK: u64 = (1 << (64 - FRAME_BITS)) - 1;

/// The packed generation tag of `generation` (its low 24 bits).
#[inline]
fn tag_of(generation: u64) -> u64 {
    generation & TAG_MASK
}

/// Whether tag `a` precedes tag `b` in the wrapping 24-bit generation order.
#[inline]
fn tag_older(a: u64, b: u64) -> bool {
    a != b && (b.wrapping_sub(a) & TAG_MASK) <= TAG_MASK / 2
}

/// Clamp `gain` to `0.0..=MAX_GAIN`; `None` for `NaN`.
#[inline]
fn sanitize_gain(gain: f32) -> Option<f32> {
    if gain.is_nan() {
        None
    } else {
        Some(gain.clamp(0.0, MAX_GAIN))
    }
}

/// Shared out-of-band control state for one engine's audio outputs.
///
/// `flush_generation` is bumped by the engine BEFORE a seek, stop, or
/// user-initiated song change (see [`Self::flush`]). Every audio chunk
/// produced after that point is tagged with the new generation; every
/// backend drops chunks — and any in-flight partial chunk — whose
/// generation is stale. Natural gapless / crossfade transitions do NOT bump
/// it, so they are never interrupted.
#[derive(Debug)]
pub struct OutputControl {
    shared: Arc<SharedState>,
    /// Linear gain (`0.0..=`[`MAX_GAIN`], 1.0 in normal use), IEEE-754 bits of an `f32`.
    /// Applied at playback time in the callback with a short ramp to avoid
    /// clicks, not baked into chunks at decode/write time. Per-control (see
    /// [`Self::with_own_gain`]) so every output can carry its own gain.
    gain_bits: AtomicU32,
}

/// State shared by an engine's control block and every per-output derivative.
#[derive(Debug)]
struct SharedState {
    paused: AtomicBool,
    flush_generation: AtomicU64,
    /// Frames (not interleaved samples) actually handed to the device since
    /// the last [`OutputControl::flush`] or [`OutputControl::reset_played_frames`].
    /// Used to compute the audible playback position, immune to however deep
    /// the upstream queues are.
    ///
    /// Packed as `generation tag (24 bits) << 40 | frames (40 bits)`. Every add
    /// names the generation its audio was produced under and is applied by CAS
    /// only against that tag, so a callback that read frames of an older
    /// generation can never land them on a counter [`OutputControl::flush`]
    /// already reset.
    played: AtomicU64,
}

impl OutputControl {
    pub fn new() -> Self {
        Self {
            shared: Arc::new(SharedState {
                paused: AtomicBool::new(false),
                flush_generation: AtomicU64::new(0),
                played: AtomicU64::new(0),
            }),
            gain_bits: AtomicU32::new(1.0f32.to_bits()),
        }
    }

    /// A control block sharing pause / flush / played-frames state with
    /// `self` but with its OWN gain, initialised to `gain`. Lets each output
    /// apply (or skip) the software volume independently. `gain` is sanitised
    /// like [`Self::set_gain`]; a `NaN` falls back to unity.
    pub fn with_own_gain(&self, gain: f32) -> Self {
        Self {
            shared: self.shared.clone(),
            gain_bits: AtomicU32::new(sanitize_gain(gain).unwrap_or(1.0).to_bits()),
        }
    }

    #[inline]
    pub fn is_paused(&self) -> bool {
        self.shared.paused.load(Ordering::Acquire)
    }

    #[inline]
    pub fn set_paused(&self, paused: bool) {
        self.shared.paused.store(paused, Ordering::Release);
    }

    #[inline]
    pub fn generation(&self) -> u64 {
        self.shared.flush_generation.load(Ordering::Acquire)
    }

    /// Bump the flush generation and reset the played-frame counter.
    ///
    /// The counter restarts at 0 under the new generation. Frames a callback
    /// attributes to the OLD generation after this point are ignored (see
    /// [`Self::add_played_frames`]); frames it attributes to the new one are
    /// kept even if they land before the reset itself completes.
    ///
    /// Call this BEFORE issuing a seek, a user-initiated stop, or a
    /// user-initiated song change (next/previous/play N/clear-while-playing).
    /// Every backend drops queued and in-flight audio tagged with an older
    /// generation, so stale audio never reaches the device. Returns the new
    /// generation.
    pub fn flush(&self) -> u64 {
        let g = self.shared.flush_generation.fetch_add(1, Ordering::AcqRel) + 1;
        let tag = tag_of(g);
        let played = &self.shared.played;
        let mut cur = played.load(Ordering::Acquire);
        // A callback already counting under the new generation has installed
        // the tag itself; resetting would drop its (post-flush) frames.
        while tag_older(cur >> FRAME_BITS, tag) {
            match played.compare_exchange_weak(
                cur,
                tag << FRAME_BITS,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
        g
    }

    #[inline]
    pub fn gain(&self) -> f32 {
        f32::from_bits(self.gain_bits.load(Ordering::Acquire))
    }

    /// Set the live linear gain.
    ///
    /// The value is sanitised so the audio thread never sees a poisonous
    /// target: negative gains (polarity inversion) clamp to `0.0`, values above
    /// [`MAX_GAIN`] (including `+inf`) clamp to [`MAX_GAIN`], and a `NaN` is
    /// ignored, leaving the previous gain in place.
    #[inline]
    pub fn set_gain(&self, gain: f32) {
        if let Some(gain) = sanitize_gain(gain) {
            self.gain_bits.store(gain.to_bits(), Ordering::Release);
        }
    }

    /// Frames played since the last [`Self::flush`] / [`Self::reset_played_frames`].
    #[inline]
    pub fn played_frames(&self) -> u64 {
        let cur = self.shared.played.load(Ordering::Acquire);
        // A flush bumped the generation but has not reset the counter yet.
        if tag_older(cur >> FRAME_BITS, tag_of(self.generation())) {
            0
        } else {
            cur & FRAME_MASK
        }
    }

    /// Count `n` frames of audio produced under flush `generation` as played.
    ///
    /// Ignored when `generation` is older than the counter's (a flush has
    /// happened since the audio was taken from its chunk), so a callback racing
    /// [`Self::flush`] never leaks a stale frame into the fresh count. A newer
    /// `generation` than the counter's (flush bumped, reset not yet applied)
    /// restarts the counter at `n`. Lock-free and allocation-free.
    #[inline]
    pub fn add_played_frames(&self, generation: u64, n: u64) {
        let tag = tag_of(generation);
        let played = &self.shared.played;
        let mut cur = played.load(Ordering::Acquire);
        loop {
            let cur_tag = cur >> FRAME_BITS;
            let next = if cur_tag == tag {
                (tag << FRAME_BITS) | ((cur & FRAME_MASK).wrapping_add(n) & FRAME_MASK)
            } else if tag_older(cur_tag, tag) {
                (tag << FRAME_BITS) | (n & FRAME_MASK)
            } else {
                return; // stale generation
            };
            match played.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return,
                Err(actual) => cur = actual,
            }
        }
    }

    /// Reset the played-frame counter WITHOUT bumping the flush generation.
    ///
    /// Used at natural (non-flushing) song boundaries — gapless / crossfade
    /// in-thread advances — so `elapsed` restarts at 0 for the new song
    /// without discarding any already-queued audio (which a `flush()` would
    /// do, audibly interrupting the transition).
    #[inline]
    pub fn reset_played_frames(&self) {
        let tag = tag_of(self.generation());
        self.shared
            .played
            .store(tag << FRAME_BITS, Ordering::Release);
    }
}

impl Default for OutputControl {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paused_defaults_false_and_round_trips() {
        let c = OutputControl::new();
        assert!(!c.is_paused());
        c.set_paused(true);
        assert!(c.is_paused());
        c.set_paused(false);
        assert!(!c.is_paused());
    }

    #[test]
    fn gain_defaults_to_unity_and_round_trips() {
        let c = OutputControl::new();
        assert!((c.gain() - 1.0).abs() < f32::EPSILON);
        c.set_gain(0.25);
        assert!((c.gain() - 0.25).abs() < f32::EPSILON);
    }

    #[test]
    fn set_gain_sanitises_nan_inf_and_negative() {
        let c = OutputControl::new();
        c.set_gain(0.5);
        c.set_gain(f32::NAN);
        assert_eq!(c.gain(), 0.5, "NaN must leave the previous gain");
        c.set_gain(-0.7);
        assert_eq!(c.gain(), 0.0, "negative gain must clamp to silence");
        c.set_gain(f32::NEG_INFINITY);
        assert_eq!(c.gain(), 0.0);
        c.set_gain(f32::INFINITY);
        assert_eq!(c.gain(), MAX_GAIN);
        c.set_gain(1000.0);
        assert_eq!(c.gain(), MAX_GAIN);

        let child = c.with_own_gain(f32::NAN);
        assert_eq!(child.gain(), 1.0);
        assert_eq!(c.with_own_gain(-1.0).gain(), 0.0);
    }

    #[test]
    fn flush_bumps_generation_monotonically() {
        let c = OutputControl::new();
        assert_eq!(c.generation(), 0);
        assert_eq!(c.flush(), 1);
        assert_eq!(c.flush(), 2);
        assert_eq!(c.generation(), 2);
    }

    #[test]
    fn flush_resets_played_frames() {
        let c = OutputControl::new();
        c.add_played_frames(0, 1_000);
        assert_eq!(c.played_frames(), 1_000);
        let g = c.flush();
        assert_eq!(c.played_frames(), 0);
        c.add_played_frames(g, 3);
        assert_eq!(c.played_frames(), 3);
    }

    #[test]
    fn played_frames_accumulate() {
        let c = OutputControl::new();
        c.add_played_frames(0, 10);
        c.add_played_frames(0, 5);
        assert_eq!(c.played_frames(), 15);
    }

    /// The off-by-one race: a callback that took a frame from an old-generation
    /// chunk and adds it AFTER `flush()` must not count in the fresh total.
    #[test]
    fn stale_generation_add_after_flush_is_ignored() {
        let c = OutputControl::new();
        c.add_played_frames(0, 100);
        let g = c.flush();
        assert_eq!(g, 1);
        c.add_played_frames(0, 1); // stale: chunk of generation 0
        assert_eq!(c.played_frames(), 0, "stale frame must not count");
        c.add_played_frames(g, 4);
        c.add_played_frames(0, 1); // stale again, after fresh frames
        assert_eq!(c.played_frames(), 4);
    }

    /// A new-generation frame landing between the generation bump and the
    /// counter reset is kept, and `played_frames()` hides the old count in
    /// that window.
    #[test]
    fn new_generation_add_survives_flush_window() {
        let c = OutputControl::new();
        c.add_played_frames(0, 100);
        // Simulate the window: generation bumped, counter not yet reset.
        c.shared.flush_generation.fetch_add(1, Ordering::AcqRel);
        assert_eq!(
            c.played_frames(),
            0,
            "old count hidden once generation moved"
        );
        c.add_played_frames(1, 2);
        assert_eq!(c.played_frames(), 2);
    }

    #[test]
    fn generation_tag_wraps_without_confusing_order() {
        let c = OutputControl::new();
        let wrap = TAG_MASK + 1;
        c.shared.flush_generation.store(wrap - 1, Ordering::Release);
        c.reset_played_frames();
        c.add_played_frames(wrap - 1, 7);
        let g = c.flush(); // tag wraps to 0
        assert_eq!(g, wrap);
        c.add_played_frames(wrap - 1, 1); // stale across the wrap
        assert_eq!(c.played_frames(), 0);
        c.add_played_frames(g, 5);
        assert_eq!(c.played_frames(), 5);
    }

    #[test]
    fn concurrent_flush_never_counts_stale_frames() {
        let c = Arc::new(OutputControl::new());
        let flushes = 2_000u64;
        let cb = {
            let c = Arc::clone(&c);
            std::thread::spawn(move || {
                // Mimics the callback: each frame is tagged with the generation
                // of the chunk it came from, read once up front.
                let mut g = c.generation();
                while g < flushes {
                    c.add_played_frames(g, 1);
                    g = c.generation();
                }
            })
        };
        for _ in 0..flushes {
            c.flush();
        }
        cb.join().unwrap();
        // The callback only ever adds under the generation it observed, so
        // once flushed past, nothing can remain.
        assert_eq!(c.played_frames(), 0);
    }

    #[test]
    fn reset_played_frames_does_not_bump_generation() {
        let c = OutputControl::new();
        c.flush();
        let gen_before = c.generation();
        c.add_played_frames(gen_before, 42);
        c.reset_played_frames();
        assert_eq!(c.played_frames(), 0);
        c.add_played_frames(gen_before, 1);
        assert_eq!(c.played_frames(), 1);
        c.reset_played_frames();
        assert_eq!(c.played_frames(), 0);
        assert_eq!(
            c.generation(),
            gen_before,
            "a soft reset (natural song transition) must not flush queued audio"
        );
    }

    #[test]
    fn per_output_gain_shares_state_but_not_gain() {
        let master = OutputControl::new();
        let child = master.with_own_gain(0.5);
        assert!((child.gain() - 0.5).abs() < f32::EPSILON);
        master.set_gain(0.2);
        assert!((child.gain() - 0.5).abs() < f32::EPSILON);
        master.set_paused(true);
        assert!(child.is_paused());
        child.add_played_frames(0, 7);
        assert_eq!(master.played_frames(), 7);
        master.flush();
        assert_eq!(child.generation(), 1);
    }
}
