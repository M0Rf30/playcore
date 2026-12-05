// SPDX-License-Identifier: MIT OR Apache-2.0

//! Crossfade / MixRamp DSP primitives.
//!
//! These are the pure, deterministic building blocks for overlapping two
//! tracks at a boundary: the gain curves, the buffer mixer, the window size,
//! and the MixRamp dB→gain conversion. They are decoupled from the playback
//! engine so they can be unit-tested without an audio device.
//!
//! The look-ahead integration that wires these into playback — opening the
//! next decoder before EOS so two streams overlap, honoring MixRamp tags and
//! CUE/rangeid range boundaries — belongs to the application's engine, not to
//! this module.

use std::f32::consts::FRAC_PI_2;

/// A song shorter than this many seconds is never cross-faded (mpd's `MIN_TOTAL_TIME`).
pub const CROSSFADE_MIN_TOTAL_SECS: u64 = 20;

/// Whether a song of `total_samples` length is eligible to cross-fade
/// with a `cf_window`-sample overlap. Mirrors mpd
/// `CrossFadeSettings::CanCrossFadeSong` (`src/player/CrossFade.cxx`):
/// the song must be at least [`CROSSFADE_MIN_TOTAL_SECS`] long, and the
/// crossfade window must fit strictly within it. `total_samples` and
/// `cf_window` are both interleaved sample counts at `samples_per_second`.
///
/// Only the *current* song is checked; the caller must also make sure the
/// window (e.g. a MixRamp overlap) fits the incoming song.
#[must_use]
pub fn can_cross_fade_song(total_samples: u64, cf_window: u64, samples_per_second: u64) -> bool {
    let min_total_samples = CROSSFADE_MIN_TOTAL_SECS.saturating_mul(samples_per_second);
    total_samples >= min_total_samples && cf_window < total_samples
}

/// Equal-power (constant-power) crossfade gains for a normalised `progress`
/// in `0.0..=1.0`. Returns `(fade_out, fade_in)`.
///
/// `out = cos(p·π/2)`, `in = sin(p·π/2)`, so `out² + in² = 1`: the summed
/// power stays constant across the fade for *uncorrelated* material (the usual
/// case for two different tracks), with no perceived dip in the middle. At
/// `p = 0.5` both gains are ≈0.707 (−3 dB). For fully *correlated* material
/// (the same signal on both sides) the amplitudes add instead and the mix
/// swells by up to +3 dB at mid-fade.
#[must_use]
pub fn equal_power_gains(progress: f32) -> (f32, f32) {
    let p = progress.clamp(0.0, 1.0);
    let angle = p * FRAC_PI_2;
    (angle.cos(), angle.sin())
}

/// Linear crossfade gains for `progress` in `0.0..=1.0`: `(1 - p, p)`.
///
/// Linear sums to constant *amplitude* (not power): correlated material stays
/// at unity throughout, but uncorrelated material (two different tracks) dips
/// by about −3 dB in power at mid-fade (`0.5² + 0.5² = 0.5`). Prefer
/// [`equal_power_gains`] for music.
#[must_use]
pub fn linear_gains(progress: f32) -> (f32, f32) {
    let p = progress.clamp(0.0, 1.0);
    (1.0 - p, p)
}

/// Number of interleaved f32 samples in a `seconds`-long window for the given
/// stream geometry (`sample_rate` Hz, `channels` channels).
#[must_use]
pub fn crossfade_window_samples(sample_rate: u32, channels: u8, seconds: u32) -> usize {
    sample_rate as usize * channels as usize * seconds as usize
}

/// Mix `src` into `dest` in place with per-stream gains:
/// `dest[i] = dest[i] * dest_gain + src[i] * src_gain`, over the overlapping
/// prefix (`min(dest.len(), src.len())`). Used to overlap the fading-out tail
/// of one track with the fading-in head of the next.
///
/// The gains are constant for the whole call, so calling this once per large
/// chunk with a single progress value steps the gain (audible zipper noise);
/// use [`mix_ramp_into`] to ramp the gains per frame. `dest[src.len()..]` is
/// left untouched, i.e. at full gain, with no fade applied.
pub fn mix_into(dest: &mut [f32], src: &[f32], dest_gain: f32, src_gain: f32) {
    let n = dest.len().min(src.len());
    for i in 0..n {
        dest[i] = dest[i] * dest_gain + src[i] * src_gain;
    }
}

/// Mix `src` into `dest` in place while the crossfade progress advances
/// linearly from `p0` (at the first frame) to `p1` (just past the last mixed
/// frame), recomputing the gain pair per *frame* with `gains` (for example
/// [`equal_power_gains`] or [`linear_gains`]); every channel of a frame shares
/// its gains, so there is no zipper noise. Mixes the whole frames of the
/// overlapping prefix (`min(dest.len(), src.len())` rounded down to a multiple
/// of `channels`); anything beyond is left untouched. `channels == 0` is a no-op.
pub fn mix_ramp_into(
    dest: &mut [f32],
    src: &[f32],
    p0: f32,
    p1: f32,
    channels: usize,
    gains: fn(f32) -> (f32, f32),
) {
    if channels == 0 {
        return;
    }
    let frames = dest.len().min(src.len()) / channels;
    if frames == 0 {
        return;
    }
    let step = (p1 - p0) / frames as f32;
    for (i, (d, s)) in dest
        .chunks_exact_mut(channels)
        .zip(src.chunks_exact(channels))
        .enumerate()
    {
        let (dg, sg) = gains(p0 + step * i as f32);
        for (d, s) in d.iter_mut().zip(s) {
            *d = *d * dg + *s * sg;
        }
    }
}

/// Convert a MixRamp threshold in dBFS to a linear amplitude (`10^(db/20)`).
///
/// MixRamp uses `mixrampdb` plus the per-file `MIXRAMP_START`/`MIXRAMP_END`
/// analysis tags to pick the overlap point where the outgoing track has decayed
/// to this level; computing that point needs the tags, but the dB→gain step is
/// shared and unit-testable here.
#[must_use]
pub fn mixramp_db_to_gain(db: f32) -> f32 {
    10f32.powf(db / 20.0)
}

/// Port of MPD's `mixramp_interpolate`: scan a MixRamp ramp list
/// `"<db> <sec>;<db> <sec>;..."` (dB values monotonically increasing) and
/// return the time in seconds at which the level crosses `required_db`.
///
/// Returns `None` when the required level is above all entries, on any parse
/// failure, or when `required_db` or any entry is not finite (tags are
/// file-controlled and `f32::parse` accepts `nan`/`inf`). MPD returns −1; we
/// use `None` so callers fall back cleanly.
#[must_use]
pub fn mixramp_interpolate(ramp_list: &str, required_db: f32) -> Option<f32> {
    if !required_db.is_finite() {
        return None;
    }
    let mut last_db: f32 = 0.0;
    let mut last_dur: f32 = 0.0;
    let mut has_last = false;

    for entry in ramp_list.split(';') {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        let (db_str, dur_str) = entry.split_once(' ')?;
        let db: f32 = db_str.trim().parse().ok()?;
        let dur: f32 = dur_str.trim().parse().ok()?;
        if !db.is_finite() || !dur.is_finite() {
            return None;
        }

        if db == required_db {
            return Some(dur);
        }
        if db < required_db {
            last_db = db;
            last_dur = dur;
            has_last = true;
        } else {
            // db > required_db
            if !has_last {
                // required is below all entries: return the first (smallest) time
                return Some(dur);
            }
            // interpolate between the last-saved point and this one
            return Some(last_dur + (required_db - last_db) * (dur - last_dur) / (db - last_db));
        }
    }
    // required_db is above all entries → no crossing found
    None
}

/// Longest MixRamp overlap accepted by [`mixramp_overlap_seconds`]; a bogus tag
/// must not request an absurd window.
pub const MAX_MIXRAMP_OVERLAP_SECS: f32 = 60.0;

/// Compute the MixRamp crossfade overlap window in seconds, or `None` to fall
/// back to a time-based crossfade.
///
/// * `next_start` — the incoming track's `MIXRAMP_START` tag value.
/// * `cur_end`    — the outgoing track's `MIXRAMP_END` tag value.
/// * `*_rg_db`   — ReplayGain dB already applied to each respective track.
/// * `delay`     — extra silence gap from `mixrampdelay` (seconds).
///
/// Returns `None` if any numeric input is not finite or the resulting overlap
/// exceeds [`MAX_MIXRAMP_OVERLAP_SECS`]. The incoming track's length is not
/// known here: the caller must still check that the window fits it.
#[must_use]
pub fn mixramp_overlap_seconds(
    next_start: Option<&str>,
    cur_end: Option<&str>,
    mixramp_db: f32,
    cur_rg_db: f32,
    next_rg_db: f32,
    delay: f32,
) -> Option<f32> {
    if !(mixramp_db.is_finite()
        && cur_rg_db.is_finite()
        && next_rg_db.is_finite()
        && delay.is_finite())
    {
        return None;
    }
    let (ns, ce) = (next_start?, cur_end?);
    let oc = mixramp_interpolate(ns, mixramp_db - next_rg_db)?;
    let op = mixramp_interpolate(ce, mixramp_db - cur_rg_db)?;
    if oc < 0.0 || op < 0.0 {
        return None;
    }
    let overlap = oc + op;
    if overlap.is_finite() && delay <= overlap && overlap - delay <= MAX_MIXRAMP_OVERLAP_SECS {
        Some(overlap - delay)
    } else {
        None
    }
}

/// Interleaved-sample count for a fractional-seconds window.
///
/// The window is a whole number of frames (rounded to the nearest frame), so
/// it is always a multiple of `channels`. Negative or non-finite `seconds`
/// yield 0; the product saturates instead of overflowing, so callers that size
/// buffers from it must clamp `seconds` first.
#[must_use]
pub fn window_samples_secs(sample_rate: u32, channels: u8, seconds: f32) -> usize {
    if !seconds.is_finite() {
        return 0;
    }
    let frames = (f64::from(sample_rate) * f64::from(seconds.max(0.0))).round() as usize;
    frames.saturating_mul(usize::from(channels))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    #[test]
    fn equal_power_endpoints_and_midpoint() {
        let (o0, i0) = equal_power_gains(0.0);
        assert!(
            close(o0, 1.0) && close(i0, 0.0),
            "start: full out, silent in"
        );
        let (o1, i1) = equal_power_gains(1.0);
        assert!(close(o1, 0.0) && close(i1, 1.0), "end: silent out, full in");
        let (om, im) = equal_power_gains(0.5);
        let mid = std::f32::consts::FRAC_1_SQRT_2; // ≈0.7071, −3 dB
        assert!(close(om, mid) && close(im, mid), "−3 dB mid");
        // Equal power: gains² sum to 1 across the fade.
        for step in 0..=10 {
            let (o, i) = equal_power_gains(step as f32 / 10.0);
            assert!(close(o * o + i * i, 1.0), "constant power invariant");
        }
    }

    #[test]
    fn gains_clamp_out_of_range() {
        assert_eq!(equal_power_gains(-1.0), equal_power_gains(0.0));
        assert_eq!(equal_power_gains(2.0), equal_power_gains(1.0));
        assert_eq!(linear_gains(-0.5), (1.0, 0.0));
        assert_eq!(linear_gains(1.5), (0.0, 1.0));
    }

    #[test]
    fn linear_midpoint() {
        assert_eq!(linear_gains(0.5), (0.5, 0.5));
    }

    #[test]
    fn window_sample_count() {
        // 2 s of 44.1 kHz stereo = 44100 * 2 * 2.
        assert_eq!(crossfade_window_samples(44100, 2, 2), 176_400);
        assert_eq!(crossfade_window_samples(48000, 1, 0), 0);
    }

    #[test]
    fn mix_into_applies_gains_over_overlap() {
        let mut dest = [1.0f32, 1.0, 1.0, 1.0];
        let src = [0.5f32, 0.5]; // shorter: only the prefix is mixed
        mix_into(&mut dest, &src, 0.25, 2.0);
        assert!(close(dest[0], 0.25 * 1.0 + 2.0 * 0.5));
        assert!(close(dest[1], 0.25 * 1.0 + 2.0 * 0.5));
        // Beyond src.len() dest is untouched.
        assert!(close(dest[2], 1.0) && close(dest[3], 1.0));
    }

    #[test]
    fn mixramp_db_conversions() {
        assert!(close(mixramp_db_to_gain(0.0), 1.0));
        assert!(close(mixramp_db_to_gain(-6.0), 0.501_187_2));
        assert!(close(mixramp_db_to_gain(-20.0), 0.1));
    }

    // ── mixramp_interpolate ───────────────────────────────────────────────

    #[test]
    fn mixramp_exact_match() {
        // dB value is exactly in the list → return its time directly.
        assert_eq!(mixramp_interpolate("-10 1.5;-5 3.0", -10.0), Some(1.5));
        assert_eq!(mixramp_interpolate("-10 1.5;-5 3.0", -5.0), Some(3.0));
    }

    #[test]
    fn mixramp_interpolates_between_points() {
        // list: -10 @ 0.0 s, -5 @ 2.0 s.  required = -7.5 → midpoint → 1.0 s
        assert!(close(
            mixramp_interpolate("-10 0.0;-5 2.0", -7.5).unwrap(),
            1.0
        ));
    }

    #[test]
    fn mixramp_required_below_all_returns_first() {
        // required_db is below the first entry → MPD returns that entry's time
        // (the "least" crossing).
        assert_eq!(mixramp_interpolate("-5 1.0;-3 2.0", -10.0), Some(1.0));
    }

    #[test]
    fn mixramp_required_above_all_returns_none() {
        // required_db is higher than every entry → no crossing found.
        assert_eq!(mixramp_interpolate("-10 0.0;-5 2.0", 0.0), None);
    }

    #[test]
    fn mixramp_malformed_returns_none() {
        assert_eq!(mixramp_interpolate("notadb 1.0", -5.0), None);
        assert_eq!(mixramp_interpolate("-5", -5.0), None); // missing seconds
    }

    #[test]
    fn mixramp_empty_list_returns_none() {
        assert_eq!(mixramp_interpolate("", -5.0), None);
        assert_eq!(mixramp_interpolate(";;;", -5.0), None);
    }

    // ── mixramp_overlap_seconds ───────────────────────────────────────────

    #[test]
    fn overlap_none_when_tag_missing() {
        // Either tag missing → None.
        assert_eq!(
            mixramp_overlap_seconds(None, Some("-10 2.0"), -17.0, 0.0, 0.0, 0.0),
            None
        );
        assert_eq!(
            mixramp_overlap_seconds(Some("-10 2.0"), None, -17.0, 0.0, 0.0, 0.0),
            None
        );
    }

    #[test]
    fn overlap_sum_minus_delay() {
        // next_start "-20 0.0;-15 2.0", required -17 → (−17−−20)·2.0/(−15−−20) = 1.2 s
        // cur_end    "-20 0.0;-15 3.0", required -17 → 3·3.0/5 = 1.8 s
        let start = "-20 0.0;-15 2.0";
        let end = "-20 0.0;-15 3.0";
        let expected = 1.2 + 1.8; // = 3.0 (delay 0)
        let got = mixramp_overlap_seconds(Some(start), Some(end), -17.0, 0.0, 0.0, 0.0);
        assert!(close(got.unwrap(), expected));
    }

    #[test]
    fn overlap_none_when_delay_exceeds_overlap() {
        // overlap = 1.2 + 1.8 = 3.0 s, delay = 4.0 s → None
        let start = "-20 0.0;-15 2.0";
        let end = "-20 0.0;-15 3.0";
        assert_eq!(
            mixramp_overlap_seconds(Some(start), Some(end), -17.0, 0.0, 0.0, 4.0),
            None
        );
    }

    // ── window_samples_secs ───────────────────────────────────────────────

    #[test]
    fn window_samples_fractional() {
        // 0.5 s of 44100 Hz stereo = 44100 * 2 * 0.5 = 44100
        assert_eq!(window_samples_secs(44100, 2, 0.5), 44100);
        // Negative seconds → 0
        assert_eq!(window_samples_secs(44100, 2, -1.0), 0);
    }

    #[test]
    fn window_samples_is_frame_aligned() {
        // 44100 * 2 * (1/3) = 29400 exactly; truncating the f32 product gave an odd count.
        let w = window_samples_secs(44100, 2, 1.0 / 3.0);
        assert_eq!(w, 29_400);
        for (sr, ch, secs) in [
            (44100u32, 2u8, 0.7f32),
            (48000, 6, 0.123),
            (192_000, 8, 11.0),
        ] {
            assert_eq!(window_samples_secs(sr, ch, secs) % usize::from(ch), 0);
        }
        // Above 2^24 samples an f32 product is no longer exact.
        assert_eq!(window_samples_secs(192_000, 8, 11.0), 192_000 * 8 * 11);
        assert_eq!(window_samples_secs(44100, 2, f32::NAN), 0);
        assert_eq!(window_samples_secs(44100, 2, f32::INFINITY), 0);
    }

    #[test]
    fn mixramp_rejects_non_finite_input() {
        assert_eq!(mixramp_interpolate("-10 1.0;-5 2.0", f32::NAN), None);
        assert_eq!(mixramp_interpolate("-10 1.0;-5 2.0", f32::INFINITY), None);
        assert_eq!(mixramp_interpolate("nan 1.0;-5 2.0", -7.0), None);
        assert_eq!(mixramp_interpolate("-10 inf;-5 2.0", -7.0), None);
        assert_eq!(mixramp_interpolate("-10 1.0;inf 2.0", -7.0), None);
    }

    #[test]
    fn overlap_rejects_non_finite_and_huge() {
        let ok = "-20 0.0;-15 2.0";
        assert!(mixramp_overlap_seconds(Some(ok), Some(ok), -17.0, 0.0, 0.0, 0.0).is_some());
        assert_eq!(
            mixramp_overlap_seconds(Some(ok), Some(ok), f32::NAN, 0.0, 0.0, 0.0),
            None
        );
        assert_eq!(
            mixramp_overlap_seconds(Some(ok), Some(ok), -17.0, f32::NAN, 0.0, 0.0),
            None
        );
        assert_eq!(
            mixramp_overlap_seconds(Some(ok), Some(ok), -17.0, 0.0, 0.0, f32::NAN),
            None
        );
        let huge = "-20 0.0;-15 1e30";
        assert_eq!(
            mixramp_overlap_seconds(Some(huge), Some(ok), -17.0, 0.0, 0.0, 0.0),
            None
        );
        let inf = "-20 0.0;-15 1e38";
        assert_eq!(
            mixramp_overlap_seconds(Some(inf), Some(inf), -17.0, 0.0, 0.0, 0.0),
            None
        );
    }

    #[test]
    fn mix_ramp_ramps_per_frame_and_keeps_channels() {
        // Fade out a constant 1.0 dest into silent src with a linear curve.
        let mut dest = vec![1.0f32; 8]; // 4 stereo frames
        let src = vec![0.0f32; 8];
        mix_ramp_into(&mut dest, &src, 0.0, 1.0, 2, linear_gains);
        let expect = [1.0f32, 0.75, 0.5, 0.25];
        for (f, e) in expect.iter().enumerate() {
            assert!(
                close(dest[f * 2], *e) && close(dest[f * 2 + 1], *e),
                "frame {f}"
            );
        }
        // Whole frames only: a trailing partial frame is untouched.
        let mut dest = vec![1.0f32; 5];
        mix_ramp_into(&mut dest, &[0.0; 5], 1.0, 1.0, 2, linear_gains);
        assert_eq!(dest, [0.0, 0.0, 0.0, 0.0, 1.0]);
        mix_ramp_into(&mut dest, &[0.0; 5], 0.0, 1.0, 0, linear_gains);
    }

    #[test]
    fn crossfade_normal_length_track_is_eligible() {
        // 3 minute track at 44.1kHz stereo, 5s crossfade window: comfortably
        // longer than both `CROSSFADE_MIN_TOTAL_SECS` and the fade window.
        let samples_per_second = 44100u64 * 2;
        let total_samples = 180 * samples_per_second;
        let cf_window = 5 * samples_per_second;
        assert!(can_cross_fade_song(
            total_samples,
            cf_window,
            samples_per_second
        ));
    }

    #[test]
    fn crossfade_too_short_track_is_not_eligible() {
        // A 3s track can't fit a 5s crossfade window, and is also below
        // mpd's 20s `MIN_TOTAL_TIME` floor either way — mirrors
        // `CrossFadeSettings::CanCrossFadeSong` (src/player/CrossFade.cxx).
        let samples_per_second = 44100u64 * 2;
        let total_samples = 3 * samples_per_second;
        let cf_window = 5 * samples_per_second;
        assert!(!can_cross_fade_song(
            total_samples,
            cf_window,
            samples_per_second
        ));
    }

    #[test]
    fn crossfade_track_above_min_time_but_shorter_than_window_is_not_eligible() {
        // 15s track (over no minimum by itself) with a 20s crossfade window:
        // the window would cover the entire song, which mpd also refuses
        // (`duration < total_time` must hold strictly).
        let samples_per_second = 44100u64 * 2;
        let total_samples = 25 * samples_per_second;
        let cf_window = 25 * samples_per_second;
        assert!(!can_cross_fade_song(
            total_samples,
            cf_window,
            samples_per_second
        ));
    }
}
