// SPDX-License-Identifier: MIT OR Apache-2.0

//! Pure-Rust DSP filters over interleaved `f32` samples.
//!
//! | Type          | Purpose                                    |
//! |---------------|--------------------------------------------|
//! | [`Normalize`] | AGC / volume normalization with limiter    |
//! | [`Equalizer`] | N-band peaking EQ (RBJ biquads) + preamp   |
//! | [`Route`]     | stereo→mono downmix, swap, channel remap   |
//!
//! All filters work in place and keep the channel count unchanged (so they can sit in front
//! of any output without renegotiating its format). Every filter is told the stream format
//! through [`AudioFilter::set_format`]; the equalizer recomputes its biquad coefficients
//! whenever the sample rate changes. Configuration parsing is the application's concern: the
//! constructors take plain values.

use crate::filter::AudioFilter;
use std::f64::consts::PI;

/// Linear amplitude factor of a gain in decibels.
#[must_use]
pub fn db_to_lin(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

// ── Biquad ───────────────────────────────────────────────────────────────────

/// Normalised biquad coefficients (`a0 == 1`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiquadCoeffs {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

impl BiquadCoeffs {
    /// Pass-through section.
    pub const IDENTITY: Self = Self {
        b0: 1.0,
        b1: 0.0,
        b2: 0.0,
        a1: 0.0,
        a2: 0.0,
    };

    /// RBJ "peaking EQ" section. A gain of (effectively) 0 dB yields
    /// [`Self::IDENTITY`] exactly. So do a band at or above Nyquist (it cannot
    /// act on this stream and is *not* moved down), a non-finite `freq` or
    /// `gain_db`, and a non-finite or non-positive `q`. `freq` is clamped to
    /// `1.0..=0.499 * sample_rate`.
    #[must_use]
    pub fn peaking(sample_rate: f64, freq: f64, gain_db: f64, q: f64) -> Self {
        if gain_db.abs() < 1e-9 {
            return Self::IDENTITY;
        }
        Self::peaking_unchecked(sample_rate, freq, gain_db, q)
    }

    /// Same as [`Self::peaking`] but always evaluates the cookbook formula
    /// (used to prove that a 0 dB band is mathematically an identity).
    #[must_use]
    pub fn peaking_unchecked(sample_rate: f64, freq: f64, gain_db: f64, q: f64) -> Self {
        if sample_rate < 100.0
            || q <= 0.0
            || !q.is_finite()
            || !freq.is_finite()
            || !gain_db.is_finite()
            || freq >= sample_rate * 0.5
        {
            return Self::IDENTITY;
        }
        let f = freq.clamp(1.0, sample_rate * 0.499);
        let a = 10f64.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * f / sample_rate;
        let alpha = w0.sin() / (2.0 * q);
        let cos_w0 = w0.cos();
        let a0 = 1.0 + alpha / a;
        let c = Self {
            b0: (1.0 + alpha * a) / a0,
            b1: (-2.0 * cos_w0) / a0,
            b2: (1.0 - alpha * a) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha / a) / a0,
        };
        // An absurd gain can overflow `10^(dB/40)`; never hand out NaN/inf.
        if [c.b0, c.b1, c.b2, c.a1, c.a2].iter().all(|v| v.is_finite()) {
            c
        } else {
            Self::IDENTITY
        }
    }

    /// Whether this section is the exact pass-through.
    #[must_use]
    pub fn is_identity(&self) -> bool {
        *self == Self::IDENTITY
    }

    /// Linear magnitude response at `freq` Hz for the given sample rate.
    #[must_use]
    pub fn magnitude_at(&self, sample_rate: f64, freq: f64) -> f64 {
        let w = 2.0 * PI * freq / sample_rate;
        let (s1, c1) = w.sin_cos();
        let (s2, c2) = (2.0 * w).sin_cos();
        let num_re = self.b0 + self.b1 * c1 + self.b2 * c2;
        let num_im = -(self.b1 * s1 + self.b2 * s2);
        let den_re = 1.0 + self.a1 * c1 + self.a2 * c2;
        let den_im = -(self.a1 * s1 + self.a2 * s2);
        (num_re.hypot(num_im)) / (den_re.hypot(den_im))
    }
}

/// Per-channel biquad memory (transposed direct form II).
#[derive(Debug, Clone, Copy, Default)]
pub struct BiquadState {
    z1: f64,
    z2: f64,
}

impl BiquadState {
    /// Run one sample through `c`.
    ///
    /// A non-finite result (from a NaN/Inf input or unstable coefficients)
    /// clears the state and yields `0.0`, so one bad sample cannot poison the
    /// filter forever.
    #[inline]
    pub fn process(&mut self, c: &BiquadCoeffs, x: f64) -> f64 {
        let y = c.b0 * x + self.z1;
        if !y.is_finite() {
            *self = Self::default();
            return 0.0;
        }
        self.z1 = c.b1 * x - c.a1 * y + self.z2;
        self.z2 = c.b2 * x - c.a2 * y;
        if !(self.z1.is_finite() && self.z2.is_finite()) {
            *self = Self::default();
            return y;
        }
        // Flush denormals so a long silence does not become expensive.
        if self.z1.abs() < 1e-30 {
            self.z1 = 0.0;
        }
        if self.z2.abs() < 1e-30 {
            self.z2 = 0.0;
        }
        y
    }
}

// ── Equalizer ────────────────────────────────────────────────────────────────

/// Upper bound on the number of bands of one equalizer; [`Equalizer::new`]
/// ignores any bands beyond it.
pub const MAX_EQ_BANDS: usize = 32;

/// One peaking band.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EqBand {
    /// Centre frequency in Hz.
    pub freq: f64,
    /// Boost (positive) or cut (negative) in dB.
    pub gain_db: f64,
    /// Quality factor (bandwidth); higher is narrower.
    pub q: f64,
}

/// N-band parametric equalizer built from cascaded peaking biquads, with a
/// leading preamp. Coefficients are recomputed on a sample-rate change.
///
/// Bands at or above Nyquist, and bands with non-finite parameters, are
/// disabled (identity) rather than moved. [`AudioFilter::set_format`]
/// allocates when the format changes, so call it from the control/decode
/// thread, not from the audio callback.
pub struct Equalizer {
    bands: Vec<EqBand>,
    preamp: f64,
    sample_rate: u32,
    channels: usize,
    coeffs: Vec<BiquadCoeffs>,
    /// `coeffs.len() * channels` states, band-major.
    state: Vec<BiquadState>,
}

impl Equalizer {
    /// At most [`MAX_EQ_BANDS`] bands are kept; a non-finite `preamp_db` is 0 dB.
    #[must_use]
    pub fn new(mut bands: Vec<EqBand>, preamp_db: f64, sample_rate: u32, channels: u8) -> Self {
        bands.truncate(MAX_EQ_BANDS);
        let preamp = db_to_lin(preamp_db);
        let mut eq = Self {
            bands,
            preamp: if preamp.is_finite() { preamp } else { 1.0 },
            sample_rate,
            channels: usize::from(channels),
            coeffs: Vec::new(),
            state: Vec::new(),
        };
        eq.recompute();
        eq
    }

    fn recompute(&mut self) {
        let sr = f64::from(self.sample_rate);
        self.coeffs = self
            .bands
            .iter()
            .map(|b| BiquadCoeffs::peaking(sr, b.freq, b.gain_db, b.q))
            .filter(|c| !c.is_identity())
            .collect();
        self.state = vec![BiquadState::default(); self.coeffs.len() * self.channels];
    }

    /// Number of active (non-identity) biquad sections.
    #[must_use]
    pub fn active_bands(&self) -> usize {
        self.coeffs.len()
    }
}

impl AudioFilter for Equalizer {
    fn name(&self) -> &str {
        "equalizer"
    }

    fn set_format(&mut self, sample_rate: u32, channels: u8) {
        let channels = usize::from(channels);
        if sample_rate != self.sample_rate || channels != self.channels {
            self.sample_rate = sample_rate;
            self.channels = channels;
            self.recompute();
        }
    }

    fn apply(&mut self, buf: &mut [f32]) {
        if self.channels == 0 {
            return;
        }
        if (self.preamp - 1.0).abs() > 1e-12 {
            let g = self.preamp as f32;
            for s in buf.iter_mut() {
                *s *= g;
            }
        }
        for (b, c) in self.coeffs.iter().enumerate() {
            let base = b * self.channels;
            for frame in buf.chunks_mut(self.channels) {
                for (ch, s) in frame.iter_mut().enumerate() {
                    *s = self.state[base + ch].process(c, f64::from(*s)) as f32;
                }
            }
        }
    }
}

// ── Normalize (AGC + limiter) ────────────────────────────────────────────────

/// Below this envelope (≈ -60 dBFS) the gain is held instead of chasing the
/// signal upwards, so silence / noise floors are not pumped up.
const SILENCE_ENVELOPE: f32 = 1e-3;
/// Floor of the AGC gain (≈ -40 dB).
const MIN_GAIN: f32 = 0.01;
/// Release time of the safety limiter.
const LIMITER_RELEASE_MS: f64 = 50.0;

/// Tunables of [`Normalize`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormalizeParams {
    /// Peak level the AGC steers towards, in dBFS.
    pub target_db: f64,
    /// Maximum amplification applied to quiet material, in dB.
    pub max_gain_db: f64,
    /// Time constant when the gain must fall (loud passage), in ms.
    pub attack_ms: f64,
    /// Time constant when the gain may rise (quiet passage), in ms.
    pub release_ms: f64,
    /// Time constant of the peak-hold window the level is measured over, in ms.
    pub window_ms: f64,
    /// Hard output ceiling enforced by the limiter, in dBFS.
    pub ceiling_db: f64,
}

impl Default for NormalizeParams {
    fn default() -> Self {
        Self {
            target_db: -3.0,
            max_gain_db: 30.0,
            attack_ms: 10.0,
            release_ms: 1500.0,
            window_ms: 400.0,
            ceiling_db: -0.3,
        }
    }
}

/// MPD-style automatic gain control (`normalize` filter): a smoothed gain
/// steers the recent peak level towards `target_db`, capped by `max_gain_db`;
/// an instantaneous-attack limiter guarantees the output never exceeds
/// `ceiling_db`.
pub struct Normalize {
    params: NormalizeParams,
    sample_rate: u32,
    channels: usize,
    target: f32,
    max_gain: f32,
    ceiling: f32,
    attack_coef: f32,
    release_coef: f32,
    env_decay: f32,
    limiter_release: f32,
    /// Decaying peak envelope of the input.
    env: f32,
    /// Smoothed AGC gain.
    gain: f32,
    /// Limiter gain (1.0 = not limiting).
    limiter: f32,
}

/// `db_to_lin` as `f32`, falling back to `default_db` when `db` is NaN or the
/// conversion over/underflows to a non-finite value.
fn lin_or_default(db: f64, default_db: f64) -> f32 {
    let v = db_to_lin(db) as f32;
    if v.is_finite() {
        v
    } else {
        db_to_lin(default_db) as f32
    }
}

/// One-pole smoothing coefficient for time constant `ms` at `sample_rate`.
fn smoothing_coef(ms: f64, sample_rate: u32) -> f32 {
    let samples = (ms * 0.001 * f64::from(sample_rate)).max(1.0);
    (1.0 - (-1.0 / samples).exp()) as f32
}

impl Normalize {
    #[must_use]
    pub fn new(params: NormalizeParams, sample_rate: u32, channels: u8) -> Self {
        let mut n = Self {
            params,
            sample_rate,
            channels: usize::from(channels),
            target: 0.0,
            max_gain: 1.0,
            ceiling: 1.0,
            attack_coef: 0.0,
            release_coef: 0.0,
            env_decay: 0.0,
            limiter_release: 0.0,
            env: 0.0,
            gain: 1.0,
            limiter: 1.0,
        };
        n.update_coefs();
        n
    }

    fn update_coefs(&mut self) {
        let p = &self.params;
        let defaults = NormalizeParams::default();
        self.target = lin_or_default(p.target_db, defaults.target_db);
        // `max_gain` must stay >= `MIN_GAIN` or `clamp` in `apply` would panic.
        self.max_gain = lin_or_default(p.max_gain_db, defaults.max_gain_db).max(MIN_GAIN);
        self.ceiling = lin_or_default(p.ceiling_db, defaults.ceiling_db);
        self.attack_coef = smoothing_coef(p.attack_ms, self.sample_rate);
        self.release_coef = smoothing_coef(p.release_ms, self.sample_rate);
        // The envelope decays by exp(-1/tau) per frame.
        self.env_decay = 1.0 - smoothing_coef(p.window_ms, self.sample_rate);
        self.limiter_release = smoothing_coef(LIMITER_RELEASE_MS, self.sample_rate);
    }

    /// Current AGC gain (linear), for diagnostics and tests.
    #[must_use]
    pub fn current_gain(&self) -> f32 {
        self.gain
    }
}

impl AudioFilter for Normalize {
    fn name(&self) -> &str {
        "normalize"
    }

    fn set_format(&mut self, sample_rate: u32, channels: u8) {
        self.channels = usize::from(channels);
        if sample_rate != self.sample_rate {
            self.sample_rate = sample_rate;
            self.update_coefs();
        }
    }

    fn apply(&mut self, buf: &mut [f32]) {
        if self.channels == 0 {
            return;
        }
        for frame in buf.chunks_mut(self.channels) {
            // A NaN/Inf sample would pin the envelope (and turn into NaN via
            // `inf * 0`): treat it as silence.
            let mut peak = 0.0f32;
            for s in frame.iter_mut() {
                if s.is_finite() {
                    peak = peak.max(s.abs());
                } else {
                    *s = 0.0;
                }
            }
            self.env = peak.max(self.env * self.env_decay);

            let desired = if self.env < SILENCE_ENVELOPE {
                self.gain
            } else {
                (self.target / self.env).clamp(MIN_GAIN, self.max_gain)
            };
            let coef = if desired < self.gain {
                self.attack_coef
            } else {
                self.release_coef
            };
            self.gain += (desired - self.gain) * coef;

            // Limiter: instant attack, smooth release; never exceeds ceiling.
            let out_peak = peak * self.gain;
            let need = if out_peak > self.ceiling {
                self.ceiling / out_peak
            } else {
                1.0
            };
            self.limiter = (self.limiter + (1.0 - self.limiter) * self.limiter_release).min(need);

            let g = self.gain * self.limiter;
            for s in frame.iter_mut() {
                *s *= g;
            }
        }
    }
}

// ── Route / channels ─────────────────────────────────────────────────────────

/// What a [`Route`] filter does to each frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RouteMode {
    /// Average all channels into every channel (stereo→mono downmix that
    /// keeps the channel count).
    Mono,
    /// Swap the two channels of a stereo stream.
    Swap,
    /// Copy the left (first) channel to every channel.
    Left,
    /// Copy the right (second) channel to every channel.
    Right,
    /// Output channel `i` takes input channel `map[i]`.
    Map(Vec<usize>),
}

/// Channel router. Stream layouts a mode does not apply to (e.g. `swap` on
/// a 6-channel stream, or a `map` of the wrong length) pass through unchanged.
///
/// [`AudioFilter::set_format`] allocates its scratch buffer when the channel
/// count changes, so call it from the control/decode thread, not from the
/// audio callback; `apply` never allocates.
pub struct Route {
    mode: RouteMode,
    channels: usize,
    scratch: Vec<f32>,
}

impl Route {
    #[must_use]
    pub fn new(mode: RouteMode, channels: u8) -> Self {
        let channels = usize::from(channels);
        Self {
            mode,
            channels,
            scratch: vec![0.0; channels],
        }
    }

    /// Whether the mode can act on the current channel count.
    #[must_use]
    pub fn is_effective(&self) -> bool {
        match &self.mode {
            RouteMode::Mono | RouteMode::Left | RouteMode::Right => self.channels >= 2,
            RouteMode::Swap => self.channels == 2,
            RouteMode::Map(m) => {
                m.len() == self.channels
                    && self.channels > 0
                    && m.iter().all(|&i| i < self.channels)
            }
        }
    }
}

impl AudioFilter for Route {
    fn name(&self) -> &str {
        "route"
    }

    fn set_format(&mut self, _sample_rate: u32, channels: u8) {
        let channels = usize::from(channels);
        if channels != self.channels {
            self.channels = channels;
            self.scratch = vec![0.0; channels];
        }
    }

    fn apply(&mut self, buf: &mut [f32]) {
        if !self.is_effective() {
            return;
        }
        let ch = self.channels;
        for frame in buf.chunks_mut(ch) {
            if frame.len() != ch {
                continue; // trailing partial frame
            }
            match &self.mode {
                RouteMode::Mono => {
                    let avg = frame.iter().sum::<f32>() / ch as f32;
                    frame.fill(avg);
                }
                RouteMode::Swap => frame.swap(0, 1),
                RouteMode::Left => {
                    let l = frame[0];
                    frame.fill(l);
                }
                RouteMode::Right => {
                    let r = frame[1];
                    frame.fill(r);
                }
                RouteMode::Map(map) => {
                    self.scratch.copy_from_slice(frame);
                    for (dst, &src) in frame.iter_mut().zip(map) {
                        *dst = self.scratch[src];
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(n: usize, freq: f64, sr: f64, amp: f32) -> Vec<f32> {
        (0..n)
            .map(|i| amp * (2.0 * PI * freq * i as f64 / sr).sin() as f32)
            .collect()
    }

    fn rms(x: &[f32]) -> f64 {
        (x.iter().map(|&s| f64::from(s).powi(2)).sum::<f64>() / x.len() as f64).sqrt()
    }

    #[test]
    fn biquad_zero_db_is_identity() {
        let input = sine(2048, 440.0, 44_100.0, 0.8);
        // Shortcut path.
        let c = BiquadCoeffs::peaking(44_100.0, 1000.0, 0.0, 1.0);
        assert!(c.is_identity());
        let mut st = BiquadState::default();
        for &x in &input {
            assert_eq!(st.process(&c, f64::from(x)) as f32, x);
        }
        // Full cookbook formula at 0 dB is also a pass-through.
        let c = BiquadCoeffs::peaking_unchecked(44_100.0, 1000.0, 0.0, 1.0);
        let mut st = BiquadState::default();
        for &x in &input {
            let y = st.process(&c, f64::from(x)) as f32;
            assert!((y - x).abs() < 1e-6, "{y} vs {x}");
        }
    }

    #[test]
    fn peaking_gain_at_centre_matches_setting() {
        let sr = 48_000.0;
        for gain in [-12.0, -3.0, 6.0, 12.0] {
            let c = BiquadCoeffs::peaking(sr, 1000.0, gain, 1.4);
            let at_centre = 20.0 * c.magnitude_at(sr, 1000.0).log10();
            assert!((at_centre - gain).abs() < 1e-6, "{at_centre} vs {gain}");
            // Far from the centre the band is (nearly) transparent.
            let far = 20.0 * c.magnitude_at(sr, 30.0).log10();
            assert!(far.abs() < 0.5, "{far}");
        }
    }

    #[test]
    fn equalizer_boosts_band_and_recomputes_on_rate_change() {
        let bands = vec![EqBand {
            freq: 1000.0,
            gain_db: 6.0,
            q: 1.0,
        }];
        let mut eq = Equalizer::new(bands, 0.0, 48_000, 1);
        let mut buf = sine(48_000, 1000.0, 48_000.0, 0.25);
        let before = rms(&buf[24_000..]);
        eq.apply(&mut buf);
        let ratio_db = 20.0 * (rms(&buf[24_000..]) / before).log10();
        assert!((ratio_db - 6.0).abs() < 0.2, "{ratio_db}");

        // Different sample rate: coefficients are recomputed and still
        // deliver +6 dB at 1 kHz.
        eq.set_format(96_000, 1);
        let mut buf = sine(96_000, 1000.0, 96_000.0, 0.25);
        let before = rms(&buf[48_000..]);
        eq.apply(&mut buf);
        let ratio_db = 20.0 * (rms(&buf[48_000..]) / before).log10();
        assert!((ratio_db - 6.0).abs() < 0.2, "{ratio_db}");
    }

    #[test]
    fn equalizer_flat_and_preamp() {
        let input = sine(512, 300.0, 44_100.0, 0.5);
        let mut flat = Equalizer::new(
            vec![EqBand {
                freq: 100.0,
                gain_db: 0.0,
                q: 1.0,
            }],
            0.0,
            44_100,
            2,
        );
        assert_eq!(flat.active_bands(), 0);
        let mut buf = input.clone();
        flat.apply(&mut buf);
        assert_eq!(buf, input);

        let mut pre = Equalizer::new(Vec::new(), -6.0, 44_100, 2);
        let mut buf = input.clone();
        pre.apply(&mut buf);
        let want = db_to_lin(-6.0) as f32;
        for (o, i) in buf.iter().zip(&input) {
            assert!((o - i * want).abs() < 1e-6);
        }
    }

    #[test]
    fn equalizer_channels_are_independent() {
        let bands = vec![EqBand {
            freq: 500.0,
            gain_db: 9.0,
            q: 0.7,
        }];
        let mut eq = Equalizer::new(bands, 0.0, 44_100, 2);
        let mono = sine(4096, 500.0, 44_100.0, 0.3);
        // Left carries the tone, right is silent.
        let mut buf: Vec<f32> = mono.iter().flat_map(|&s| [s, 0.0]).collect();
        eq.apply(&mut buf);
        assert!(buf.iter().skip(1).step_by(2).all(|&s| s == 0.0));
        assert!(buf.iter().step_by(2).any(|&s| s.abs() > 0.3));
    }

    #[test]
    fn normalize_converges_to_target() {
        let sr = 8000u32;
        let params = NormalizeParams {
            target_db: -6.0,
            release_ms: 200.0,
            ..NormalizeParams::default()
        };
        let mut n = Normalize::new(params, sr, 1);
        let tone = sine(sr as usize / 2, 200.0, f64::from(sr), 0.1);
        let mut last = Vec::new();
        for _ in 0..10 {
            let mut chunk = tone.clone();
            n.apply(&mut chunk);
            last = chunk;
        }
        let peak = last.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        let target = db_to_lin(-6.0) as f32;
        assert!(
            (peak - target).abs() / target < 0.05,
            "peak {peak} target {target}"
        );
        assert!(n.current_gain() > 4.0);
    }

    #[test]
    fn normalize_attenuates_loud_input() {
        let sr = 8000u32;
        let params = NormalizeParams {
            target_db: -6.0,
            ..NormalizeParams::default()
        };
        let mut n = Normalize::new(params, sr, 1);
        let tone = sine(sr as usize, 200.0, f64::from(sr), 1.0);
        let mut last = Vec::new();
        for _ in 0..4 {
            let mut chunk = tone.clone();
            n.apply(&mut chunk);
            last = chunk;
        }
        let peak = last.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        assert!(peak < 0.55 && peak > 0.45, "{peak}");
    }

    #[test]
    fn normalize_limiter_never_exceeds_ceiling() {
        let sr = 8000u32;
        let params = NormalizeParams {
            target_db: 0.0,
            ceiling_db: -6.0,
            attack_ms: 500.0, // sluggish AGC: the limiter must do the work
            ..NormalizeParams::default()
        };
        let ceiling = db_to_lin(-6.0) as f32;
        let mut n = Normalize::new(params, sr, 2);
        let mut buf: Vec<f32> = sine(sr as usize, 150.0, f64::from(sr), 0.95)
            .iter()
            .flat_map(|&s| [s, -s])
            .collect();
        n.apply(&mut buf);
        let peak = buf.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        assert!(peak <= ceiling * 1.0001, "{peak} > {ceiling}");
    }

    #[test]
    fn normalize_holds_gain_on_silence() {
        let mut n = Normalize::new(NormalizeParams::default(), 44_100, 2);
        let mut buf = vec![0.0f32; 4096];
        n.apply(&mut buf);
        assert!(buf.iter().all(|&s| s == 0.0));
        assert_eq!(n.current_gain(), 1.0);
    }

    #[test]
    fn route_mono_downmix_math() {
        let mut r = Route::new(RouteMode::Mono, 2);
        let mut buf = [1.0, 0.0, 0.5, -0.5, -1.0, -1.0];
        r.apply(&mut buf);
        assert_eq!(buf, [0.5, 0.5, 0.0, 0.0, -1.0, -1.0]);
    }

    #[test]
    fn route_swap_left_right_and_map() {
        let mut buf = [1.0, 2.0, 3.0, 4.0];
        Route::new(RouteMode::Swap, 2).apply(&mut buf);
        assert_eq!(buf, [2.0, 1.0, 4.0, 3.0]);

        let mut buf = [1.0, 2.0, 3.0, 4.0];
        Route::new(RouteMode::Left, 2).apply(&mut buf);
        assert_eq!(buf, [1.0, 1.0, 3.0, 3.0]);

        let mut buf = [1.0, 2.0, 3.0, 4.0];
        Route::new(RouteMode::Right, 2).apply(&mut buf);
        assert_eq!(buf, [2.0, 2.0, 4.0, 4.0]);

        // 3 channels: rotate (out0 <- in2, out1 <- in0, out2 <- in1).
        let mut buf = [10.0, 20.0, 30.0];
        Route::new(RouteMode::Map(vec![2, 0, 1]), 3).apply(&mut buf);
        assert_eq!(buf, [30.0, 10.0, 20.0]);
    }

    #[test]
    fn route_ineffective_layouts_pass_through() {
        let src = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut buf = src;
        Route::new(RouteMode::Swap, 6).apply(&mut buf);
        assert_eq!(buf, src);
        let mut buf = src;
        Route::new(RouteMode::Mono, 1).apply(&mut buf);
        assert_eq!(buf, src);
        let mut buf = src;
        Route::new(RouteMode::Map(vec![0, 1]), 6).apply(&mut buf);
        assert_eq!(buf, src);
        let mut buf = src;
        Route::new(RouteMode::Map(vec![0, 9]), 2).apply(&mut buf);
        assert_eq!(buf, src);
    }

    #[test]
    fn route_set_format_adapts_channel_count() {
        let mut r = Route::new(RouteMode::Swap, 6);
        r.set_format(44_100, 2);
        let mut buf = [1.0, 2.0];
        r.apply(&mut buf);
        assert_eq!(buf, [2.0, 1.0]);
    }

    #[test]
    fn band_at_or_above_nyquist_is_disabled_not_moved() {
        // 16 kHz is above Nyquist at 22.05 kHz and 32 kHz.
        for sr in [22_050u32, 32_000] {
            let c = BiquadCoeffs::peaking(f64::from(sr), 16_000.0, 12.0, 1.0);
            assert!(c.is_identity(), "{sr}");
            let eq = Equalizer::new(
                vec![EqBand {
                    freq: 16_000.0,
                    gain_db: 12.0,
                    q: 1.0,
                }],
                0.0,
                sr,
                2,
            );
            assert_eq!(eq.active_bands(), 0, "{sr}");
        }
        // Below Nyquist it is still active, and a rate change drops it again.
        let mut eq = Equalizer::new(
            vec![EqBand {
                freq: 16_000.0,
                gain_db: 12.0,
                q: 1.0,
            }],
            0.0,
            48_000,
            2,
        );
        assert_eq!(eq.active_bands(), 1);
        eq.set_format(32_000, 2);
        assert_eq!(eq.active_bands(), 0);
    }

    #[test]
    fn equalizer_enforces_max_bands() {
        let bands = (0..MAX_EQ_BANDS + 10)
            .map(|i| EqBand {
                freq: 100.0 + 50.0 * i as f64,
                gain_db: 3.0,
                q: 1.0,
            })
            .collect();
        let eq = Equalizer::new(bands, 0.0, 48_000, 2);
        assert_eq!(eq.active_bands(), MAX_EQ_BANDS);
    }

    #[test]
    fn non_finite_band_params_are_identity() {
        for (f, g, q) in [
            (f64::NAN, 6.0, 1.0),
            (1000.0, f64::NAN, 1.0),
            (1000.0, f64::INFINITY, 1.0),
            (1000.0, 6.0, f64::NAN),
            (f64::INFINITY, 6.0, 1.0),
            (1000.0, 1e9, 1.0), // 10^(dB/40) overflows
        ] {
            assert!(
                BiquadCoeffs::peaking(48_000.0, f, g, q).is_identity(),
                "{f} {g} {q}"
            );
        }
        let eq = Equalizer::new(Vec::new(), f64::NAN, 48_000, 1);
        let mut buf = [0.5f32; 4];
        let mut eq = eq;
        eq.apply(&mut buf);
        assert_eq!(buf, [0.5; 4]);
    }

    #[test]
    fn equalizer_recovers_from_non_finite_input() {
        let mut eq = Equalizer::new(
            vec![EqBand {
                freq: 1000.0,
                gain_db: 6.0,
                q: 1.0,
            }],
            0.0,
            48_000,
            1,
        );
        let mut bad = vec![0.1f32, f32::NAN, f32::INFINITY, 0.1];
        eq.apply(&mut bad);
        assert!(bad.iter().all(|s| s.is_finite()), "{bad:?}");
        let mut good = sine(4800, 1000.0, 48_000.0, 0.25);
        eq.apply(&mut good);
        assert!(good.iter().all(|s| s.is_finite()));
        assert!(rms(&good[2400..]) > 0.1, "filter still alive");
    }

    #[test]
    fn equalizer_channel_count_change_resets_state() {
        let mut eq = Equalizer::new(
            vec![EqBand {
                freq: 500.0,
                gain_db: 9.0,
                q: 0.7,
            }],
            0.0,
            44_100,
            2,
        );
        let mut buf = vec![0.3f32; 64];
        eq.apply(&mut buf);
        eq.set_format(44_100, 6);
        let mut buf6 = vec![0.0f32; 6 * 16];
        eq.apply(&mut buf6);
        assert!(buf6.iter().all(|&s| s == 0.0), "stale state leaked");
        // Odd-length buffer (trailing partial frame) must not panic.
        let mut odd = vec![0.1f32; 6 * 4 + 4];
        eq.apply(&mut odd);
    }

    #[test]
    fn normalize_small_or_nan_max_gain_does_not_panic() {
        for max_gain_db in [-60.0, -1000.0, f64::NAN, f64::NEG_INFINITY] {
            let params = NormalizeParams {
                max_gain_db,
                ..NormalizeParams::default()
            };
            let mut n = Normalize::new(params, 8000, 1);
            let mut buf = sine(2000, 200.0, 8000.0, 0.5);
            n.apply(&mut buf);
            assert!(buf.iter().all(|s| s.is_finite()), "{max_gain_db}");
        }
        let params = NormalizeParams {
            target_db: f64::NAN,
            ceiling_db: f64::NAN,
            ..NormalizeParams::default()
        };
        let mut n = Normalize::new(params, 8000, 1);
        let mut buf = sine(2000, 200.0, 8000.0, 0.5);
        n.apply(&mut buf);
        assert!(buf.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn normalize_survives_non_finite_input_and_format_change() {
        let sr = 8000u32;
        let ceiling = db_to_lin(NormalizeParams::default().ceiling_db) as f32;
        let mut n = Normalize::new(NormalizeParams::default(), sr, 2);
        let mut buf = vec![
            0.5f32,
            f32::NAN,
            f32::INFINITY,
            -0.5,
            0.2,
            f32::NEG_INFINITY,
        ];
        n.apply(&mut buf);
        assert!(buf.iter().all(|s| s.is_finite()), "{buf:?}");
        // The envelope is not pinned: normal audio still gets sensible gain.
        let mut tone: Vec<f32> = sine(sr as usize * 2, 200.0, f64::from(sr), 0.5)
            .iter()
            .flat_map(|&s| [s, s])
            .collect();
        n.apply(&mut tone);
        let peak = tone[tone.len() / 2..]
            .iter()
            .fold(0.0f32, |m, s| m.max(s.abs()));
        assert!(peak > 0.1 && peak <= ceiling * 1.0001, "{peak}");

        // Rate and channel count change mid-stream.
        n.set_format(48_000, 6);
        let mut buf6 = vec![0.3f32; 6 * 100 + 2];
        n.apply(&mut buf6);
        assert!(
            buf6.iter()
                .all(|s| s.is_finite() && s.abs() <= ceiling * 1.0001)
        );
    }
}
