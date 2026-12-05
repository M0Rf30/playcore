// SPDX-License-Identifier: MIT OR Apache-2.0

//! DSD helpers: the DoP (DSD over PCM) encoder and the DSD-to-PCM rate selection.
//!
//! # DoP
//!
//! Packs DSD data into 24-bit PCM frames for transmission over standard PCM audio interfaces.
//! The DAC recognizes the DoP markers and extracts the original DSD stream.
//!
//! DoP Format:
//! - DSD64 (2.8224 MHz) → 176.4 kHz PCM (2.8224 / 16 = 176.4)
//! - DSD128 (5.6448 MHz) → 352.8 kHz PCM (5.6448 / 16 = 352.8)
//! - DSD256 (11.2896 MHz) → 705.6 kHz PCM (11.2896 / 16 = 705.6)
//! - DSD512 (22.5792 MHz) → 1411.2 kHz PCM (22.5792 / 16 = 1411.2)
//!
//! The DoP framing itself is rate-independent (16 DSD bits per 24-bit PCM
//! frame), so any DSD rate that is an integer multiple of the DSD64 base
//! rate is accepted here; mpd's `src/pcm/Dop.cxx` imposes no upper cap
//! either and lets the output device decide what it can open. A device
//! that cannot open the resulting PCM rate fails cleanly when the DoP
//! output stream is started, and playback falls back to DSD->PCM
//! conversion (see the caller's DoP setup).
//!
//! Each PCM sample contains:
//! - Byte 0: Marker (0x05 or 0xFA alternating)
//! - Byte 1: 8 bits of DSD data
//! - Byte 2: 8 more bits of DSD data
//!
//! Reference: <https://dsd-guide.com/sites/default/files/white-papers/DoP_openStandard_1v1.pdf>

use crate::error::{Error, Result};
use symphonia::core::codecs::audio::{BitOrder, ChannelDataLayout};

pub(crate) const DOP_MARKER_1: u8 = 0x05;
pub(crate) const DOP_MARKER_2: u8 = 0xFA;

/// Base DSD sample rate (DSD64 = 44.1 kHz x 64). Every standard DSD rate
/// (DSD128, DSD256, DSD512, ...) is a power-of-two multiple of this.
const DSD64_RATE: u32 = 2_822_400;

/// Lookup table for bit reversal (LSB-first to MSB-first).
/// Generated at compile time. Each index maps to its bit-reversed value.
const BIT_REVERSE_TABLE: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut i = 0u16;
    while i < 256 {
        let mut result = 0u8;
        let mut b = i as u8;
        let mut bit = 0;
        while bit < 8 {
            result = (result << 1) | (b & 1);
            b >>= 1;
            bit += 1;
        }
        table[i as usize] = result;
        i += 1;
    }
    table
};

/// DoP idle payload byte: the DSD "silence" pattern `0x69`.
pub(crate) const DOP_IDLE_BYTE: u8 = 0x69;

/// The marker following `marker` in the alternating `0x05`/`0xFA` sequence.
#[inline]
pub(crate) fn next_dop_marker(marker: u8) -> u8 {
    if marker == DOP_MARKER_1 {
        DOP_MARKER_2
    } else {
        DOP_MARKER_1
    }
}

/// Pack one DoP word, left-aligned in 32 bits: `[marker][byte1][byte2][0x00]`.
#[inline]
pub(crate) fn dop_word(marker: u8, byte1: u8, byte2: u8) -> i32 {
    ((u32::from(marker) << 24) | (u32::from(byte1) << 16) | (u32::from(byte2) << 8)) as i32
}

/// Reverse the bits in a byte using lookup table.
/// Used when source DSD is LSB-first but DAC expects MSB-first in DoP.
#[inline]
fn reverse_bits(byte: u8) -> u8 {
    BIT_REVERSE_TABLE[byte as usize]
}

/// DoP encoder that converts DSD data to DoP-encoded PCM.
///
/// The encoder is stateful: the marker alternation and any bytes that do not
/// yet fill a whole DoP frame carry over between [`Self::encode`] calls, so
/// packets of any length can be fed back to back. Call [`Self::reset`] after a
/// seek or flush, when the next data is not contiguous with the previous.
pub struct DopEncoder {
    dsd_sample_rate: u32,
    channels: usize,
    marker_toggle: bool,
    channel_layout: ChannelDataLayout,
    bit_order: BitOrder,
    /// Interleaved: trailing bytes (fewer than one frame, `2 * channels`) of the
    /// previous call. Planar: at most one byte per channel, channel-major.
    carry: Vec<u8>,
}

impl DopEncoder {
    /// Create an encoder for `dsd_sample_rate` (Hz) and `channels` channels.
    ///
    /// Only the 44.1 kHz DSD family is accepted: the rate must be a
    /// power-of-two multiple of DSD64 (2.8224 MHz). The 48 kHz family
    /// (for example 3.072 MHz "DSD64 at 48k") is rejected, as is a channel
    /// count of zero.
    pub fn new(
        dsd_sample_rate: u32,
        channels: usize,
        channel_layout: ChannelDataLayout,
        bit_order: BitOrder,
    ) -> Result<Self> {
        // Validate DSD sample rate: must be a power-of-two multiple of
        // DSD64 (2.8224 MHz) — DSD128, DSD256, DSD512, etc. The DoP framing
        // (16 DSD bits per 24-bit PCM frame) is rate-independent, so unlike
        // a hand-picked list this accepts DSD256/DSD512 too; mpd's
        // `src/pcm/Dop.cxx` imposes no such cap either. The output device
        // gets the final say: opening the resulting PCM rate fails cleanly
        // (`DopOutput::new`) if the DAC can't do it, and the caller reverts
        // to DSD->PCM conversion (see the caller's DoP setup).
        let dsd_multiple = dsd_sample_rate / DSD64_RATE;
        if dsd_sample_rate == 0
            || !dsd_sample_rate.is_multiple_of(DSD64_RATE)
            || !dsd_multiple.is_power_of_two()
        {
            return Err(Error::other(format!(
                "Unsupported DSD sample rate: {dsd_sample_rate}"
            )));
        }
        if channels == 0 {
            return Err(Error::other("DoP encoder needs at least one channel"));
        }

        Ok(Self {
            dsd_sample_rate,
            channels,
            marker_toggle: false,
            channel_layout,
            bit_order,
            carry: Vec::with_capacity(channels * BYTES_PER_CHANNEL_FRAME),
        })
    }

    /// Get the PCM sample rate for DoP encoding
    pub fn pcm_sample_rate(&self) -> u32 {
        // Each PCM frame contains 16 DSD bits (2 bytes)
        self.dsd_sample_rate / 16
    }

    /// Restart the marker alternation (next frame carries `0x05`) and discard
    /// any carried-over partial frame. Call after a seek or flush.
    pub fn reset(&mut self) {
        self.marker_toggle = false;
        self.carry.clear();
    }

    #[inline]
    fn next_marker(&mut self) -> u8 {
        let marker = if self.marker_toggle {
            DOP_MARKER_2
        } else {
            DOP_MARKER_1
        };
        self.marker_toggle = !self.marker_toggle;
        marker
    }

    #[inline]
    fn pack(&self, marker: u8, byte1: u8, byte2: u8) -> i32 {
        // DSF data is LSB-first, DoP wants the oldest DSD bit in the MSB.
        if self.bit_order == BitOrder::LsbFirst {
            dop_word(marker, reverse_bits(byte1), reverse_bits(byte2))
        } else {
            dop_word(marker, byte1, byte2)
        }
    }

    /// Encode whole interleaved frames; `bytes.len()` is a multiple of
    /// `channels * 2`.
    fn push_interleaved(&mut self, bytes: &[u8], output: &mut Vec<i32>) {
        for frame in bytes.chunks_exact(self.channels * BYTES_PER_CHANNEL_FRAME) {
            let marker = self.next_marker();
            let (pairs, _) = frame.as_chunks::<BYTES_PER_CHANNEL_FRAME>();
            for &[byte1, byte2] in pairs {
                output.push(self.pack(marker, byte1, byte2));
            }
        }
    }

    /// Convert DSD samples to DoP-encoded PCM samples (24 bits left-aligned in an `i32`).
    ///
    /// Input: Raw DSD data (1 bit per sample, packed into bytes). `output` is
    /// cleared and refilled.
    ///
    /// Handles both planar and interleaved channel layouts, and both LSB-first
    /// and MSB-first bit orders.
    ///
    /// Packets may have any length: bytes that do not complete a DoP frame
    /// (`2 * channels` bytes interleaved, 2 bytes per channel planar) are held
    /// and prepended to the next call, so no DSD bits are lost between calls.
    /// A planar packet is `channels` equal-length planes, so its length must be
    /// a multiple of `channels`; any trailing `len % channels` bytes of a
    /// malformed packet are ignored.
    ///
    /// DoP PCM output (always interleaved):
    /// [L_marker_DSD0-15, R_marker_DSD0-15, ...] for each frame
    pub fn encode(&mut self, dsd_data: &[u8], output: &mut Vec<i32>) {
        output.clear();
        let channels = self.channels;
        let frame_bytes = channels * BYTES_PER_CHANNEL_FRAME;

        match self.channel_layout {
            ChannelDataLayout::Planar => {
                // Planar layout: all bytes for channel 0, then all for channel 1.
                // The carry holds at most one byte per channel, present for all
                // channels or none, so it behaves as one extra leading byte.
                let bytes_per_channel = dsd_data.len() / channels;
                let carried = usize::from(!self.carry.is_empty());
                let available = bytes_per_channel + carried;
                let num_frames = available / BYTES_PER_CHANNEL_FRAME;
                output.reserve(num_frames * channels);

                let byte_at = |carry: &[u8], ch: usize, i: usize| -> u8 {
                    if carried == 1 {
                        if i == 0 {
                            carry[ch]
                        } else {
                            dsd_data[ch * bytes_per_channel + i - 1]
                        }
                    } else {
                        dsd_data[ch * bytes_per_channel + i]
                    }
                };

                for frame_idx in 0..num_frames {
                    let marker = self.next_marker();
                    let base = frame_idx * BYTES_PER_CHANNEL_FRAME;
                    for ch in 0..channels {
                        let b1 = byte_at(&self.carry, ch, base);
                        let b2 = byte_at(&self.carry, ch, base + 1);
                        output.push(self.pack(marker, b1, b2));
                    }
                }

                let used = num_frames * BYTES_PER_CHANNEL_FRAME;
                if used < available {
                    // Exactly one byte per channel is left over (`available - used == 1`):
                    // the last byte of each plane. When nothing new arrived
                    // (`available == 1` with a carry) it already is the carry.
                    let last = available - 1;
                    if !(carried == 1 && last == 0) {
                        self.carry.clear();
                        for ch in 0..channels {
                            self.carry
                                .push(dsd_data[ch * bytes_per_channel + last - carried]);
                        }
                    }
                } else {
                    self.carry.clear();
                }
            }
            ChannelDataLayout::Interleaved => {
                // Interleaved layout: [L0, R0, L1, R1, L2, R2, ...]
                let mut carry = std::mem::take(&mut self.carry);
                let mut data = dsd_data;
                output.reserve((carry.len() + data.len()) / frame_bytes * channels);

                if !carry.is_empty() {
                    let take = (frame_bytes - carry.len()).min(data.len());
                    carry.extend_from_slice(&data[..take]);
                    data = &data[take..];
                    if carry.len() == frame_bytes {
                        self.push_interleaved(&carry, output);
                        carry.clear();
                    }
                }

                let whole = data.len() / frame_bytes * frame_bytes;
                self.push_interleaved(&data[..whole], output);
                carry.extend_from_slice(&data[whole..]);
                self.carry = carry;
            }
        }
    }

    /// Convert DoP words (24 bits left-aligned in an `i32`, as produced by
    /// [`Self::encode`]) to f32 in `[-1.0, 1.0)` for a float-only output API.
    ///
    /// Scales by 2^31. An `i32` whose low byte is zero converts to `f32`
    /// exactly (24-bit mantissa), so the marker and DSD bits survive the
    /// round trip `(f as f64 * 2^31) as i32`. The output API must neither
    /// resample, apply gain, nor dither these values.
    pub fn to_f32_samples(dop_i32: &[i32]) -> Vec<f32> {
        dop_i32
            .iter()
            .map(|&sample| (sample as f32) / 2_147_483_648.0)
            .collect()
    }
}

/// DSD bytes per channel in one DoP frame (16 DSD bits).
const BYTES_PER_CHANNEL_FRAME: usize = 2;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dop_encoder_dsd64() {
        // Test with MSB-first bit order (no reversal needed)
        let mut encoder =
            DopEncoder::new(2822400, 2, ChannelDataLayout::Planar, BitOrder::MsbFirst).unwrap();
        assert_eq!(encoder.pcm_sample_rate(), 176400);

        // Test data: 4 bytes planar format (all left, then all right)
        // Left channel: [0x12, 0x34]
        // Right channel: [0x56, 0x78]
        let dsd_data = vec![0x12, 0x34, 0x56, 0x78];
        let mut output = Vec::new();

        encoder.encode(&dsd_data, &mut output);

        // Should produce 2 samples: L and R for one frame
        assert_eq!(output.len(), 2);

        // First frame, left channel: [marker1][0x12][0x34][0x00] (left-aligned)
        assert_eq!(
            output[0],
            (DOP_MARKER_1 as i32) << 24 | 0x12 << 16 | 0x34 << 8
        );

        // First frame, right channel: [marker1][0x56][0x78][0x00] (left-aligned)
        assert_eq!(
            output[1],
            (DOP_MARKER_1 as i32) << 24 | 0x56 << 16 | 0x78 << 8
        );
    }

    #[test]
    fn test_marker_alternation() {
        // Test with MSB-first bit order
        let mut encoder =
            DopEncoder::new(2822400, 1, ChannelDataLayout::Planar, BitOrder::MsbFirst).unwrap();
        let dsd_data = vec![0xAA, 0xBB, 0xCC, 0xDD];
        let mut output = Vec::new();

        encoder.encode(&dsd_data, &mut output);

        // Extract markers from samples (now in MSB due to left-alignment)
        let marker1 = (output[0] >> 24) as u8;
        let marker2 = (output[1] >> 24) as u8;

        // Markers should alternate
        assert_eq!(marker1, DOP_MARKER_1);
        assert_eq!(marker2, DOP_MARKER_2);
    }

    #[test]
    fn test_encode_truncated_last_frame_no_panic() {
        // Interleaved, 2 channels: a full frame needs channels * 2 = 4 bytes.
        // 11 bytes is one byte short of 3 full frames (12 bytes).
        let mut encoder = DopEncoder::new(
            2822400,
            2,
            ChannelDataLayout::Interleaved,
            BitOrder::MsbFirst,
        )
        .unwrap();
        let dsd_data = vec![0u8; 11];
        let mut output = Vec::new();

        // Must not panic on the truncated trailing data.
        encoder.encode(&dsd_data, &mut output);

        // A naive `len / bytes_per_channel_per_frame` calculation (ignoring
        // channel count entirely) would predict 11 / 2 = 5 "frames"; only
        // whole multi-channel frames that fully fit are produced now, the
        // trailing 3 bytes are carried to the next call.
        let naive_frames = dsd_data.len() / 2;
        let produced_frames = output.len() / 2; // 2 channels per frame
        assert!(produced_frames < naive_frames);
        assert_eq!(produced_frames, 2); // floor(11 / (2 channels * 2 bytes)) == 2
    }

    #[test]
    fn dop_encoder_construction_succeeds_for_dsd64_dsd128_dsd256() {
        for (dsd_rate, expected_pcm_rate) in
            [(2822400, 176400), (5644800, 352800), (11289600, 705600)]
        {
            let encoder =
                DopEncoder::new(dsd_rate, 2, ChannelDataLayout::Planar, BitOrder::MsbFirst);
            assert!(
                encoder.is_ok(),
                "DSD rate {dsd_rate} Hz should build a DoP encoder"
            );
            assert_eq!(encoder.unwrap().pcm_sample_rate(), expected_pcm_rate);
        }
    }

    #[test]
    fn dop_encoder_construction_rejects_non_dsd_rate() {
        // 48000 Hz is ordinary PCM, not a power-of-two multiple of DSD64.
        let encoder = DopEncoder::new(48000, 2, ChannelDataLayout::Planar, BitOrder::MsbFirst);
        assert!(encoder.is_err());
    }

    #[test]
    fn dop_encoder_rejects_zero_channels() {
        for layout in [ChannelDataLayout::Planar, ChannelDataLayout::Interleaved] {
            assert!(DopEncoder::new(2822400, 0, layout, BitOrder::MsbFirst).is_err());
        }
    }

    #[test]
    fn dop_encoder_rejects_48k_family() {
        // 3.072 MHz is DSD64 at 48 kHz: documented as unsupported.
        assert!(
            DopEncoder::new(3_072_000, 2, ChannelDataLayout::Planar, BitOrder::MsbFirst).is_err()
        );
    }

    fn stream(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| (i as u8).wrapping_mul(37).wrapping_add(11))
            .collect()
    }

    /// Encoding a stream in arbitrarily split packets must equal encoding it
    /// in one go: no DSD bits dropped, markers alternate across calls.
    #[test]
    fn interleaved_split_packets_match_one_shot() {
        let data = stream(48); // 2 ch -> 12 frames
        let new = || {
            DopEncoder::new(
                2822400,
                2,
                ChannelDataLayout::Interleaved,
                BitOrder::LsbFirst,
            )
            .unwrap()
        };
        let mut whole = Vec::new();
        new().encode(&data, &mut whole);
        assert_eq!(whole.len(), 24);

        for split in [1, 3, 5, 7, 11, 13, 45] {
            let mut enc = new();
            let (mut got, mut tmp) = (Vec::new(), Vec::new());
            for part in [&data[..split], &data[split..split + 2], &data[split + 2..]] {
                enc.encode(part, &mut tmp);
                got.extend_from_slice(&tmp);
            }
            assert_eq!(got, whole, "split at {split}");
        }
        // Markers alternate once per frame across the whole stream.
        for (i, frame) in whole.chunks(2).enumerate() {
            let want = if i % 2 == 0 {
                DOP_MARKER_1
            } else {
                DOP_MARKER_2
            };
            assert_eq!((frame[0] >> 24) as u8, want);
            assert_eq!((frame[1] >> 24) as u8, want);
        }
    }

    #[test]
    fn planar_odd_packets_carry_bytes_per_channel() {
        // Two planar packets of 3 bytes per channel (stereo). Stream per
        // channel: 6 bytes -> 3 frames; equals one planar packet of 6 bytes/ch.
        let (l, r) = (stream(6), stream(12)[6..].to_vec());
        let planar = |l: &[u8], r: &[u8]| [l, r].concat();
        let new =
            || DopEncoder::new(2822400, 2, ChannelDataLayout::Planar, BitOrder::MsbFirst).unwrap();

        let mut whole = Vec::new();
        new().encode(&planar(&l, &r), &mut whole);
        assert_eq!(whole.len(), 6);

        let mut enc = new();
        let (mut a, mut b) = (Vec::new(), Vec::new());
        enc.encode(&planar(&l[..3], &r[..3]), &mut a);
        assert_eq!(a.len(), 2, "one frame; one byte per channel carried");
        enc.encode(&planar(&l[3..], &r[3..]), &mut b);
        assert_eq!(b.len(), 4);
        a.extend_from_slice(&b);
        assert_eq!(a, whole);

        // A packet too short to complete a frame yields nothing but is kept.
        let mut enc = new();
        let mut out = Vec::new();
        enc.encode(&planar(&l[..1], &r[..1]), &mut out);
        assert!(out.is_empty());
        enc.encode(&planar(&l[1..2], &r[1..2]), &mut out);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0], dop_word(DOP_MARKER_1, l[0], l[1]));
        assert_eq!(out[1], dop_word(DOP_MARKER_1, r[0], r[1]));
        // Single carried byte meets a single new byte per channel twice in a row.
        enc.encode(&planar(&l[2..3], &r[2..3]), &mut out);
        assert!(out.is_empty());
        enc.encode(&planar(&l[3..4], &r[3..4]), &mut out);
        assert_eq!(out[0], dop_word(DOP_MARKER_2, l[2], l[3]));
        assert_eq!(out[1], dop_word(DOP_MARKER_2, r[2], r[3]));
    }

    #[test]
    fn lsb_first_reverses_bits_msb_first_does_not() {
        let mut lsb = DopEncoder::new(
            2822400,
            1,
            ChannelDataLayout::Interleaved,
            BitOrder::LsbFirst,
        )
        .unwrap();
        let mut msb = DopEncoder::new(
            2822400,
            1,
            ChannelDataLayout::Interleaved,
            BitOrder::MsbFirst,
        )
        .unwrap();
        let (mut a, mut b) = (Vec::new(), Vec::new());
        lsb.encode(&[0x01, 0x80], &mut a);
        msb.encode(&[0x01, 0x80], &mut b);
        assert_eq!(a, [dop_word(DOP_MARKER_1, 0x80, 0x01)]);
        assert_eq!(b, [dop_word(DOP_MARKER_1, 0x01, 0x80)]);
    }

    #[test]
    fn reset_restarts_marker_and_drops_carry() {
        let mut enc = DopEncoder::new(
            2822400,
            1,
            ChannelDataLayout::Interleaved,
            BitOrder::MsbFirst,
        )
        .unwrap();
        let mut out = Vec::new();
        enc.encode(&[1, 2, 3], &mut out); // frame 1 (0x05) + 1 byte carried
        enc.encode(&[], &mut out);
        enc.reset();
        enc.encode(&[4, 5], &mut out);
        assert_eq!(out, [dop_word(DOP_MARKER_1, 4, 5)]);
    }

    #[test]
    fn to_f32_samples_is_full_scale_and_preserves_dop_bits() {
        let mut enc = DopEncoder::new(
            2822400,
            1,
            ChannelDataLayout::Interleaved,
            BitOrder::MsbFirst,
        )
        .unwrap();
        let mut words = Vec::new();
        enc.encode(
            &[0xFF, 0xFF, 0x00, 0x00, 0x12, 0x34, 0xAB, 0xCD],
            &mut words,
        );
        let floats = DopEncoder::to_f32_samples(&words);
        for (&w, &f) in words.iter().zip(&floats) {
            assert!((-1.0..1.0).contains(&f), "{f} out of range");
            assert_eq!(
                (f64::from(f) * 2_147_483_648.0) as i32,
                w,
                "bits must survive"
            );
        }
        // 0x05 marker: positive, ~0.04; 0xFA marker: negative.
        assert!(floats[0] > 0.0 && floats[0] < 0.1);
        assert!(floats[1] < 0.0);
    }
}

// ── DSD-to-PCM rate selection ────────────────────────────────────────────────

/// Valid DSD-to-PCM decode rates, ascending. DSD decimates cleanly only by an
/// integer power of two, so every target is 44.1 kHz-family.
pub const DSD_PCM_RATES: [u32; 4] = [44100, 88200, 176400, 352800];

/// Choose the DSD-to-PCM decode rate for a device running at `device_rate`.
///
/// Returns the SMALLEST DSD-family rate that both covers `device_rate` and is
/// reported as supported, falling back to the largest supported family rate and
/// finally to 88.2 kHz.
///
/// Decoding to the highest rate a device merely *advertises* is harmful:
/// systems like PipeWire advertise enormous ranges (up to ~768 kHz) but
/// resample internally, so an over-high PCM rate (a) gives a punishingly short
/// real-time callback period that underruns on scheduling jitter (audible
/// crackle), and (b) leaves DSD's ultrasonic shaped noise in the PCM, muddying
/// the sound. A moderate rate lets the decimation filter remove that noise and
/// keeps the buffer period comfortable.
pub fn select_dsd_pcm_rate(device_rate: u32, supports_rate: impl Fn(u32) -> bool) -> u32 {
    DSD_PCM_RATES
        .iter()
        .copied()
        .find(|&r| r >= device_rate && supports_rate(r))
        .or_else(|| {
            DSD_PCM_RATES
                .iter()
                .rev()
                .copied()
                .find(|&r| supports_rate(r))
        })
        .unwrap_or(88200)
}

/// The device rate the audio output should open at for a DSD-to-PCM stream
/// decoded at `decode_rate` on a device whose native rate is `device_rate`.
///
/// Returns `None` (open the stream at `decode_rate`, no resampling) when the
/// rates already match, or when `native_decode_ok` — the resolved output is an
/// explicitly-configured device that natively supports `decode_rate`, so it is
/// safe to play bit-perfect. Otherwise returns `Some(device_rate)` so the caller
/// resamples to the device's native rate itself, rather than letting a sound
/// server (e.g. PipeWire) resample a rate it merely advertises — which underruns
/// and leaves DSD ultrasonic noise in-band.
pub fn dsd_output_target_rate(
    decode_rate: u32,
    device_rate: u32,
    native_decode_ok: bool,
) -> Option<u32> {
    if native_decode_ok || decode_rate == device_rate {
        None
    } else {
        Some(device_rate)
    }
}

#[cfg(test)]
mod rate_tests {
    use super::*;

    #[test]
    fn pipewire_like_device_picks_moderate_rate_not_advertised_max() {
        // PipeWire advertises everything (huge range) and defaults to 48 kHz.
        // Must NOT pick 352.8 kHz; the smallest family rate covering 48 kHz
        // is 88.2 kHz.
        let rate = select_dsd_pcm_rate(48000, |_| true);
        assert_eq!(rate, 88200);
    }

    #[test]
    fn device_at_44100_picks_44100() {
        let rate = select_dsd_pcm_rate(44100, |_| true);
        assert_eq!(rate, 44100);
    }

    #[test]
    fn device_at_96000_picks_176400() {
        // 88.2 kHz does not cover 96 kHz; the smallest family rate >= 96 kHz is
        // 176.4 kHz.
        let rate = select_dsd_pcm_rate(96000, |_| true);
        assert_eq!(rate, 176400);
    }

    #[test]
    fn device_at_192000_picks_352800() {
        let rate = select_dsd_pcm_rate(192000, |_| true);
        assert_eq!(rate, 352800);
    }

    #[test]
    fn strict_48k_device_falls_back_to_largest_supported_family_rate() {
        // A device that only natively supports 44.1 kHz (e.g. some hw-locked
        // ALSA devices) while running at 48 kHz: no family rate >= 48 kHz is
        // supported, so fall back to the largest supported one (44.1 kHz). The
        // output layer then resamples 44.1 -> 48 kHz.
        let rate = select_dsd_pcm_rate(48000, |r| r == 44100);
        assert_eq!(rate, 44100);
    }

    #[test]
    fn no_support_info_falls_back_to_default() {
        let rate = select_dsd_pcm_rate(48000, |_| false);
        assert_eq!(rate, 88200);
    }

    // ── dsd_output_target_rate tests ─────────────────────────────────────────

    #[test]
    fn dsd_output_target_rate_default_device_resamples() {
        // System default (PipeWire, not bit-perfect): DSD decoded at 88200 Hz,
        // device natively 48000 Hz. the output must open at 48000 and resample
        // internally, not let PipeWire resample the advertised-but-non-native
        // 88200 Hz stream.
        assert_eq!(dsd_output_target_rate(88200, 48000, false), Some(48000));
    }

    #[test]
    fn dsd_output_target_rate_configured_dac_is_bit_perfect() {
        // Explicit DAC that natively supports 88200 Hz: open at the decode rate
        // (no override) so playback is bit-perfect, even though the device's
        // default rate is 48000 Hz.
        assert_eq!(dsd_output_target_rate(88200, 48000, true), None);
    }

    #[test]
    fn dsd_output_target_rate_same_returns_none() {
        // Device natively 44100 Hz, decode rate 44100 Hz: no extra resample needed.
        assert_eq!(dsd_output_target_rate(44100, 44100, false), None);
    }

    #[test]
    fn select_dsd_pcm_rate_unchanged_by_output_fix() {
        // Decode-rate selection is not affected by the output-rate fix.
        // A PipeWire-like device at 48000 Hz that advertises 88200 Hz support
        // should still decode to 88200 Hz; only the output stream opens at 48000.
        let rate = select_dsd_pcm_rate(48000, |r| r == 88200);
        assert_eq!(rate, 88200);
    }
}
