// SPDX-License-Identifier: MIT OR Apache-2.0

//! Symphonia-backed audio decoder: probing, track selection, sample-accurate seeking, chained
//! Ogg handling, gapless trimming, HE-AAC output-format priming and raw/converted DSD.

use crate::error::{Error, Result};
use crate::format::{local_file_format_options, probe};
use crate::source::{ReadSeekSource, StreamSource};
use std::io::{Read, Seek};
use std::path::Path;
use symphonia::core::audio::GenericAudioBufferRef;
use symphonia::core::codecs::CodecParameters;
use symphonia::core::codecs::audio::well_known::CODEC_ID_AAC;
use symphonia::core::codecs::audio::{
    AudioCodecId, AudioCodecParameters, AudioDecoder, AudioDecoderOptions, BitOrder,
    ChannelDataLayout,
};
use symphonia::core::errors::{Error as SymphoniaError, SeekErrorKind};
use symphonia::core::formats::well_known::FORMAT_ID_OGG;
use symphonia::core::formats::{
    FormatId, FormatOptions, FormatReader, MediaInfo, SeekMode, SeekTo, SeekedTo, TrackType,
};
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::meta::MetadataOptions;
use symphonia::core::packet::Packet;
use symphonia::core::units::{Duration, Time, TimeBase, Timestamp};
// DSD codec type (from Symphonia with DSD support)
use symphonia::default::codecs::DsdDecoder;
use symphonia::default::formats::CODEC_TYPE_DSD;

pub use symphonia::core::formats::probe::Hint;

/// PCM stream format reported by a decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioFormat {
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Channel count.
    pub channels: u8,
    /// Nominal bit depth. Symphonia decodes to `f32`; 16 is reported for MPD compatibility.
    pub bits_per_sample: u8,
}

/// How a [`SymphoniaDecoder`] is opened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecoderOptions {
    /// Trim the encoder delay / padding frames the demuxer flags on each packet
    /// (`trim_start` / `trim_end`), so the decoded buffers contain exactly the track's frames.
    /// Seek accounting follows the setting. Default: `true`.
    pub gapless: bool,
}

impl Default for DecoderOptions {
    fn default() -> Self {
        Self { gapless: true }
    }
}

/// Symphonia decoder options for the gapless setting: on, the decoder trims the delay/padding
/// the demuxer flags on each packet; off, the decoded audio is left untrimmed.
fn decoder_options(gapless: bool) -> AudioDecoderOptions {
    AudioDecoderOptions::default().gapless(gapless)
}

/// Supplies the current ICY "now playing" title of a remote stream.
type TitleSource = Box<dyn Fn() -> Option<String> + Send>;

/// Symphonia-based audio decoder
pub struct SymphoniaDecoder {
    reader: Box<dyn FormatReader>,
    decoder: PacketDecoder,
    track_id: u32,
    codec_id: AudioCodecId,
    sample_rate: u32,
    channels: Option<u8>,
    total_duration: Option<f64>,
    sample_buf: Vec<f32>,
    sample_pos: usize,
    current_bitrate: Option<u32>,
    time_base: Option<TimeBase>,
    channel_data_layout: Option<ChannelDataLayout>,
    bit_order: Option<BitOrder>,
    /// Requested output rate of the active DSD-to-PCM conversion; `None` while the DSD stream
    /// is passed through raw. This is the rate asked for, not the one the decoder settled on
    /// (see `sample_rate`).
    pcm_output_rate: Option<u32>,
    /// ICY "now playing" title source when decoding a remote stream.
    stream_title: Option<TitleSource>,
    /// Whether the decoder trims encoder delay/padding (`packet.trim_start`/`trim_end`).
    gapless: bool,
    /// Set by a `seek` to (or past) the end of the stream: `read` /
    /// `read_dsd_raw` then report end-of-stream, whatever position the
    /// demuxer was left at. Cleared by the next seek.
    ended: bool,
    /// Pending sample-accurate seek: after a seek the demuxer lands at or before the
    /// requested position (e.g. a packet boundary, or a seek pre-roll in Matroska), and
    /// decoded frames before the requested timestamp are discarded.
    seek_skip: Option<SeekSkip>,
    /// Bumped every time the output format (sample rate / channel count) changes mid-stream.
    format_generation: u64,
    /// The demuxer asked for a reset while `read` already held samples of the old format:
    /// those are returned first and the reset is carried out by the next call.
    pending_reset: bool,
    /// The decoder started producing another format while `read` already held samples of the
    /// old one; applied (and `format_generation` bumped) by the next call.
    pending_format: Option<(u32, u8)>,
    /// Number of demuxer resets handled so far (detects a rebuild during a failed seek).
    reset_epoch: u32,
    /// The demuxer reported `UnexpectedEof` as the end of the stream.
    truncated: bool,
    /// Where the last successful seek actually landed, in seconds.
    landed_position: Option<f64>,
    /// Timestamp of the next frame a DSD-to-PCM decoder emits while a seek skip is pending.
    /// The decimator holds its output back by the filter delay (compensated by dropping the
    /// first frames after a reset), so a packet's frames do not start at its `pts` but follow
    /// on from the previous packet's: they are counted from the position the seek landed on.
    dsd_cursor: Timestamp,
    /// The DSD-to-PCM decoder already output the frames its filters held back.
    tail_flushed: bool,
}

/// The packet decoder. DSD-to-PCM is kept concrete: at the end of the stream the decimator
/// still holds the last frames, which only [`DsdDecoder::flush`] releases.
enum PacketDecoder {
    Generic(Box<dyn AudioDecoder>),
    DsdPcm(Box<DsdDecoder>),
}

impl PacketDecoder {
    fn new(
        params: &AudioCodecParameters,
        gapless: bool,
        dsd_pcm: bool,
    ) -> std::result::Result<Self, SymphoniaError> {
        let options = decoder_options(gapless);
        if dsd_pcm {
            return Ok(Self::DsdPcm(Box::new(DsdDecoder::try_new(
                params, &options,
            )?)));
        }
        symphonia::default::get_codecs()
            .make_audio_decoder(params, &options)
            .map(Self::Generic)
    }

    fn decode(
        &mut self,
        packet: &Packet,
    ) -> std::result::Result<GenericAudioBufferRef<'_>, SymphoniaError> {
        match self {
            Self::Generic(d) => d.decode(packet),
            Self::DsdPcm(d) => d.decode(packet),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Generic(d) => d.reset(),
            Self::DsdPcm(d) => d.reset(),
        }
    }

    fn sample_rate(&self) -> Option<u32> {
        match self {
            Self::Generic(d) => d.codec_params().sample_rate,
            Self::DsdPcm(d) => d.codec_params().sample_rate,
        }
    }
}

impl SymphoniaDecoder {
    /// Open a local file. A WavPack `.wv` picks up a sibling `.wvc` correction file (hybrid
    /// lossless).
    pub fn open(path: &Path, options: DecoderOptions) -> Result<Self> {
        let file = std::fs::File::open(path)
            .map_err(|e| Error::other(format!("Failed to open file: {e}")))?;
        let mut hint = Hint::new();
        if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
            hint.with_extension(ext);
        }
        let mss = MediaSourceStream::new(Box::new(file), Default::default());
        Self::from_media_source(mss, hint, local_file_format_options(path), options.gapless)
    }

    /// Open any Symphonia [`MediaSource`] (an HTTP reader, a live stream, an in-memory buffer).
    /// `hint` carries the extension / MIME type of the resource when known. Use
    /// [`ReadSeekSource`] or [`StreamSource`] to adapt plain readers.
    pub fn open_source(
        source: Box<dyn MediaSource>,
        hint: Hint,
        options: DecoderOptions,
    ) -> Result<Self> {
        let mss = MediaSourceStream::new(source, Default::default());
        Self::from_media_source(mss, hint, FormatOptions::default(), options.gapless)
    }

    /// Open a seekable `Read + Seek` reader of known (or unknown) length, with an optional file
    /// extension hint. Shorthand for [`Self::open_source`] with a [`ReadSeekSource`].
    pub fn open_reader<R>(
        reader: R,
        byte_len: Option<u64>,
        hint_extension: Option<&str>,
        options: DecoderOptions,
    ) -> Result<Self>
    where
        R: Read + Seek + Send + Sync + 'static,
    {
        let mut hint = Hint::new();
        if let Some(ext) = hint_extension {
            hint.with_extension(ext);
        }
        Self::open_source(
            Box::new(ReadSeekSource::new(reader, byte_len)),
            hint,
            options,
        )
    }

    /// Open a non-seekable live stream (internet radio). Shorthand for [`Self::open_source`]
    /// with a [`StreamSource`]; seeking such a decoder fails with "Not seekable".
    pub fn open_stream<R>(
        reader: R,
        hint_extension: Option<&str>,
        mime_type: Option<&str>,
        options: DecoderOptions,
    ) -> Result<Self>
    where
        R: Read + Send + Sync + 'static,
    {
        let mut hint = Hint::new();
        if let Some(ext) = hint_extension {
            hint.with_extension(ext);
        }
        if let Some(mime) = mime_type {
            hint.mime_type(mime);
        }
        Self::open_source(Box::new(StreamSource::new(reader)), hint, options)
    }

    /// Install the callback [`Self::stream_title`] reads (e.g. the ICY metadata handle of a
    /// remote stream).
    #[must_use]
    pub fn with_stream_title(
        mut self,
        title: impl Fn() -> Option<String> + Send + 'static,
    ) -> Self {
        self.stream_title = Some(Box::new(title));
        self
    }

    /// Shared probe + track-selection + decoder-construction logic.
    fn from_media_source(
        mss: MediaSourceStream<'static>,
        hint: Hint,
        format_opts: FormatOptions,
        gapless: bool,
    ) -> Result<Self> {
        // Probe the media source
        let reader = probe()
            .probe(&hint, mss, format_opts, MetadataOptions::default())
            .map_err(|e| Error::from_symphonia_context("Failed to probe format", e))?;

        // Find the default audio track
        let track = reader
            .default_track(TrackType::Audio)
            .ok_or_else(|| Error::other("No audio tracks found"))?;

        let track_id = track.id;
        let time_base = track.time_base;

        // Get the audio codec parameters.
        let audio = match track.codec_params.as_ref() {
            Some(CodecParameters::Audio(audio)) => audio,
            _ => return Err(Error::other("No audio codec parameters")),
        };

        // Store codec id for DSD detection.
        let codec_id = audio.codec;

        let sample_rate = audio
            .sample_rate
            .ok_or_else(|| Error::other("Sample rate not available"))?;

        // Channels might not be available until after decoding starts.
        let channels = audio.channels.as_ref().map(|ch| ch.count() as u8);

        // DSD metadata if available.
        let channel_data_layout = audio.channel_data_layout;
        let bit_order = audio.bit_order;

        // Calculate total duration. A chained Ogg stream reports the duration of the whole
        // chain at the media level; the track only describes the first link. Otherwise use the
        // track frame count and timebase.
        let total_duration = chain_duration_secs(reader.format_info().format, reader.media_info())
            .or_else(|| match (track.num_frames, time_base) {
                (Some(n_frames), Some(tb)) => tb
                    .calc_time(Timestamp::new(n_frames as i64))
                    .map(|t| t.as_secs_f64()),
                _ => None,
            });

        // Create decoder in pass-through mode (no PCM conversion).
        // PCM conversion can be enabled later if needed.
        let decoder = PacketDecoder::new(audio, gapless, false)
            .map_err(|e| Error::from_symphonia_context("Failed to create decoder", e))?;

        // The decoder may report a different output rate than the container (e.g. explicitly
        // signalled HE-AAC decodes at twice the AAC core rate the container declares). Raw DSD
        // keeps the DSD rate (DoP needs it).
        let sample_rate = if codec_id == CODEC_TYPE_DSD {
            sample_rate
        } else {
            decoder.sample_rate().unwrap_or(sample_rate)
        };

        let mut decoder = Self {
            reader,
            decoder,
            track_id,
            codec_id,
            sample_rate,
            channels,
            total_duration,
            sample_buf: Vec::new(),
            sample_pos: 0,
            current_bitrate: None,
            time_base,
            channel_data_layout,
            bit_order,
            pcm_output_rate: None,
            stream_title: None,
            gapless,
            ended: false,
            seek_skip: None,
            format_generation: 0,
            pending_reset: false,
            pending_format: None,
            reset_epoch: 0,
            truncated: false,
            landed_position: None,
            dsd_cursor: Timestamp::new(0),
            tail_flushed: false,
        };

        // Some containers don't declare the channel count in the codec
        // header; it is only known once the first packet is decoded. Resolve
        // it eagerly here rather than letting `format()`/`channels()` default
        // to stereo before the first real `read()` call (PLAY-05) — that
        // default would otherwise get latched into the device/output config
        // for the whole track. AAC is always primed: implicitly signalled
        // HE-AAC (SBR/PS found only in the bitstream, common in ADTS radio
        // streams) doubles the output rate and may turn a mono core into
        // stereo, which only the first decoded buffer reveals.
        if decoder.channels.is_none() || codec_id == CODEC_ID_AAC {
            decoder.prime_output_format()?;
        }

        Ok(decoder)
    }

    /// Decode packets until the first non-empty buffer (or the end of the stream), take the
    /// output channel count and sample rate from it, and buffer its audio (rather than
    /// discarding it) so the first real `read()` call still sees it.
    fn prime_output_format(&mut self) -> Result<()> {
        loop {
            let packet = match self.reader.next_packet() {
                Ok(Some(packet)) => packet,
                Ok(None) => return Ok(()), // EOS with no decodable audio.
                Err(SymphoniaError::ResetRequired) => {
                    self.reinit_checked()?;
                    continue;
                }
                Err(SymphoniaError::IoError(e))
                    if e.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    self.truncated = true;
                    return Ok(());
                }
                Err(e) => {
                    return Err(Error::from_symphonia_context("Failed to read packet", e));
                }
            };

            if packet.track_id != self.track_id {
                continue;
            }

            let raw_dsd = self.is_raw_dsd();
            let decoded = match self.decoder.decode(&packet) {
                Ok(decoded) => decoded,
                // Same policy as `read`: a corrupt packet costs only that packet.
                Err(SymphoniaError::DecodeError(_) | SymphoniaError::IoError(_)) => continue,
                Err(e) => {
                    return Err(Error::from_symphonia_context("Failed to decode packet", e));
                }
            };

            if decoded.frames() == 0 {
                continue;
            }

            self.channels = Some(decoded.spec().channels().count() as u8);
            // A pass-through DSD buffer's `AudioSpec` rate is `dsd_rate / 8` (one frame = one
            // byte per channel), but the decoder's rate must stay the DSD rate (DoP needs it).
            if !raw_dsd {
                self.sample_rate = decoded.spec().rate();
            }
            decoded.copy_to_vec_interleaved(&mut self.sample_buf);
            self.sample_pos = 0;
            return Ok(());
        }
    }

    /// The current ICY "now playing" title for a remote stream, if any has been received (see
    /// [`Self::with_stream_title`]). Returns `None` for local files or before the first
    /// metadata block arrives.
    #[must_use]
    pub fn stream_title(&self) -> Option<String> {
        self.stream_title.as_ref().and_then(|title| title())
    }

    /// Check if this is a DSD file
    pub fn is_dsd(&self) -> bool {
        self.codec_id == CODEC_TYPE_DSD
    }

    /// DSD that is passed through undecoded (the DoP path): [`Self::read_dsd_raw`] applies.
    fn is_raw_dsd(&self) -> bool {
        self.codec_id == CODEC_TYPE_DSD && self.pcm_output_rate.is_none()
    }

    /// Enable PCM conversion for DSD (can be called multiple times with different rates).
    ///
    /// Switching decoders discards any audio buffered by the previous one, so call this before
    /// reading. Repeating the call with the already requested `output_rate` is a no-op even if
    /// the decoder settled on a different actual rate ([`Self::sample_rate`]). Afterwards
    /// [`Self::read_dsd_raw`] is refused.
    pub fn enable_pcm_conversion(&mut self, output_rate: u32) -> Result<()> {
        if self.codec_id != CODEC_TYPE_DSD {
            return Ok(()); // Not DSD, nothing to do
        }

        // If already enabled at the same requested rate, nothing to do (keeps the decimator's
        // filter state).
        if self.pcm_output_rate == Some(output_rate) {
            return Ok(());
        }

        // Get the current track's audio codec parameters.
        let track = self
            .reader
            .tracks()
            .iter()
            .find(|t| t.id == self.track_id)
            .ok_or_else(|| Error::other("Track not found"))?;

        let audio = match track.codec_params.as_ref() {
            Some(CodecParameters::Audio(audio)) => audio,
            _ => return Err(Error::other("No audio codec parameters")),
        };
        let input_rate = audio
            .sample_rate
            .ok_or_else(|| Error::other("Sample rate not available"))?;
        let channels = audio.channels.as_ref().map(|c| c.count() as u8);

        // Clone params and add PCM conversion mode via extra_data
        let mut params_with_pcm = audio.clone();
        params_with_pcm.extra_data = Some(output_rate.to_le_bytes().to_vec().into_boxed_slice());

        log::info!(
            "enabling DSD-to-PCM conversion: {} Hz DSD -> {} Hz PCM",
            input_rate,
            output_rate
        );

        // Create new decoder with PCM conversion
        let decoder = PacketDecoder::new(&params_with_pcm, self.gapless, true)
            .map_err(|e| Error::from_symphonia_context("Failed to create PCM decoder", e))?;

        // Get actual output sample rate from decoder
        let actual_sample_rate = decoder
            .sample_rate()
            .ok_or_else(|| Error::other("Decoder sample rate not available"))?;

        // Replace the decoder; whatever the old one buffered or still owed a seek is stale.
        self.decoder = decoder;
        self.sample_rate = actual_sample_rate;
        if channels.is_some() {
            self.channels = channels;
        }
        self.pcm_output_rate = Some(output_rate);
        self.sample_buf.clear();
        self.sample_pos = 0;
        self.seek_skip = None;
        self.pending_format = None;
        self.tail_flushed = false;

        Ok(())
    }

    /// Bumped each time the output format (sample rate / channel count) changes mid-stream,
    /// e.g. at a link boundary of a chained Ogg stream or when an implicitly signalled HE-AAC
    /// stream starts decoding at twice its core rate.
    ///
    /// [`Self::read`] never mixes two formats in one call: it returns the old format's samples
    /// first, then reports the change by bumping this counter. After a call that left it
    /// different from its value before the call, every sample that call returned is in the new
    /// [`Self::format`]; a consumer that opened an output for the old format must reopen it.
    /// [`Self::read_dsd_raw`] hands out one packet per call, so the same rule holds there.
    #[must_use]
    pub fn format_generation(&self) -> u64 {
        self.format_generation
    }

    /// `true` once the demuxer ended the stream with `UnexpectedEof`: the source was cut off
    /// (a dropped download, a partly written file) instead of ending cleanly. [`Self::read`]
    /// still returns `Ok(0)` then, after delivering everything that was decodable. Cleared by
    /// a successful seek.
    #[must_use]
    pub fn truncated(&self) -> bool {
        self.truncated
    }

    /// Where the last successful seek actually landed, in seconds: the start of the demuxer's
    /// packet at or before the requested position (`None` before any seek, after a seek to the
    /// end of the stream, or when the track has no time base).
    ///
    /// PCM output starts exactly at the requested position regardless, because the frames in
    /// front of it are discarded. Raw DSD ([`Self::read_dsd_raw`]) is not decoded, so it starts
    /// at this packet boundary instead and can precede the request by up to one block.
    #[must_use]
    pub fn landed_position(&self) -> Option<f64> {
        self.landed_position
    }

    fn reinit_checked(&mut self) -> Result<()> {
        self.reinit_after_reset().map_err(|e| {
            Error::from_symphonia_context("Failed to reinitialise after stream change", e)
        })
    }

    /// Carry out a reset or format change `read` deferred to keep two formats out of one call.
    fn apply_pending(&mut self) -> Result<()> {
        if self.pending_reset {
            self.pending_reset = false;
            self.reinit_checked()?;
        }
        if let Some((rate, channels)) = self.pending_format.take() {
            self.set_output_format(rate, channels);
        }
        Ok(())
    }

    /// Adopt the output format of freshly decoded audio, bumping the generation on a change.
    fn set_output_format(&mut self, rate: u32, channels: u8) {
        let changed = rate != self.sample_rate || self.channels.is_some_and(|c| c != channels);
        if changed {
            log::warn!(
                "stream format changed mid-stream: {} Hz/{:?} ch -> {} Hz/{} ch",
                self.sample_rate,
                self.channels,
                rate,
                channels
            );
            self.format_generation += 1;
        }
        self.sample_rate = rate;
        self.channels = Some(channels);
    }

    /// The demuxer or decoder asked for a reset. With samples already in the caller's buffer
    /// the reset is deferred to the next call (`true`: stop reading now); otherwise it is done
    /// here (`false`: carry on).
    fn handle_reset(&mut self, samples_written: usize) -> Result<bool> {
        if samples_written > 0 {
            self.pending_reset = true;
            return Ok(true);
        }
        self.reinit_checked()?;
        Ok(false)
    }

    /// Fill `buffer` with interleaved `f32` samples and return how many were written.
    ///
    /// `Ok(0)` means the end of the stream (see [`Self::truncated`] for a cut-off one) unless
    /// `buffer` is empty, in which case nothing is read. A short read is not the end: a call
    /// also returns early at a mid-stream format change, see [`Self::format_generation`].
    pub fn read(&mut self, buffer: &mut [f32]) -> Result<usize> {
        if buffer.is_empty() || self.ended {
            return Ok(0);
        }
        self.apply_pending()?;
        let mut samples_written = 0;

        while samples_written < buffer.len() {
            // Drain any buffered interleaved samples first.
            if self.sample_pos < self.sample_buf.len() {
                let available = self.sample_buf.len() - self.sample_pos;
                let to_copy = (buffer.len() - samples_written).min(available);
                buffer[samples_written..samples_written + to_copy]
                    .copy_from_slice(&self.sample_buf[self.sample_pos..self.sample_pos + to_copy]);
                samples_written += to_copy;
                self.sample_pos += to_copy;
                if samples_written >= buffer.len() {
                    break;
                }
            }

            // Read the next packet.
            let packet = match self.reader.next_packet() {
                Ok(Some(packet)) => packet,
                Ok(None) => {
                    // End of stream; DSD-to-PCM first releases the frames its filters hold.
                    if self.flush_pcm_tail() {
                        continue;
                    }
                    break;
                }
                Err(SymphoniaError::ResetRequired) => {
                    // A new link of a chained stream (or a changed stream): the track list
                    // must be re-read and the decoder re-created.
                    if self.handle_reset(samples_written)? {
                        break;
                    }
                    continue;
                }
                Err(SymphoniaError::IoError(e))
                    if e.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    self.truncated = true;
                    break;
                }
                Err(e) => {
                    log::error!("failed to read packet: {}", e);
                    return Err(Error::from_symphonia_context("Failed to read packet", e));
                }
            };

            // Skip packets from other tracks.
            if packet.track_id != self.track_id {
                continue;
            }

            // Calculate instantaneous bitrate from the packet. Use the full block
            // duration (not the trimmed `dur`): a packet whose head/tail was trimmed
            // after a seek or at stream edges still carries all its bytes, so dividing
            // by the shortened duration would produce transient spikes.
            if let Some(tb) = self.time_base
                && let Some(time) = tb.calc_time(Timestamp::new(packet.block_dur().get() as i64))
            {
                let duration_secs = time.as_secs_f64();
                if duration_secs > 0.0 {
                    let bitrate_bps = (packet.data.len() as f64 * 8.0) / duration_secs;
                    self.current_bitrate = Some((bitrate_bps / 1000.0) as u32);
                }
            }

            // Decode the packet.
            let decoded = match self.decoder.decode(&packet) {
                Ok(decoded) => decoded,
                // A corrupt packet (`DecodeError`) or a transient I/O hiccup (`IoError`) costs
                // only that packet; keep decoding.
                Err(SymphoniaError::DecodeError(_) | SymphoniaError::IoError(_)) => continue,
                // The stream changed under the decoder: rebuild it, then carry on.
                Err(SymphoniaError::ResetRequired) => {
                    if self.handle_reset(samples_written)? {
                        break;
                    }
                    continue;
                }
                Err(e) => {
                    return Err(Error::from_symphonia_context("Failed to decode packet", e));
                }
            };

            // For DSD with PCM conversion, the decoder must return F32.
            if self.pcm_output_rate.is_some() && !matches!(decoded, GenericAudioBufferRef::F32(_)) {
                log::error!("DSD-to-PCM decoder returned a non-F32 buffer");
                return Err(Error::other(
                    "DSD decoder returned wrong sample format".to_owned(),
                ));
            }

            // Skip empty packets (can happen with metadata or padding).
            if decoded.frames() == 0 {
                continue;
            }

            // Copy decoded audio as interleaved f32 into the reusable buffer.
            let frames = decoded.frames();
            let rate = decoded.spec().rate();
            let channel_count = decoded.spec().channels().count();
            decoded.copy_to_vec_interleaved(&mut self.sample_buf);
            // After a seek, drop the frames in front of the requested position: the demuxer
            // only lands on a packet at or before it (Matroska MP3/AAC/Vorbis even start a
            // seek pre-roll earlier).
            let skip_frames = self.seek_skip_frames(Some(&packet), frames, rate);
            self.sample_pos = (skip_frames * channel_count).min(self.sample_buf.len());

            // The decoder's real output format can differ from what the container declared (the
            // channel count of some containers, implicitly signalled HE-AAC) or change at a
            // link boundary. Raw DSD keeps the DSD rate; its buffers carry `rate / 8`.
            if !self.is_raw_dsd() {
                let channels = channel_count as u8;
                match self.channels {
                    None if rate == self.sample_rate => self.channels = Some(channels),
                    known if known != Some(channels) || rate != self.sample_rate => {
                        if samples_written > 0 {
                            // Samples of the old format are already in the caller's buffer.
                            self.pending_format = Some((rate, channels));
                            break;
                        }
                        self.set_output_format(rate, channels);
                    }
                    _ => {}
                }
            }
        }

        Ok(samples_written)
    }

    /// Seek to `position` seconds. Seeking to (or past) the end of the stream succeeds and ends
    /// it: [`Self::read`] then returns 0.
    ///
    /// PCM output continues exactly at `position`; raw DSD continues at the demuxer's packet
    /// boundary, see [`Self::landed_position`]. A failed seek leaves the decoder as it was when
    /// the source refused it up front (not seekable); after any other failure the demuxer
    /// position is unknown, so buffered audio is dropped and decoding resumes from wherever the
    /// demuxer is.
    pub fn seek(&mut self, position: f64) -> Result<()> {
        if !position.is_finite() || position < 0.0 {
            return Err(Error::other("Invalid seek position"));
        }

        // A reset the previous `read` deferred must be carried out first: the demuxer already
        // sits in the new link.
        self.apply_pending()?;

        let Some(time) = Time::try_from_secs_f64(position) else {
            // Finite but beyond anything `Time` can express: past the end of any stream.
            self.finish_seek(None);
            return Ok(());
        };

        // A seek to (or past) the end of a stream of known length just ends
        // the song, like MPD (`Player::SeekDecoder` clamps to the song length
        // and the decoder then hits end-of-file). Demuxers disagree on what a
        // target at exactly the end is: isomp4, ape and dsf/dff refuse it as
        // out-of-range, flac runs into the end of the file while searching —
        // and either way the reader is left wherever it was. So on those
        // errors report end of stream from `read` ourselves instead of
        // failing the seek. `total_duration` is only an estimate, so a seek the
        // demuxer accepts is never second-guessed.
        let at_end = self.total_duration.is_some_and(|d| position >= d);

        // The demuxer may need a reset to complete the seek (a time seek into another link of
        // a chained Ogg stream): re-read the tracks, re-create the decoder, repeat the seek.
        let epoch = self.reset_epoch;
        let previous_skip = self.seek_skip.take();
        let seeked = match seek_with_resets(self, time, MAX_SEEK_RESETS) {
            Ok(seeked) => Some(seeked),
            Err(SymphoniaError::SeekError(SeekErrorKind::OutOfRange)) if at_end => None,
            Err(SymphoniaError::IoError(e))
                if at_end && e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                None
            }
            Err(e) => {
                if matches!(
                    e,
                    SymphoniaError::SeekError(
                        SeekErrorKind::Unseekable | SeekErrorKind::ForwardOnly
                    )
                ) && self.reset_epoch == epoch
                {
                    // Refused before the demuxer moved: playback continues undisturbed.
                    self.seek_skip = previous_skip;
                } else {
                    // The demuxer may have moved: buffered pre-seek audio no longer belongs to
                    // its position.
                    self.decoder.reset();
                    self.sample_buf.clear();
                    self.sample_pos = 0;
                    self.pending_format = None;
                }
                return Err(seek_error(e));
            }
        };

        self.finish_seek(seeked);
        Ok(())
    }

    /// Settle the decoder state after a completed seek; `None` means the seek went to the end
    /// of the stream without the demuxer moving there.
    fn finish_seek(&mut self, seeked: Option<SeekedTo>) {
        self.decoder.reset();
        self.sample_buf.clear();
        self.sample_pos = 0;
        self.pending_format = None;
        self.ended = seeked.is_none();
        self.truncated = false;
        self.tail_flushed = false;
        if let Some(s) = seeked {
            self.dsd_cursor = s.actual_ts;
        }

        self.landed_position = seeked.and_then(|s| {
            self.time_base?
                .calc_time(s.actual_ts)
                .map(|t| t.as_secs_f64())
        });
        // Raw (pass-through) DSD is not decoded here, so there is nothing to discard.
        let raw_dsd = self.is_raw_dsd();
        self.seek_skip = seeked.filter(|_| !raw_dsd).and_then(|s| {
            SeekSkip::new(s.required_ts, s.actual_ts, self.time_base, self.sample_rate)
        });
    }

    /// Number of leading frames of the just-decoded `packet` (`None`: the frames the DSD
    /// decimator flushed at the end of the stream) to discard to honour a pending
    /// sample-accurate seek, updating (and eventually clearing) the seek state.
    fn seek_skip_frames(&mut self, packet: Option<&Packet>, frames: usize, rate: u32) -> usize {
        let Some(tb) = self.time_base else {
            self.seek_skip = None;
            return 0;
        };
        let dsd_pcm = matches!(self.decoder, PacketDecoder::DsdPcm(_));
        let Some(skip) = self.seek_skip.as_mut() else {
            return 0;
        };
        let start = match packet {
            _ if dsd_pcm => self.dsd_cursor,
            Some(packet) => valid_start(packet.pts, packet.trim_start, self.gapless, tb, rate),
            None => {
                self.seek_skip = None;
                return 0;
            }
        };
        let (n, done) = skip.advance(start, frames, tb, rate);
        if done {
            self.seek_skip = None;
        } else if dsd_pcm {
            let ticks = Duration::new(frames_to_ticks(frames as u64, tb, rate));
            self.dsd_cursor = self.dsd_cursor.saturating_add(ticks);
        }
        n
    }

    /// At the end of a DSD-to-PCM stream, buffer the frames the decimator's delay held back so
    /// that the PCM is as long as the DSD. `true` if there are such frames.
    fn flush_pcm_tail(&mut self) -> bool {
        let PacketDecoder::DsdPcm(decoder) = &mut self.decoder else {
            return false;
        };
        if self.tail_flushed {
            return false;
        }
        self.tail_flushed = true;
        let Ok(Some(tail)) = decoder.flush() else {
            return false;
        };
        let frames = tail.frames();
        let rate = tail.spec().rate();
        let channels = tail.spec().channels().count();
        tail.copy_to_vec_interleaved(&mut self.sample_buf);
        let skip = self.seek_skip_frames(None, frames, rate);
        self.sample_pos = (skip * channels).min(self.sample_buf.len());
        true
    }

    /// Re-read the track list after the demuxer returned `ResetRequired` (a new link of a
    /// chained Ogg stream, ...) and re-create the decoder for the default audio track.
    fn reinit_after_reset(&mut self) -> std::result::Result<(), SymphoniaError> {
        let (track_id, time_base, audio) =
            {
                let track = self.reader.default_track(TrackType::Audio).ok_or(
                    SymphoniaError::Unsupported("no audio track after stream reset"),
                )?;
                let audio = match track.codec_params.as_ref() {
                    Some(CodecParameters::Audio(audio)) => audio.clone(),
                    _ => {
                        return Err(SymphoniaError::Unsupported(
                            "no audio codec parameters after stream reset",
                        ));
                    }
                };
                (track.id, track.time_base, audio)
            };

        let is_dsd = audio.codec == CODEC_TYPE_DSD;
        let pcm_rate = self.pcm_output_rate.filter(|_| is_dsd);
        let mut params = audio.clone();
        if let Some(rate) = pcm_rate {
            // Keep converting at the rate that was asked for (not the one the decoder settled on).
            params.extra_data = Some(rate.to_le_bytes().to_vec().into_boxed_slice());
        }
        let decoder = PacketDecoder::new(&params, self.gapless, pcm_rate.is_some())?;

        // Pass-through DSD keeps the container (DSD) rate, which DoP needs.
        let new_rate = if pcm_rate.is_none() && is_dsd {
            audio.sample_rate.unwrap_or(self.sample_rate)
        } else {
            decoder
                .sample_rate()
                .or(audio.sample_rate)
                .unwrap_or(self.sample_rate)
        };
        // A link that does not declare its channel count keeps the previous one until the first
        // decoded buffer tells (see `read`).
        let new_channels = audio
            .channels
            .as_ref()
            .map(|c| c.count() as u8)
            .or(self.channels);
        if new_rate != self.sample_rate || new_channels != self.channels {
            // The output was opened for the previous link's format; consumers learn of the
            // change through `format_generation`.
            log::warn!(
                "stream format changed mid-stream: {} Hz/{:?} ch -> {} Hz/{:?} ch",
                self.sample_rate,
                self.channels,
                new_rate,
                new_channels
            );
            self.format_generation += 1;
        }

        self.decoder = decoder;
        self.track_id = track_id;
        self.time_base = time_base;
        self.codec_id = audio.codec;
        self.sample_rate = new_rate;
        self.channels = new_channels;
        self.channel_data_layout = audio.channel_data_layout;
        self.bit_order = audio.bit_order;
        self.pcm_output_rate = pcm_rate;
        self.sample_buf.clear();
        self.sample_pos = 0;
        self.seek_skip = None;
        self.pending_format = None;
        self.tail_flushed = false;
        self.current_bitrate = None;
        self.reset_epoch = self.reset_epoch.wrapping_add(1);
        Ok(())
    }

    pub fn format(&self) -> AudioFormat {
        AudioFormat {
            sample_rate: self.sample_rate,
            channels: self.channels.unwrap_or(2), // Default to stereo if not yet known
            bits_per_sample: 16,
        }
    }

    pub fn duration(&self) -> Option<f64> {
        self.total_duration
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn channels(&self) -> u8 {
        self.channels.unwrap_or(2) // Default to stereo if not yet known
    }

    /// Get the current instantaneous bitrate in kbps (for VBR files this changes during playback)
    pub fn current_bitrate(&self) -> Option<u32> {
        self.current_bitrate
    }

    /// Get channel data layout (planar vs interleaved) for DSD files
    pub fn channel_data_layout(&self) -> Option<ChannelDataLayout> {
        self.channel_data_layout
    }

    /// Get bit order (LSB-first vs MSB-first) for DSD files
    pub fn bit_order(&self) -> Option<BitOrder> {
        self.bit_order
    }

    /// Read raw DSD data (for DoP encoding): the next packet's bytes, without conversion;
    /// `Ok(0)` is the end of the stream (see [`Self::truncated`]).
    ///
    /// Only valid for a DSD stream that is passed through, i.e. [`Self::is_dsd`] and
    /// [`Self::enable_pcm_conversion`] not called; anything else is an error, since the bytes
    /// would be encoded packets or not match [`Self::sample_rate`]. After a seek the first
    /// packet starts at [`Self::landed_position`], which can precede the requested position.
    pub fn read_dsd_raw(&mut self, buffer: &mut Vec<u8>) -> Result<usize> {
        buffer.clear();
        if !self.is_raw_dsd() {
            return Err(Error::other(
                "read_dsd_raw requires a raw DSD stream (not DSD, or PCM conversion enabled)",
            ));
        }
        if self.ended {
            return Ok(0);
        }
        self.apply_pending()?;

        let packet = next_dsd_packet(
            self,
            |d| d.track_id,
            |d| match d.reader.next_packet() {
                Ok(Some(packet)) => Ok(DsdPacketEvent::Packet {
                    track_id: packet.track_id,
                    packet,
                }),
                Ok(None) => Ok(DsdPacketEvent::End),
                Err(SymphoniaError::IoError(e))
                    if e.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    d.truncated = true;
                    Ok(DsdPacketEvent::End)
                }
                Err(SymphoniaError::ResetRequired) => Ok(DsdPacketEvent::Reset),
                Err(e) => Err(Error::from_symphonia_context(
                    "Failed to read DSD packet",
                    e,
                )),
            },
            Self::reinit_checked,
        )?;

        let Some(packet) = packet else {
            return Ok(0);
        };

        // For DSD, the packet buffer contains raw DSD data.
        // Copy it directly without decoding.
        buffer.extend_from_slice(&packet.data);

        Ok(buffer.len())
    }
}

/// Upper bound on back-to-back demuxer resets while looking for the next DSD packet; a reader
/// that keeps asking for resets is broken.
const MAX_CONSECUTIVE_DSD_RESETS: usize = 1024;

enum DsdPacketEvent<T> {
    Packet { track_id: u32, packet: T },
    Reset,
    End,
}

/// Pull the next packet of the current DSD track, handling resets via `reset` (which may
/// change the track id, hence it is re-read from `state` for every packet). Iterative, so a
/// long run of foreign-track packets cannot overflow the stack.
fn next_dsd_packet<S, T>(
    state: &mut S,
    track_id: impl Fn(&S) -> u32,
    mut next_event: impl FnMut(&mut S) -> Result<DsdPacketEvent<T>>,
    mut reset: impl FnMut(&mut S) -> Result<()>,
) -> Result<Option<T>> {
    let mut consecutive_resets = 0;

    loop {
        match next_event(state)? {
            DsdPacketEvent::Packet {
                track_id: packet_track_id,
                packet,
            } => {
                consecutive_resets = 0;
                if packet_track_id == track_id(state) {
                    return Ok(Some(packet));
                }
            }
            DsdPacketEvent::Reset => {
                consecutive_resets += 1;
                if consecutive_resets > MAX_CONSECUTIVE_DSD_RESETS {
                    return Err(Error::other("Too many consecutive DSD decoder resets"));
                }
                reset(state)?;
            }
            DsdPacketEvent::End => return Ok(None),
        }
    }
}

/// How often a seek is repeated after the demuxer returned `ResetRequired` (a time seek that
/// crosses into another link of a chained Ogg stream switches links and asks for a reset; the
/// repeated seek then completes inside the new link). One reset is the normal case; the
/// second retry is slack. A reader still asking for resets after that is broken.
pub const MAX_SEEK_RESETS: u32 = 2;

/// Something that can seek and be rebuilt after a reset (the decoder; a mock in tests).
pub trait ResettableSeek {
    /// Seek to `time` on the current default audio track.
    fn try_seek(&mut self, time: Time) -> std::result::Result<SeekedTo, SymphoniaError>;
    /// Re-read the tracks and re-create the decoder after `ResetRequired`.
    fn rebuild_after_reset(&mut self) -> std::result::Result<(), SymphoniaError>;
}

impl ResettableSeek for SymphoniaDecoder {
    fn try_seek(&mut self, time: Time) -> std::result::Result<SeekedTo, SymphoniaError> {
        // The track id is read on every attempt: it changes when the reset switched links.
        self.reader.seek(
            SeekMode::Accurate,
            SeekTo::Time {
                time,
                track_id: Some(self.track_id),
            },
        )
    }

    fn rebuild_after_reset(&mut self) -> std::result::Result<(), SymphoniaError> {
        self.reinit_after_reset()
    }
}

/// Seek, and on `ResetRequired` rebuild and repeat the same seek, at most `max_resets` times.
/// Any other outcome (success or error) is returned as is.
pub fn seek_with_resets<T: ResettableSeek + ?Sized>(
    target: &mut T,
    time: Time,
    max_resets: u32,
) -> std::result::Result<SeekedTo, SymphoniaError> {
    let mut resets = 0;
    loop {
        match target.try_seek(time) {
            Err(SymphoniaError::ResetRequired) if resets < max_resets => {
                resets += 1;
                target.rebuild_after_reset()?;
            }
            other => return other,
        }
    }
}

/// Duration in seconds of a whole chained Ogg stream, if the reader describes one.
///
/// symphonia's Ogg reader locates the links of a seekable chained stream up front and then
/// publishes the chain-level duration (sum of all links) in `MediaInfo` with a nanosecond
/// timebase, while `Track` only describes the current link. For anything else (including a
/// single-link Ogg stream, whose media info just mirrors the track) this returns `None` so the
/// per-track duration is used.
#[must_use]
pub fn chain_duration_secs(format: FormatId, media_info: &MediaInfo) -> Option<f64> {
    if format != FORMAT_ID_OGG {
        return None;
    }
    let tb = media_info.time_base?;
    if tb.numer.get() != 1 || tb.denom.get() != 1_000_000_000 {
        return None;
    }
    tb.calc_duration(media_info.duration?)
        .map(|t| t.as_secs_f64())
}

/// Convert a span of `ticks` of timebase `tb` into frames at `rate` Hz (rounded to nearest).
pub(crate) fn ticks_to_frames(ticks: u64, tb: TimeBase, rate: u32) -> u64 {
    let denom = u128::from(tb.denom.get());
    let num = u128::from(ticks) * u128::from(tb.numer.get()) * u128::from(rate);
    u64::try_from((num + denom / 2) / denom).unwrap_or(u64::MAX)
}

/// Convert `frames` at `rate` Hz into ticks of timebase `tb` (rounded to nearest).
pub(crate) fn frames_to_ticks(frames: u64, tb: TimeBase, rate: u32) -> u64 {
    let denom = u128::from(tb.numer.get()) * u128::from(rate);
    if denom == 0 {
        return frames;
    }
    let num = u128::from(frames) * u128::from(tb.denom.get());
    u64::try_from((num + denom / 2) / denom).unwrap_or(u64::MAX)
}

/// Timestamp of the first frame left in the decoded buffer of a packet.
///
/// `pts` is the start of the decoded block. With gapless on, the decoder has already removed the
/// `trim_start` frames (encoder delay / pre-roll flagged by the demuxer) from the buffer, so the
/// first frame left sits that many *output frames* after `pts`: the decoder counts them at its
/// output `rate`, which is not the time base rate for implicit HE-AAC (core-rate time base,
/// double-rate output). With gapless off nothing is trimmed and the buffer starts at `pts`.
pub(crate) fn valid_start(
    pts: Timestamp,
    trim_start: Duration,
    gapless: bool,
    tb: TimeBase,
    rate: u32,
) -> Timestamp {
    if gapless {
        pts.saturating_add(Duration::new(frames_to_ticks(trim_start.get(), tb, rate)))
    } else {
        pts
    }
}

/// Map a Symphonia seek failure to an [`Error`]; an unseekable source gets MPD's text
/// (`DecoderControl::Seek`: "Not seekable"), shown verbatim by clients, but keeps its
/// [`MediaErrorKind::Seek`](crate::error::MediaErrorKind::Seek) class like every other seek error.
fn seek_error(err: SymphoniaError) -> Error {
    if matches!(err, SymphoniaError::SeekError(SeekErrorKind::Unseekable)) {
        Error::from_symphonia_message(err, "Not seekable".to_owned())
    } else {
        Error::from_symphonia_context("Seek failed", err)
    }
}

/// Frames to drop after a seek so playback starts exactly at the requested timestamp.
///
/// `FormatReader::seek` only lands on a packet at or before the target (`actual_ts <=
/// required_ts`); Matroska MP3/AAC/Vorbis additionally start a 200 ms seek pre-roll earlier. The
/// decoder must decode from there (it needs the pre-roll to warm up) and the frames before
/// `required_ts` are discarded, rather than trusting `actual_ts`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeekSkip {
    /// The timestamp playback must start at, in the track timebase.
    required: Timestamp,
    /// Upper bound of frames to discard: the announced distance plus one second. Protects
    /// against a demuxer with unreliable packet timestamps eating the whole stream.
    budget: u64,
}

impl SeekSkip {
    /// `None` when nothing has to be discarded (landed exactly on, or after, the target).
    pub fn new(
        required: Timestamp,
        actual: Timestamp,
        tb: Option<TimeBase>,
        rate: u32,
    ) -> Option<Self> {
        let tb = tb?;
        let gap = required.duration_from(actual)?;
        if gap.is_zero() {
            return None;
        }
        let budget = ticks_to_frames(gap.get(), tb, rate).saturating_add(u64::from(rate));
        Some(Self { required, budget })
    }

    /// Account for one decoded buffer of `decoded_frames` frames whose first valid frame is at
    /// `valid_start`. Returns how many leading frames to discard and whether the target has
    /// been reached (so no more skipping is needed).
    pub fn advance(
        &mut self,
        valid_start: Timestamp,
        decoded_frames: usize,
        tb: TimeBase,
        rate: u32,
    ) -> (usize, bool) {
        let gap = match self.required.duration_from(valid_start) {
            Some(gap) if !gap.is_zero() => gap,
            // At or past the target.
            _ => return (0, true),
        };
        let gap_frames = ticks_to_frames(gap.get(), tb, rate);
        let skip = gap_frames.min(decoded_frames as u64).min(self.budget);
        self.budget -= skip;
        let reached = gap_frames <= decoded_frames as u64 || self.budget == 0;
        (skip as usize, reached)
    }
}

/// Object-safe wrapper trait for the ordinary PCM decode path. DSD-specific methods
/// (`is_dsd` / `enable_pcm_conversion` / `read_dsd_raw` / ...) are deliberately not part of this
/// trait, so DSD/DoP handling always goes through the concrete [`SymphoniaDecoder`] type.
pub trait Decoder: Send {
    /// Fill `buffer` with interleaved `f32` samples; returns the number written. 0 is the end
    /// of the stream, except for an empty `buffer` (nothing is read). A call may return fewer
    /// samples than asked for, e.g. at a mid-stream format change (see
    /// [`Self::format_generation`]).
    fn read(&mut self, buffer: &mut [f32]) -> Result<usize>;
    /// Seek to `position` seconds.
    fn seek(&mut self, position: f64) -> Result<()>;
    /// Current stream format.
    fn format(&self) -> AudioFormat;
    /// Total duration in seconds, if known.
    fn duration(&self) -> Option<f64>;
    /// Counter bumped whenever [`Self::format`] changes mid-stream. A `read` never mixes two
    /// formats: when the counter differs from its value before the call, everything that call
    /// returned is in the new format. The default (0) is for decoders whose format never
    /// changes.
    fn format_generation(&self) -> u64 {
        0
    }
    /// `true` once the source ended with an unexpected EOF (cut off) rather than cleanly. The
    /// default (`false`) is for decoders that cannot tell.
    fn truncated(&self) -> bool {
        false
    }
}

impl Decoder for SymphoniaDecoder {
    fn read(&mut self, buffer: &mut [f32]) -> Result<usize> {
        self.read(buffer)
    }
    fn seek(&mut self, position: f64) -> Result<()> {
        self.seek(position)
    }
    fn format(&self) -> AudioFormat {
        self.format()
    }
    fn duration(&self) -> Option<f64> {
        self.duration()
    }
    fn format_generation(&self) -> u64 {
        self.format_generation()
    }
    fn truncated(&self) -> bool {
        self.truncated()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// A 16-bit PCM WAV of `frames` stereo frames at 8 kHz; sample `i` of the left channel is
    /// `i % 1000` (so the position after a seek is recoverable), the right channel is `-left`.
    fn wav(frames: u32) -> Vec<u8> {
        let rate = 8000u32;
        let data_len = frames * 4;
        let mut v = Vec::new();
        v.extend_from_slice(b"RIFF");
        v.extend_from_slice(&(36 + data_len).to_le_bytes());
        v.extend_from_slice(b"WAVEfmt ");
        v.extend_from_slice(&16u32.to_le_bytes());
        v.extend_from_slice(&1u16.to_le_bytes());
        v.extend_from_slice(&2u16.to_le_bytes());
        v.extend_from_slice(&rate.to_le_bytes());
        v.extend_from_slice(&(rate * 4).to_le_bytes());
        v.extend_from_slice(&4u16.to_le_bytes());
        v.extend_from_slice(&16u16.to_le_bytes());
        v.extend_from_slice(b"data");
        v.extend_from_slice(&data_len.to_le_bytes());
        for i in 0..frames {
            let l = (i % 1000) as i16;
            v.extend_from_slice(&l.to_le_bytes());
            v.extend_from_slice(&(-l).to_le_bytes());
        }
        v
    }

    fn open_wav(frames: u32) -> SymphoniaDecoder {
        let mut hint = Hint::new();
        hint.with_extension("wav");
        let len = wav(frames);
        let n = len.len() as u64;
        SymphoniaDecoder::open_source(
            Box::new(ReadSeekSource::new(Cursor::new(len), Some(n))),
            hint,
            DecoderOptions::default(),
        )
        .unwrap()
    }

    fn read_all(decoder: &mut SymphoniaDecoder) -> Vec<f32> {
        let mut out = Vec::new();
        let mut buf = vec![0.0f32; 1024];
        loop {
            let n = decoder.read(&mut buf).unwrap();
            if n == 0 {
                return out;
            }
            out.extend_from_slice(&buf[..n]);
        }
    }

    #[test]
    fn wav_decodes_with_the_reported_format_and_duration() {
        let mut d = open_wav(8000);
        assert_eq!(
            d.format(),
            AudioFormat {
                sample_rate: 8000,
                channels: 2,
                bits_per_sample: 16
            }
        );
        assert!((d.duration().unwrap() - 1.0).abs() < 1e-6);
        assert!(!d.is_dsd());
        assert!(d.stream_title().is_none());
        let samples = read_all(&mut d);
        assert_eq!(samples.len(), 16_000);
        // The left channel carries the ramp, the right its negation.
        assert!((samples[2 * 500] - 500.0 / 32768.0).abs() < 1e-6);
        assert!((samples[2 * 500 + 1] + 500.0 / 32768.0).abs() < 1e-6);
        // End of stream is sticky.
        let mut buf = [0.0f32; 16];
        assert_eq!(d.read(&mut buf).unwrap(), 0);
    }

    #[test]
    fn seek_is_sample_accurate() {
        let mut d = open_wav(8000);
        d.seek(0.5).unwrap();
        let samples = read_all(&mut d);
        assert_eq!(samples.len(), 2 * 4000);
        // Frame 4000 has left value 4000 % 1000 = 0, frame 4001 has 1.
        assert!(samples[0].abs() < 1e-6);
        assert!((samples[2] - 1.0 / 32768.0).abs() < 1e-6);
        // Seeking backwards works too.
        d.seek(0.0).unwrap();
        assert_eq!(read_all(&mut d).len(), 16_000);
    }

    #[test]
    fn seek_to_or_past_the_end_ends_the_stream_instead_of_failing() {
        let mut d = open_wav(8000);
        d.seek(1.0).unwrap();
        assert!(read_all(&mut d).is_empty());
        // A later seek revives the decoder.
        d.seek(0.75).unwrap();
        assert_eq!(read_all(&mut d).len(), 2 * 2000);
        d.seek(5.0).unwrap();
        assert!(read_all(&mut d).is_empty());
    }

    #[test]
    fn invalid_seek_positions_are_rejected() {
        let mut d = open_wav(800);
        assert_eq!(d.seek(-1.0).unwrap_err().message(), "Invalid seek position");
        assert_eq!(
            d.seek(f64::NAN).unwrap_err().message(),
            "Invalid seek position"
        );
    }

    #[test]
    fn live_stream_is_not_seekable() {
        let mut hint = Hint::new();
        hint.with_extension("wav");
        // Larger than the stream buffer, so a backward seek cannot be served from it.
        let frames = 200_000;
        let mut d = SymphoniaDecoder::open_source(
            Box::new(StreamSource::new(Cursor::new(wav(frames)))),
            hint,
            DecoderOptions::default(),
        )
        .unwrap();
        let mut buf = vec![0.0f32; 1024];
        for _ in 0..(frames as usize * 2 / 1024) {
            assert!(d.read(&mut buf).unwrap() > 0);
        }
        let err = d.seek(0.0).unwrap_err();
        assert_eq!(err.media_kind(), Some(crate::error::MediaErrorKind::Seek));
    }

    #[test]
    fn seek_the_demuxer_accepts_is_honoured_even_past_the_estimated_duration() {
        // `total_duration` is an estimate; here it undershoots the real 1 s.
        let mut d = open_wav(8000);
        d.total_duration = Some(0.25);
        d.seek(0.5).unwrap();
        assert_eq!(read_all(&mut d).len(), 2 * 4000);
        assert!(d.landed_position().is_some_and(|p| p <= 0.5 && p > 0.0));
    }

    #[test]
    fn seek_beyond_the_representable_range_ends_the_stream() {
        let mut d = open_wav(800);
        d.seek(1e30).unwrap();
        assert!(read_all(&mut d).is_empty());
        assert_eq!(d.landed_position(), None);
        assert_eq!(
            d.seek(f64::INFINITY).unwrap_err().message(),
            "Invalid seek position"
        );
        d.seek(0.0).unwrap();
        assert_eq!(read_all(&mut d).len(), 1600);
    }

    #[test]
    fn refused_seek_leaves_the_stream_undisturbed() {
        let frames = 4000u32;
        let open = || {
            let mut hint = Hint::new();
            hint.with_extension("wav");
            SymphoniaDecoder::open_source(
                Box::new(StreamSource::new(Cursor::new(wav(frames)))),
                hint,
                DecoderOptions::default(),
            )
            .unwrap()
        };
        let mut reference = open();
        let mut expected = vec![0.0f32; 600];
        assert_eq!(reference.read(&mut expected).unwrap(), 600);

        let mut d = open();
        let mut got = vec![0.0f32; 600];
        assert_eq!(d.read(&mut got[..300]).unwrap(), 300);
        let err = d.seek(0.0).unwrap_err();
        assert_eq!(err.media_kind(), Some(crate::error::MediaErrorKind::Seek));
        assert_eq!(d.read(&mut got[300..]).unwrap(), 300);
        assert_eq!(got, expected);
    }

    #[test]
    fn unseekable_source_error_keeps_the_seek_kind_and_mpd_text() {
        let err = seek_error(SymphoniaError::SeekError(SeekErrorKind::Unseekable));
        assert_eq!(err.message(), "Not seekable");
        assert_eq!(err.media_kind(), Some(crate::error::MediaErrorKind::Seek));
        assert!(std::error::Error::source(&err).is_some());
        let other = seek_error(SymphoniaError::SeekError(SeekErrorKind::OutOfRange));
        assert!(other.message().starts_with("Seek failed"));
        assert_eq!(other.media_kind(), Some(crate::error::MediaErrorKind::Seek));
    }

    #[test]
    fn an_empty_buffer_reads_nothing_and_does_not_end_the_stream() {
        let mut d = open_wav(800);
        assert_eq!(d.read(&mut []).unwrap(), 0);
        assert_eq!(read_all(&mut d).len(), 1600);
    }

    #[test]
    fn raw_dsd_reads_are_refused_for_non_dsd_streams() {
        let mut d = open_wav(800);
        let mut raw = vec![1u8];
        let err = d.read_dsd_raw(&mut raw).unwrap_err();
        assert!(err.message().starts_with("read_dsd_raw requires"));
        assert!(raw.is_empty());
        // Not DSD: enabling conversion is a no-op.
        d.enable_pcm_conversion(44_100).unwrap();
        assert_eq!(d.sample_rate(), 8000);
    }

    /// `frames` ADTS frames (AAC-LC, 44.1 kHz, stereo) of `len` bytes with an all-zero payload.
    fn adts(frames: usize, len: usize) -> Vec<u8> {
        let mut v = Vec::new();
        for _ in 0..frames {
            v.extend_from_slice(&[
                0xFF,
                0xF1,
                0x50,
                0x80 | (len >> 11) as u8 & 3,
                (len >> 3) as u8,
                ((len & 7) << 5) as u8 | 0x1F,
                0xFC,
            ]);
            v.resize(v.len() + len - 7, 0);
        }
        v
    }

    #[test]
    fn a_source_cut_mid_frame_is_reported_as_truncated() {
        let open = |cut: usize| {
            let mut bytes = adts(8, 200);
            bytes.truncate(cut);
            let mut d = SymphoniaDecoder::open_stream(
                Cursor::new(bytes),
                Some("aac"),
                None,
                DecoderOptions::default(),
            )
            .unwrap();
            read_all(&mut d);
            d
        };
        // Ends on a frame boundary: a clean end. Mid-frame: the source was cut off.
        assert!(!open(1000).truncated());
        let d = open(1111);
        assert!(d.truncated());
        assert!(Decoder::truncated(&d));
    }

    #[test]
    fn a_format_change_is_signalled_and_never_mixed_into_one_read() {
        let mut d = open_wav(8000);
        let mut small = [0.0f32; 10];
        assert_eq!(d.read(&mut small).unwrap(), 10);
        assert_eq!(d.format_generation(), 0);
        // Pretend the output was opened for another rate: the decoder's real format (8 kHz) is
        // then a change that shows up when the next packet is decoded.
        d.sample_rate = 1234;
        let mut big = vec![0.0f32; 20_000];
        // Only the rest of the already decoded packet (1152 stereo frames - 5 frames).
        assert_eq!(d.read(&mut big).unwrap(), 2 * 1152 - 10);
        assert_eq!(d.format_generation(), 0);
        assert_eq!(d.format().sample_rate, 1234);
        // The next call announces the change and returns only new-format samples.
        let n = d.read(&mut big).unwrap();
        assert!(n > 0);
        assert_eq!(d.format_generation(), 1);
        assert_eq!(d.format().sample_rate, 8000);
        assert_eq!(Decoder::format_generation(&d), 1);
    }

    #[test]
    fn an_immediate_format_change_bumps_the_generation_in_the_same_call() {
        let mut d = open_wav(800);
        d.channels = Some(1);
        let mut buf = vec![0.0f32; 64];
        assert_eq!(d.read(&mut buf).unwrap(), 64);
        assert_eq!(d.format_generation(), 1);
        assert_eq!(d.channels(), 2);
    }

    #[test]
    fn open_reader_without_a_length_and_open_stream_decode_end_to_end() {
        let mut d = SymphoniaDecoder::open_reader(
            Cursor::new(wav(1600)),
            None,
            Some("wav"),
            DecoderOptions::default(),
        )
        .unwrap();
        assert!((d.duration().unwrap() - 0.2).abs() < 1e-6);
        d.seek(0.1).unwrap();
        assert_eq!(read_all(&mut d).len(), 2 * 800);

        let mut s = SymphoniaDecoder::open_stream(
            Cursor::new(wav(1600)),
            Some("wav"),
            None,
            DecoderOptions::default(),
        )
        .unwrap();
        assert_eq!(read_all(&mut s).len(), 2 * 1600);
        assert!(!s.truncated());
    }

    #[test]
    fn trimmed_frames_are_counted_at_the_output_rate() {
        let same = tb(44_100);
        assert_eq!(frames_to_ticks(1105, same, 44_100), 1105);
        // Implicit HE-AAC: 22.05 kHz time base, 44.1 kHz output; 2048 trimmed output frames
        // span 1024 ticks.
        let core = tb(22_050);
        assert_eq!(frames_to_ticks(2048, core, 44_100), 1024);
        let pts = Timestamp::new(100);
        let trim = Duration::new(2048);
        assert_eq!(
            valid_start(pts, trim, true, core, 44_100),
            Timestamp::new(1124)
        );
        assert_eq!(
            valid_start(pts, trim, true, same, 44_100),
            Timestamp::new(2148)
        );
        // Gapless off: nothing was trimmed.
        assert_eq!(valid_start(pts, trim, false, core, 44_100), pts);
    }

    fn tb(denom: u32) -> TimeBase {
        TimeBase::try_new(1, denom).unwrap()
    }

    #[test]
    fn stream_title_comes_from_the_installed_callback() {
        let d = open_wav(80).with_stream_title(|| Some("Artist - Song".to_owned()));
        assert_eq!(d.stream_title().as_deref(), Some("Artist - Song"));
    }

    #[test]
    fn garbage_fails_to_probe_with_a_media_error() {
        let junk = vec![0x55u8; 4096];
        let err =
            SymphoniaDecoder::open_reader(Cursor::new(junk), None, None, DecoderOptions::default())
                .err()
                .expect("junk must not open");
        assert!(err.message().starts_with("Failed to probe format"));
        assert!(err.media_kind().is_some());
    }

    #[test]
    fn missing_file_is_a_plain_error() {
        let err = SymphoniaDecoder::open(
            Path::new("/nonexistent/definitely/missing.flac"),
            DecoderOptions::default(),
        )
        .err()
        .expect("missing file must not open");
        assert!(err.message().starts_with("Failed to open file"));
        assert_eq!(err.media_kind(), None);
    }

    /// Mono 44.1 kHz, 1 s sine encoded with LAME (carries a LAME tag with encoder
    /// delay/padding, so the MP3 demuxer reports `delay`, `padding` and `num_frames`).
    fn gapless_mp3() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/gapless_lame.mp3")
    }

    /// `(num_frames, delay, padding)` of the fixture's audio track, per the demuxer.
    fn gapless_track_info() -> (u64, u64, u64) {
        let mss = MediaSourceStream::new(
            Box::new(std::fs::File::open(gapless_mp3()).unwrap()),
            Default::default(),
        );
        let mut hint = Hint::new();
        hint.with_extension("mp3");
        let reader = probe()
            .probe(
                &hint,
                mss,
                FormatOptions::default(),
                MetadataOptions::default(),
            )
            .unwrap();
        let track = reader.default_track(TrackType::Audio).unwrap();
        (
            track.num_frames.expect("num_frames"),
            u64::from(track.delay.expect("delay")),
            u64::from(track.padding.expect("padding")),
        )
    }

    fn decoded_frames(gapless: bool) -> u64 {
        let mut decoder =
            SymphoniaDecoder::open(&gapless_mp3(), DecoderOptions { gapless }).unwrap();
        let channels = usize::from(decoder.channels());
        (read_all(&mut decoder).len() / channels) as u64
    }

    #[test]
    fn gapless_on_yields_exactly_the_track_frames() {
        let (n_frames, delay, padding) = gapless_track_info();
        assert!(delay > 0 && padding > 0, "fixture lacks LAME delay/padding");
        assert_eq!(decoded_frames(true), n_frames);
    }

    #[test]
    fn gapless_off_yields_the_untrimmed_frames() {
        let (n_frames, delay, padding) = gapless_track_info();
        assert_eq!(decoded_frames(false), n_frames + delay + padding);
    }

    /// A seek must land on the same audio whether or not the decoder trims: the frames after
    /// the seek target are identical, so `SeekSkip` is accounted against the trimmed output.
    #[test]
    fn seek_lands_on_the_target_with_and_without_gapless() {
        let target = 0.5f64;
        let read_rest = |gapless: bool| {
            let mut decoder =
                SymphoniaDecoder::open(&gapless_mp3(), DecoderOptions { gapless }).unwrap();
            decoder.seek(target).unwrap();
            read_all(&mut decoder).len() as u64
        };
        let (n_frames, _, padding) = gapless_track_info();
        let expected = n_frames - (target * 44_100.0) as u64;
        // Gapless on: exactly the frames from the target to the trimmed end.
        assert_eq!(read_rest(true), expected);
        // Off: the same span plus only the trailing padding (the delay lies before the target).
        assert_eq!(read_rest(false), expected + padding);
    }

    #[test]
    fn dsd_packet_skip_loop_handles_many_events() {
        let mut skipped = 100_000;
        let packet = next_dsd_packet(
            &mut skipped,
            |_| 1,
            |skipped| {
                if *skipped == 0 {
                    Ok(DsdPacketEvent::Packet {
                        track_id: 1,
                        packet: 7,
                    })
                } else {
                    *skipped -= 1;
                    Ok(DsdPacketEvent::Packet {
                        track_id: 2,
                        packet: 0,
                    })
                }
            },
            |_| Ok(()),
        )
        .unwrap();

        assert_eq!(packet, Some(7));
    }

    #[test]
    fn dsd_packet_skip_loop_rejects_repeated_resets() {
        let error = next_dsd_packet(
            &mut (),
            |_| 1,
            |_| Ok(DsdPacketEvent::<()>::Reset),
            |_| Ok(()),
        )
        .unwrap_err();

        assert_eq!(error.message(), "Too many consecutive DSD decoder resets");
    }

    #[test]
    fn dsd_reset_can_change_the_track_id() {
        // After the reset the track id is 5; packets of the old id 1 must be skipped.
        let mut state = (1u32, 0u32);
        let packet = next_dsd_packet(
            &mut state,
            |s| s.0,
            |s| {
                s.1 += 1;
                Ok(match s.1 {
                    1 => DsdPacketEvent::Reset,
                    2 => DsdPacketEvent::Packet {
                        track_id: 1,
                        packet: 0,
                    },
                    _ => DsdPacketEvent::Packet {
                        track_id: 5,
                        packet: 9,
                    },
                })
            },
            |s| {
                s.0 = 5;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(packet, Some(9));
    }
}

#[cfg(test)]
mod seek_tests {
    use super::*;
    use std::collections::VecDeque;

    type SeekResult = std::result::Result<SeekedTo, SymphoniaError>;

    fn seeked(required: i64, actual: i64) -> SeekedTo {
        SeekedTo {
            track_id: 0,
            required_ts: Timestamp::new(required),
            actual_ts: Timestamp::new(actual),
        }
    }

    /// Scripted reader: each seek pops the next result; records the targets and rebuilds.
    struct Mock {
        results: VecDeque<SeekResult>,
        seeks: Vec<Time>,
        rebuilds: u32,
        rebuild_fails: bool,
    }

    impl Mock {
        fn new(results: Vec<SeekResult>) -> Self {
            Self {
                results: results.into(),
                seeks: Vec::new(),
                rebuilds: 0,
                rebuild_fails: false,
            }
        }
    }

    impl ResettableSeek for Mock {
        fn try_seek(&mut self, time: Time) -> SeekResult {
            self.seeks.push(time);
            self.results.pop_front().expect("unexpected extra seek")
        }

        fn rebuild_after_reset(&mut self) -> std::result::Result<(), SymphoniaError> {
            self.rebuilds += 1;
            if self.rebuild_fails {
                Err(SymphoniaError::Unsupported("no track"))
            } else {
                Ok(())
            }
        }
    }

    #[test]
    fn seek_without_reset_does_not_rebuild() {
        let mut m = Mock::new(vec![Ok(seeked(10, 8))]);
        let t = Time::from_millis(1500);
        let got = seek_with_resets(&mut m, t, MAX_SEEK_RESETS).unwrap();
        assert_eq!(got.actual_ts, Timestamp::new(8));
        assert_eq!(m.rebuilds, 0);
        assert_eq!(m.seeks, vec![t]);
    }

    #[test]
    fn reset_rebuilds_and_repeats_the_same_seek() {
        let mut m = Mock::new(vec![Err(SymphoniaError::ResetRequired), Ok(seeked(10, 10))]);
        let t = Time::from_millis(90_000);
        assert!(seek_with_resets(&mut m, t, MAX_SEEK_RESETS).is_ok());
        assert_eq!(m.rebuilds, 1);
        assert_eq!(m.seeks, vec![t, t], "the very same target must be retried");
    }

    #[test]
    fn two_resets_are_tolerated() {
        let mut m = Mock::new(vec![
            Err(SymphoniaError::ResetRequired),
            Err(SymphoniaError::ResetRequired),
            Ok(seeked(1, 1)),
        ]);
        assert!(seek_with_resets(&mut m, Time::from_millis(1), 2).is_ok());
        assert_eq!(m.rebuilds, 2);
    }

    #[test]
    fn endless_resets_are_bounded() {
        let mut m = Mock::new(vec![
            Err(SymphoniaError::ResetRequired),
            Err(SymphoniaError::ResetRequired),
            Err(SymphoniaError::ResetRequired),
        ]);
        let err = seek_with_resets(&mut m, Time::from_millis(1), 2).unwrap_err();
        assert!(matches!(err, SymphoniaError::ResetRequired));
        assert_eq!(m.rebuilds, 2);
        assert_eq!(m.seeks.len(), 3);
    }

    #[test]
    fn other_errors_pass_through_without_rebuild() {
        let mut m = Mock::new(vec![Err(SymphoniaError::SeekError(
            SeekErrorKind::OutOfRange,
        ))]);
        let err = seek_with_resets(&mut m, Time::from_millis(1), 2).unwrap_err();
        assert!(matches!(
            err,
            SymphoniaError::SeekError(SeekErrorKind::OutOfRange)
        ));
        assert_eq!(m.rebuilds, 0);
    }

    #[test]
    fn rebuild_failure_aborts_the_seek() {
        let mut m = Mock::new(vec![Err(SymphoniaError::ResetRequired)]);
        m.rebuild_fails = true;
        let err = seek_with_resets(&mut m, Time::from_millis(1), 2).unwrap_err();
        assert!(matches!(err, SymphoniaError::Unsupported(_)));
        assert_eq!(m.seeks.len(), 1);
    }

    fn tb(denom: u32) -> TimeBase {
        TimeBase::try_new(1, denom).unwrap()
    }

    /// Feed `packets` back-to-back (each `len` frames from `start`) through the skip state and
    /// return (total frames skipped, index of the packet where the target was reached).
    fn run(
        mut skip: SeekSkip,
        start: i64,
        len: usize,
        packets: usize,
        tb: TimeBase,
        rate: u32,
    ) -> (usize, Option<usize>) {
        let mut skipped = 0;
        for i in 0..packets {
            let pts = Timestamp::new(start + (i * len) as i64);
            let (n, done) = skip.advance(pts, len, tb, rate);
            skipped += n;
            if done {
                return (skipped, Some(i));
            }
        }
        (skipped, None)
    }

    #[test]
    fn skips_the_seek_pre_roll_exactly() {
        // Matroska audio (timebase 1/rate): 200 ms pre-roll before the requested timestamp.
        let rate = 48_000;
        let required = 5 * 48_000 + 123;
        let actual = required - 9_600;
        let skip = SeekSkip::new(
            Timestamp::new(required),
            Timestamp::new(actual),
            Some(tb(rate)),
            rate,
        )
        .unwrap();
        let (skipped, reached) = run(skip, actual, 1152, 64, tb(rate), rate);
        assert_eq!(skipped, 9_600, "exactly required - actual frames");
        assert!(reached.is_some());
    }

    #[test]
    fn skips_within_a_packet_after_a_coarse_landing() {
        // FLAC-like: packet of 4096 frames starts 1000 frames before the target.
        let rate = 44_100;
        let mut skip = SeekSkip::new(
            Timestamp::new(10_000),
            Timestamp::new(9_000),
            Some(tb(rate)),
            rate,
        )
        .unwrap();
        assert_eq!(
            skip.advance(Timestamp::new(9_000), 4096, tb(rate), rate),
            (1_000, true)
        );
    }

    #[test]
    fn converts_between_timebase_and_output_rate() {
        // A 1/1000 timebase (legacy Matroska audio) with 44.1 kHz output: 500 ms = 22050.
        let mut skip = SeekSkip::new(
            Timestamp::new(1_500),
            Timestamp::new(1_000),
            Some(tb(1000)),
            44_100,
        )
        .unwrap();
        assert_eq!(
            skip.advance(Timestamp::new(1_000), 100_000, tb(1000), 44_100),
            (22_050, true)
        );
    }

    #[test]
    fn nothing_to_skip_when_the_seek_landed_on_or_after_the_target() {
        let t = Some(tb(48_000));
        assert!(SeekSkip::new(Timestamp::new(100), Timestamp::new(100), t, 48_000).is_none());
        assert!(SeekSkip::new(Timestamp::new(100), Timestamp::new(200), t, 48_000).is_none());
        assert!(SeekSkip::new(Timestamp::new(100), Timestamp::new(0), None, 48_000).is_none());
    }

    #[test]
    fn packet_trim_start_moves_the_valid_start() {
        // The first valid frame of a trimmed packet is at pts + trim_start: only that distance
        // to the target remains.
        let rate = 48_000;
        let mut skip = SeekSkip::new(
            Timestamp::new(0),
            Timestamp::new(-312),
            Some(tb(rate)),
            rate,
        )
        .unwrap();
        let valid_start = Timestamp::new(-312).saturating_add(Duration::new(312));
        assert_eq!(skip.advance(valid_start, 1024, tb(rate), rate), (0, true));
    }

    #[test]
    fn unreliable_timestamps_cannot_swallow_the_stream() {
        // Every packet claims to start at 0: skipping stops at the announced distance + 1 s.
        let rate = 48_000;
        let mut skip = SeekSkip::new(
            Timestamp::new(48_000),
            Timestamp::new(38_400),
            Some(tb(rate)),
            rate,
        )
        .unwrap();
        let mut skipped = 0usize;
        for _ in 0..1000 {
            let (n, done) = skip.advance(Timestamp::new(0), 1024, tb(rate), rate);
            skipped += n;
            if done {
                break;
            }
        }
        assert!(skipped as u64 <= 9_600 + u64::from(rate));
    }

    #[test]
    fn tick_conversion_rounds_to_nearest_frame() {
        // DSD64 timeline (1/2822400) to 44.1 kHz PCM: 64 DSD samples per PCM frame.
        assert_eq!(ticks_to_frames(64, tb(2_822_400), 44_100), 1);
        assert_eq!(ticks_to_frames(95, tb(2_822_400), 44_100), 1);
        assert_eq!(ticks_to_frames(97, tb(2_822_400), 44_100), 2);
        // Pass-through DSD frames (rate / 8): 8 DSD samples per frame.
        assert_eq!(ticks_to_frames(2_822_400, tb(2_822_400), 352_800), 352_800);
    }

    fn ns_media_info(secs: u64) -> MediaInfo {
        let mut mi = MediaInfo::new();
        mi.with_time_base(TimeBase::try_new(1, 1_000_000_000).unwrap());
        mi.with_duration(Duration::new(secs * 1_000_000_000));
        mi
    }

    #[test]
    fn ogg_chain_duration_comes_from_media_info() {
        let d = chain_duration_secs(FORMAT_ID_OGG, &ns_media_info(95)).unwrap();
        assert!((d - 95.0).abs() < 1e-9);
    }

    #[test]
    fn chain_duration_is_ogg_and_ns_timebase_only() {
        use symphonia::core::formats::well_known::FORMAT_ID_FLAC;
        assert!(chain_duration_secs(FORMAT_ID_FLAC, &ns_media_info(95)).is_none());
        // Single-link Ogg: media info mirrors the track (sample-rate timebase).
        let mut mi = MediaInfo::new();
        mi.with_time_base(TimeBase::try_new(1, 48_000).unwrap());
        mi.with_duration(Duration::new(48_000));
        assert!(chain_duration_secs(FORMAT_ID_OGG, &mi).is_none());
        assert!(chain_duration_secs(FORMAT_ID_OGG, &MediaInfo::new()).is_none());
    }
}

/// Decoder tests on real encoded streams and in-memory DSD files.
///
/// Fixtures in `tests/fixtures` (all tiny, regenerate with the commands below):
/// - `chained_vorbis.ogg`: link 1 is 1 s of 440 Hz, 44.1 kHz stereo, link 2 is 1 s of 880 Hz,
///   22.05 kHz mono, concatenated byte for byte:
///   `ffmpeg -f lavfi -i sine=f=440:d=1:r=44100 -ac 2 -c:a libvorbis -q:a 0 a.ogg`
///   `ffmpeg -f lavfi -i sine=f=880:d=1:r=22050 -ac 1 -c:a libvorbis -q:a 0 b.ogg`
///   `cat a.ogg b.ogg > chained_vorbis.ogg`
/// - `he_aac_v1_stereo.adts`: implicitly signalled HE-AAC v1 (22.05 kHz core, 44.1 kHz output),
///   Symphonia's own `he_aac_v1_stereo.aac` test stream. No local ffmpeg build has an HE-AAC
///   encoder (`aac` only knows LC, there is no libfdk_aac / libaacplus / faac).
/// - `he_aac_trim_implicit.m4a`: the same stream remuxed with an edit list that trims the first
///   2051 output frames (`ffmpeg -itsoffset -0.0465 -i he_aac_v1_stereo.adts -c copy -f mp4`).
/// - `he_aac_trim_explicit.m4a`: that file with its AudioSpecificConfig rewritten from `13 90`
///   (AAC-LC 22.05 kHz stereo) to `2B 92 08 00` (explicit SBR: AOT 5, 22.05 kHz, stereo,
///   44.1 kHz extension rate, core AOT 2) and the enclosing box/descriptor sizes grown by 2.
/// - `aac_lc_mono.aac`: `ffmpeg -f lavfi -i sine=f=440:d=0.5:r=44100 -ac 1 -c:a aac -b:a 32k`.
///
/// No local tool writes DSF/DFF (ffmpeg only has a DSF demuxer), so those files are built in
/// the tests from a sigma-delta modulated sine.
#[cfg(test)]
mod stream_tests {
    use super::*;
    use std::f64::consts::PI;

    fn fixture(name: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name)
    }

    fn open_fixture(name: &str, gapless: bool) -> SymphoniaDecoder {
        SymphoniaDecoder::open(&fixture(name), DecoderOptions { gapless }).unwrap()
    }

    fn read_all(d: &mut SymphoniaDecoder) -> Vec<f32> {
        let mut out = Vec::new();
        let mut buf = vec![0.0f32; 1000];
        loop {
            let n = d.read(&mut buf).unwrap();
            if n == 0 {
                return out;
            }
            out.extend_from_slice(&buf[..n]);
        }
    }

    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    // ---- chained Ogg ----------------------------------------------------------------------

    #[test]
    fn chained_ogg_is_read_across_the_link_boundary_without_mixing_formats() {
        let mut d = open_fixture("chained_vorbis.ogg", true);
        assert_eq!((d.sample_rate(), d.channels()), (44_100, 2));
        assert!((d.duration().unwrap() - 2.0).abs() < 0.01);

        // (rate, channels) -> samples, in the order the formats appear.
        let mut formats: Vec<((u32, u8), usize)> = Vec::new();
        let mut buf = vec![0.0f32; 1000];
        loop {
            let n = d.read(&mut buf).unwrap();
            if n == 0 {
                break;
            }
            // After a call every sample it returned is in the current format.
            let f = d.format();
            let key = (f.sample_rate, f.channels);
            match formats.last_mut() {
                Some((k, total)) if *k == key => *total += n,
                _ => formats.push((key, n)),
            }
        }
        assert_eq!(formats.len(), 2, "{formats:?}");
        assert_eq!(formats[0], ((44_100, 2), 2 * 44_100));
        assert_eq!(formats[1], ((22_050, 1), 22_050));
        assert_eq!(d.format_generation(), 1);
    }

    #[test]
    fn seek_into_the_second_link_of_a_chained_ogg_is_sample_accurate() {
        let mut full = open_fixture("chained_vorbis.ogg", true);
        let all = read_all(&mut full);
        let link2 = &all[2 * 44_100..];
        assert_eq!(link2.len(), 22_050);

        for (t, frame) in [(1.0, 0usize), (1.25, 5512), (1.5, 11_025), (1.9, 19_845)] {
            let mut d = open_fixture("chained_vorbis.ogg", true);
            d.seek(t).unwrap();
            // The reset that brings the second link in is a format change.
            assert_eq!(d.format_generation(), 1, "t={t}");
            assert_eq!((d.sample_rate(), d.channels()), (22_050, 1), "t={t}");
            let rest = read_all(&mut d);
            assert_eq!(rest.len(), link2.len() - frame, "t={t}");
            assert_eq!(d.format_generation(), 1, "t={t}");
            // A Vorbis decoder restarted at a page needs one overlapped block to settle.
            let skip = 2048.min(rest.len());
            let diff = max_diff(&rest[skip..], &link2[frame + skip..]);
            assert!(diff < 0.01, "t={t}: diff {diff}");
        }

        // And back into the first link.
        let mut d = open_fixture("chained_vorbis.ogg", true);
        d.seek(1.5).unwrap();
        assert_eq!(read_all(&mut d).len(), 11_025);
        d.seek(0.5).unwrap();
        assert_eq!(d.format_generation(), 2);
        assert_eq!((d.sample_rate(), d.channels()), (44_100, 2));
        // Link 1 from 0.5 s on (stereo), then all of link 2 (mono).
        assert_eq!(read_all(&mut d).len(), 2 * 22_050 + 22_050);
        assert_eq!(d.format_generation(), 3);
    }

    // ---- HE-AAC ---------------------------------------------------------------------------

    /// `(file, frames the file decodes to with gapless on, frames trimmed from the front)`.
    const HE_AAC: [(&str, usize, usize); 3] = [
        ("he_aac_v1_stereo.adts", 49_152, 0),
        ("he_aac_trim_implicit.m4a", 47_101, 2051),
        ("he_aac_trim_explicit.m4a", 47_101, 2051),
    ];

    #[test]
    fn he_aac_reports_the_sbr_output_rate_and_a_gapless_frame_count() {
        for (name, frames, trimmed) in HE_AAC {
            let mut d = open_fixture(name, true);
            // Primed at open: no format change is announced later.
            assert_eq!((d.sample_rate(), d.channels()), (44_100, 2), "{name}");
            let duration = d.duration().unwrap();
            assert_eq!((duration * 44_100.0).round() as usize, frames, "{name}");
            assert_eq!(read_all(&mut d).len(), 2 * frames, "{name}");
            assert_eq!(d.format_generation(), 0, "{name}");

            let mut d = open_fixture(name, false);
            assert_eq!(read_all(&mut d).len(), 2 * (frames + trimmed), "{name}");
        }
    }

    #[test]
    fn he_aac_seek_lands_on_the_exact_frame() {
        for (name, frames, _) in HE_AAC {
            let all = read_all(&mut open_fixture(name, true));
            for gapless in [true, false] {
                for t in [0.0, 0.1, 0.3, 0.5, 1.0] {
                    let target = (t * 44_100.0f64).round() as usize;
                    let mut d = open_fixture(name, gapless);
                    d.seek(t).unwrap();
                    let rest = read_all(&mut d);
                    assert_eq!(
                        rest.len(),
                        2 * (frames - target),
                        "{name} gapless={gapless} t={t}"
                    );
                    if gapless {
                        // SBR needs a few frames to converge after a cold start.
                        let skip = (2 * 4096).min(rest.len());
                        let diff = max_diff(&rest[skip..], &all[2 * target + skip..]);
                        assert!(diff < 0.02, "{name} t={t}: diff {diff}");
                    }
                }
            }
        }
    }

    // ---- corrupt packets ------------------------------------------------------------------

    /// Start offsets of the ADTS frames of `bytes`.
    fn adts_frames(bytes: &[u8]) -> Vec<(usize, usize)> {
        let mut frames = Vec::new();
        let mut pos = 0;
        while pos + 7 <= bytes.len() {
            let len = (usize::from(bytes[pos + 3] & 3) << 11)
                | (usize::from(bytes[pos + 4]) << 3)
                | usize::from(bytes[pos + 5] >> 5);
            frames.push((pos, len));
            pos += len;
        }
        frames
    }

    fn decode_adts(bytes: Vec<u8>) -> (SymphoniaDecoder, usize) {
        let mut d = SymphoniaDecoder::open_stream(
            std::io::Cursor::new(bytes),
            Some("aac"),
            None,
            DecoderOptions::default(),
        )
        .unwrap();
        let frames = read_all(&mut d).len();
        (d, frames)
    }

    #[test]
    fn a_corrupt_packet_costs_only_that_packet() {
        let clean = std::fs::read(fixture("aac_lc_mono.aac")).unwrap();
        let frames = adts_frames(&clean);
        assert!(frames.len() > 12);
        let (_, total) = decode_adts(clean.clone());
        assert_eq!(total, 1024 * frames.len());

        // The first frame is decoded while opening (output format priming), a later one in
        // `read`.
        for index in [0, frames.len() / 2] {
            let (pos, len) = frames[index];
            // All-zero is rejected as invalid data, 0xAA runs the bit reader dry.
            for fill in [0x00u8, 0xAA] {
                let mut bytes = clean.clone();
                bytes[pos + 7..pos + len].fill(fill);
                let (d, got) = decode_adts(bytes);
                assert!(!d.truncated());
                assert_eq!(
                    got,
                    1024 * (frames.len() - 1),
                    "frame {index} fill {fill:#x}"
                );
            }
        }
    }

    // ---- DSD ------------------------------------------------------------------------------

    const DSD_RATE: u32 = 2_822_400;
    /// 0.2 s of DSD64: 564 480 samples (70 560 bytes) per channel, 8820 PCM frames at 44.1 kHz.
    const DSD_SAMPLES: usize = 564_480;
    const DSD_BLOCK: usize = 4096;
    const PCM_FRAMES: usize = DSD_SAMPLES / 64;
    /// (frequency, amplitude) of each channel.
    const DSD_TONES: [(f64, f64); 2] = [(1000.0, 0.5), (2000.0, 0.25)];

    /// Second-order sigma-delta modulation of a sine into packed DSD bytes.
    fn dsd_channel(freq: f64, amp: f64, msb_first: bool) -> Vec<u8> {
        let (mut i1, mut i2) = (0.0f64, 0.0f64);
        let mut bytes = vec![0u8; DSD_SAMPLES / 8];
        for n in 0..DSD_SAMPLES {
            let x = amp * (2.0 * PI * freq * n as f64 / f64::from(DSD_RATE)).sin();
            let y = if i2 >= 0.0 { 1.0 } else { -1.0 };
            i1 += x - y;
            i2 += i1 - y;
            if y > 0.0 {
                let bit = if msb_first { 7 - n % 8 } else { n % 8 };
                bytes[n / 8] |= 1 << bit;
            }
        }
        bytes
    }

    /// PCM frame `k` of channel `ch` of the DSD test signal.
    fn dsd_model(ch: usize, k: usize) -> f32 {
        let (freq, amp) = DSD_TONES[ch];
        (amp * (2.0 * PI * freq * k as f64 / 44_100.0).sin()) as f32
    }

    /// Largest deviation of the stereo PCM `out`, whose first frame is frame `first` of the
    /// stream, from the model, over its frames `from..to`.
    fn model_error(out: &[f32], first: usize, from: usize, to: usize) -> f32 {
        (from..to)
            .flat_map(|i| (0..2).map(move |ch| (i, ch)))
            .map(|(i, ch)| (out[2 * i + ch] - dsd_model(ch, first + i)).abs())
            .fold(0.0, f32::max)
    }

    struct DsdFile {
        bytes: Vec<u8>,
        channels: [Vec<u8>; 2],
        ext: &'static str,
    }

    /// DSF: block-planar, least significant bit first.
    fn dsf() -> DsdFile {
        let channels = DSD_TONES.map(|(f, a)| dsd_channel(f, a, false));
        let mut data = Vec::new();
        for block in channels[0]
            .chunks(DSD_BLOCK)
            .zip(channels[1].chunks(DSD_BLOCK))
        {
            for plane in [block.0, block.1] {
                data.extend_from_slice(plane);
                data.resize(data.len().next_multiple_of(DSD_BLOCK), 0);
            }
        }
        let mut v = Vec::new();
        v.extend_from_slice(b"DSD ");
        v.extend_from_slice(&28u64.to_le_bytes());
        v.extend_from_slice(&0u64.to_le_bytes());
        v.extend_from_slice(&0u64.to_le_bytes());
        v.extend_from_slice(b"fmt ");
        v.extend_from_slice(&52u64.to_le_bytes());
        for field in [1u32, 0, 2, 2, DSD_RATE, 1] {
            v.extend_from_slice(&field.to_le_bytes());
        }
        v.extend_from_slice(&(DSD_SAMPLES as u64).to_le_bytes());
        v.extend_from_slice(&(DSD_BLOCK as u32).to_le_bytes());
        v.extend_from_slice(&0u32.to_le_bytes());
        v.extend_from_slice(b"data");
        v.extend_from_slice(&(data.len() as u64 + 12).to_le_bytes());
        v.extend_from_slice(&data);
        DsdFile {
            bytes: v,
            channels,
            ext: "dsf",
        }
    }

    /// DSDIFF: byte-interleaved, most significant bit first.
    fn dff() -> DsdFile {
        fn chunk(id: &[u8; 4], body: &[u8]) -> Vec<u8> {
            let mut v = id.to_vec();
            v.extend_from_slice(&(body.len() as u64).to_be_bytes());
            v.extend_from_slice(body);
            if body.len() % 2 == 1 {
                v.push(0);
            }
            v
        }
        let channels = DSD_TONES.map(|(f, a)| dsd_channel(f, a, true));
        let data: Vec<u8> = channels[0]
            .iter()
            .zip(&channels[1])
            .flat_map(|(l, r)| [*l, *r])
            .collect();
        let mut prop = b"SND ".to_vec();
        prop.extend(chunk(b"FS  ", &DSD_RATE.to_be_bytes()));
        prop.extend(chunk(
            b"CHNL",
            &[&2u16.to_be_bytes()[..], b"SLFTSRGT"].concat(),
        ));
        prop.extend(chunk(b"CMPR", b"DSD \0\0"));
        let mut v = b"FRM8".to_vec();
        v.extend_from_slice(&0u64.to_be_bytes());
        v.extend_from_slice(b"DSD ");
        v.extend(chunk(b"FVER", &0x0100_0000u32.to_be_bytes()));
        v.extend(chunk(b"PROP", &prop));
        v.extend(chunk(b"DSD ", &data));
        let total = v.len() as u64 - 12;
        v[4..12].copy_from_slice(&total.to_be_bytes());
        DsdFile {
            bytes: v,
            channels,
            ext: "dff",
        }
    }

    fn open_dsd(file: &DsdFile) -> SymphoniaDecoder {
        SymphoniaDecoder::open_reader(
            std::io::Cursor::new(file.bytes.clone()),
            Some(file.bytes.len() as u64),
            Some(file.ext),
            DecoderOptions::default(),
        )
        .unwrap()
    }

    fn open_pcm(file: &DsdFile) -> SymphoniaDecoder {
        let mut d = open_dsd(file);
        d.enable_pcm_conversion(44_100).unwrap();
        d
    }

    /// Every raw packet of `d`, split into its two channels.
    fn raw_channels(d: &mut SymphoniaDecoder, planar: bool) -> [Vec<u8>; 2] {
        let mut out = [Vec::new(), Vec::new()];
        let mut buf = Vec::new();
        while d.read_dsd_raw(&mut buf).unwrap() > 0 {
            if planar {
                let (l, r) = buf.split_at(buf.len() / 2);
                out[0].extend_from_slice(l);
                out[1].extend_from_slice(r);
            } else {
                for pair in buf.chunks(2) {
                    out[0].push(pair[0]);
                    out[1].push(pair[1]);
                }
            }
        }
        out
    }

    #[test]
    fn raw_dsd_is_passed_through_untouched() {
        for (file, planar) in [(dsf(), true), (dff(), false)] {
            let mut d = open_dsd(&file);
            assert!(d.is_dsd());
            assert_eq!(
                (d.sample_rate(), d.channels()),
                (DSD_RATE, 2),
                "{}",
                file.ext
            );
            assert_eq!(
                d.bit_order(),
                Some(if planar {
                    BitOrder::LsbFirst
                } else {
                    BitOrder::MsbFirst
                })
            );
            assert!((d.duration().unwrap() - 0.2).abs() < 1e-9);
            let raw = raw_channels(&mut d, planar);
            assert_eq!(raw, file.channels, "{}", file.ext);
            // The end stays the end.
            let mut buf = Vec::new();
            assert_eq!(d.read_dsd_raw(&mut buf).unwrap(), 0);
            assert!(buf.is_empty());
            assert!(!d.truncated());
        }
    }

    #[test]
    fn pcm_conversion_is_aligned_and_complete() {
        for file in [dsf(), dff()] {
            let mut d = open_pcm(&file);
            assert_eq!((d.sample_rate(), d.channels()), (44_100, 2));
            let out = read_all(&mut d);
            // Frame k is the audio at DSD sample 64 k, and the last frames the filters hold back
            // are delivered at the end.
            assert_eq!(out.len(), 2 * PCM_FRAMES, "{}", file.ext);
            let err = model_error(&out, 0, 200, PCM_FRAMES - 200);
            assert!(err < 0.06, "{}: {err}", file.ext);
        }
    }

    #[test]
    fn enabling_pcm_conversion_drops_everything_of_the_raw_decoder() {
        for file in [dsf(), dff()] {
            let mut d = open_dsd(&file);
            // Leave a rest of the first packet in the sample buffer.
            let mut few = [0.0f32; 5];
            assert_eq!(d.read(&mut few).unwrap(), 5);
            d.enable_pcm_conversion(44_100).unwrap();
            assert_eq!((d.sample_rate(), d.channels()), (44_100, 2));
            assert!(d.read_dsd_raw(&mut Vec::new()).is_err());
            let out = read_all(&mut d);
            // Only whole packets after the first one: no stale buffer in front.
            let first_packet = out.len() / 2;
            let skipped = PCM_FRAMES - first_packet;
            assert!(
                skipped > 0 && skipped.is_multiple_of(8),
                "{} skipped {skipped}",
                file.ext
            );
            let err = model_error(&out, skipped, 200, first_packet - 200);
            assert!(err < 0.06, "{}: {err}", file.ext);

            // Repeating the call keeps the filter state; another rate starts afresh.
            let mut d = open_pcm(&file);
            let mut head = vec![0.0f32; 2 * 1000];
            assert_eq!(d.read(&mut head).unwrap(), 2000);
            d.enable_pcm_conversion(44_100).unwrap();
            let mut all = head;
            all.extend(read_all(&mut d));
            assert_eq!(all.len(), 2 * PCM_FRAMES);
            assert!(model_error(&all, 0, 200, PCM_FRAMES - 200) < 0.06);

            d.enable_pcm_conversion(88_200).unwrap();
            assert_eq!(d.sample_rate(), 88_200);
            d.seek(0.0).unwrap();
            assert_eq!(read_all(&mut d).len(), 2 * 2 * PCM_FRAMES);
        }
    }

    #[test]
    fn seeking_to_or_past_the_end_of_dsd_ends_the_stream() {
        for file in [dsf(), dff()] {
            for t in [0.2, 0.2 + 1e-9, 30.0] {
                let mut raw = open_dsd(&file);
                raw.seek(0.1).unwrap();
                assert!(raw.landed_position().is_some());
                raw.seek(t).unwrap();
                assert_eq!(raw.landed_position(), None, "{} t={t}", file.ext);
                let mut buf = Vec::new();
                assert_eq!(raw.read_dsd_raw(&mut buf).unwrap(), 0);

                let mut pcm = open_pcm(&file);
                pcm.seek(t).unwrap();
                assert_eq!(read_all(&mut pcm).len(), 0);
                // A later seek revives the stream.
                pcm.seek(0.1).unwrap();
                assert_eq!(read_all(&mut pcm).len(), 2 * PCM_FRAMES / 2);
            }
        }
    }

    #[test]
    fn landed_position_is_the_packet_start_for_raw_and_pcm_starts_exactly() {
        let t = 0.0501;
        let target_ts = (t * f64::from(DSD_RATE)).round() as usize;
        for (file, planar) in [(dsf(), true), (dff(), false)] {
            let mut raw = open_dsd(&file);
            assert_eq!(raw.landed_position(), None);
            raw.seek(t).unwrap();
            let landed = raw.landed_position().unwrap();
            let landed_ts = (landed * f64::from(DSD_RATE)).round() as usize;
            assert!(landed_ts <= target_ts, "{}", file.ext);
            assert!(landed_ts.is_multiple_of(8));
            if planar {
                // DSF seeks to the start of the block group.
                assert_eq!(landed_ts, target_ts / (8 * DSD_BLOCK) * 8 * DSD_BLOCK);
            }
            // The first raw packet starts at the landed position.
            let rest = raw_channels(&mut raw, planar);
            assert_eq!(rest[0], file.channels[0][landed_ts / 8..], "{}", file.ext);
            assert_eq!(rest[1], file.channels[1][landed_ts / 8..], "{}", file.ext);
        }
    }

    /// After a seek the PCM starts exactly at the requested frame, wherever in a packet that is:
    /// in particular within the last frames of one, where the frames the decimator holds back
    /// (its filter delay) spill into the next packet.
    #[test]
    fn dsd_pcm_seek_is_sample_accurate_at_every_offset_in_a_packet() {
        let block_frames = DSD_BLOCK * 8 / 64;
        for file in [dsf(), dff()] {
            for k in [
                0,
                3,
                300,
                block_frames - 60,
                block_frames - 43,
                block_frames - 42,
                block_frames - 12,
                block_frames,
                5 * block_frames + 500,
                PCM_FRAMES - 100,
                PCM_FRAMES - 1,
            ] {
                let mut d = open_pcm(&file);
                // The time stamp rounds to the nearest DSD sample: a 64th of a frame.
                d.seek(k as f64 / 44_100.0).unwrap();
                let out = read_all(&mut d);
                assert_eq!(out.len(), 2 * (PCM_FRAMES - k), "{} k={k}", file.ext);
                // Compare after the filters have settled from their cold start.
                let settled = (200).min(PCM_FRAMES - k);
                let to = PCM_FRAMES - k;
                if to > settled + 8 {
                    let err =
                        model_error(&out, k, settled, to.min(PCM_FRAMES - 150 - k).max(settled));
                    assert!(err < 0.06, "{} k={k}: {err}", file.ext);
                }
            }
        }
    }
}
