// SPDX-License-Identifier: MIT OR Apache-2.0

//! In-place DSP stage trait, the ordered [`FilterChain`] and the live [`VolumeFilter`].
//!
//! [`VolumeFilter`] reads a live `Arc<AtomicU8>` (0..=100) so the volume can be changed without
//! touching the chain; a change is ramped across the next buffer to avoid clicks.

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

/// An in-place DSP stage over interleaved f32 samples.
///
/// The slice passed to [`Self::apply`] is the same length in and out; the filter
/// mutates it in place.
pub trait AudioFilter: Send {
    /// Human-readable name used for logging / debug.
    fn name(&self) -> &str;

    /// Apply the filter to `buf` in place.
    fn apply(&mut self, buf: &mut [f32]);

    /// Told the stream format before the first `apply` and again whenever it
    /// changes. Filters whose coefficients depend on the sample rate or that
    /// keep per-channel state recompute here. Default: ignore.
    fn set_format(&mut self, _sample_rate: u32, _channels: u8) {}
}

/// Software volume control (0..=100) read live from a shared atomic.
///
/// Values above 100 are clamped to 100. At a steady `volume == 100` the filter
/// short-circuits and returns immediately (no multiply). When the volume
/// changed since the previous buffer, the gain is ramped linearly per frame
/// across the buffer (reaching the new value on its last frame), so mute,
/// unmute and large steps do not click. The very first buffer applies the
/// current volume without a ramp. The atomic is read with `Acquire` ordering
/// so any preceding `store(Release)` from another thread is visible.
pub struct VolumeFilter {
    volume: Arc<AtomicU8>,
    channels: usize,
    /// Scale applied at the end of the previous buffer (`None` before the first).
    current: Option<f32>,
}

impl VolumeFilter {
    pub fn new(volume: Arc<AtomicU8>) -> Self {
        Self {
            volume,
            channels: 1,
            current: None,
        }
    }
}

impl AudioFilter for VolumeFilter {
    fn name(&self) -> &str {
        "volume"
    }

    fn set_format(&mut self, _sample_rate: u32, channels: u8) {
        self.channels = usize::from(channels).max(1);
    }

    fn apply(&mut self, buf: &mut [f32]) {
        let v = self.volume.load(Ordering::Acquire).min(100);
        let target = f32::from(v) / 100.0;
        let start = self.current.replace(target).unwrap_or(target);
        if start == target {
            if v != 100 {
                for s in buf.iter_mut() {
                    *s *= target;
                }
            }
            return;
        }
        // Ramp per frame so every channel of a frame shares its gain.
        let frames = buf.len().div_ceil(self.channels);
        let step = (target - start) / frames as f32;
        for (i, frame) in buf.chunks_mut(self.channels).enumerate() {
            let g = if i + 1 == frames {
                target
            } else {
                start + step * (i + 1) as f32
            };
            for s in frame {
                *s *= g;
            }
        }
    }
}

// ── FilterChain ──────────────────────────────────────────────────────────────

/// Ordered chain of [`AudioFilter`]s applied left-to-right in sequence.
#[derive(Default)]
pub struct FilterChain {
    filters: Vec<Box<dyn AudioFilter>>,
    /// Last format passed to [`Self::configure`], applied to filters pushed later.
    format: Option<(u32, u8)>,
}

impl FilterChain {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a filter to the end of the chain. If the chain was already
    /// [configured](Self::configure), the filter is told the current format.
    pub fn push(&mut self, mut f: Box<dyn AudioFilter>) {
        if let Some((sample_rate, channels)) = self.format {
            f.set_format(sample_rate, channels);
        }
        self.filters.push(f);
    }

    /// Apply every filter in order.
    pub fn apply(&mut self, buf: &mut [f32]) {
        for f in self.filters.iter_mut() {
            f.apply(buf);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.filters.is_empty()
    }

    /// Number of filters in the chain.
    pub fn len(&self) -> usize {
        self.filters.len()
    }

    /// Names of the filters, in processing order.
    pub fn names(&self) -> Vec<&str> {
        self.filters.iter().map(|f| f.name()).collect()
    }

    /// Propagate the stream format to every filter, and remember it for filters
    /// pushed afterwards.
    pub fn configure(&mut self, sample_rate: u32, channels: u8) {
        self.format = Some((sample_rate, channels));
        for f in self.filters.iter_mut() {
            f.set_format(sample_rate, channels);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ones(n: usize) -> Vec<f32> {
        vec![1.0f32; n]
    }

    // VolumeFilter: v=50 halves every sample.
    #[test]
    fn volume_filter_50_halves_buffer() {
        let vol = Arc::new(AtomicU8::new(50));
        let mut f = VolumeFilter::new(Arc::clone(&vol));
        let mut buf = ones(8);
        f.apply(&mut buf);
        for s in &buf {
            assert!((*s - 0.5).abs() < f32::EPSILON, "expected 0.5, got {s}");
        }
    }

    // VolumeFilter: v=100 is a no-op (early return, buffer unchanged).
    #[test]
    fn volume_filter_100_leaves_buffer_unchanged() {
        let vol = Arc::new(AtomicU8::new(100));
        let mut f = VolumeFilter::new(Arc::clone(&vol));
        let mut buf = ones(8);
        f.apply(&mut buf);
        for s in &buf {
            assert!((*s - 1.0).abs() < f32::EPSILON, "expected 1.0, got {s}");
        }
    }

    // VolumeFilter: v=0 zeros the buffer.
    #[test]
    fn volume_filter_0_silences_buffer() {
        let vol = Arc::new(AtomicU8::new(0));
        let mut f = VolumeFilter::new(Arc::clone(&vol));
        let mut buf = ones(4);
        f.apply(&mut buf);
        for s in &buf {
            assert!(s.abs() < f32::EPSILON, "expected 0.0, got {s}");
        }
    }

    // FilterChain: two VolumeFilters at 50 each → 0.25 (0.5 × 0.5 = 0.25).
    #[test]
    fn filter_chain_applies_multiplicatively() {
        let v1 = Arc::new(AtomicU8::new(50));
        let v2 = Arc::new(AtomicU8::new(50));
        let mut chain = FilterChain::new();
        chain.push(Box::new(VolumeFilter::new(Arc::clone(&v1))));
        chain.push(Box::new(VolumeFilter::new(Arc::clone(&v2))));
        let mut buf = ones(4);
        chain.apply(&mut buf);
        for s in &buf {
            assert!(
                (*s - 0.25).abs() < f32::EPSILON,
                "expected 0.25 (0.5×0.5), got {s}"
            );
        }
    }

    // FilterChain is_empty before / after push.
    #[test]
    fn filter_chain_is_empty_reflects_contents() {
        let mut chain = FilterChain::new();
        assert!(chain.is_empty());
        chain.push(Box::new(VolumeFilter::new(Arc::new(AtomicU8::new(100)))));
        assert!(!chain.is_empty());
    }

    // Values above 100 (stray stores) are clamped to unity, not amplified.
    #[test]
    fn volume_filter_above_100_is_clamped() {
        let vol = Arc::new(AtomicU8::new(255));
        let mut f = VolumeFilter::new(vol);
        let mut buf = ones(4);
        f.apply(&mut buf);
        assert_eq!(buf, ones(4));
    }

    // A volume change ramps across the buffer instead of stepping.
    #[test]
    fn volume_filter_ramps_changes_per_frame() {
        let vol = Arc::new(AtomicU8::new(100));
        let mut f = VolumeFilter::new(Arc::clone(&vol));
        f.set_format(48_000, 2);
        let mut warm = ones(4);
        f.apply(&mut warm);
        assert_eq!(warm, ones(4));

        vol.store(0, Ordering::Release);
        let mut buf = ones(8); // 4 stereo frames
        f.apply(&mut buf);
        let expect = [0.75f32, 0.5, 0.25, 0.0];
        for (i, e) in expect.iter().enumerate() {
            assert!(
                (buf[2 * i] - e).abs() < 1e-6 && buf[2 * i] == buf[2 * i + 1],
                "frame {i}"
            );
        }
        // Settled: the next buffer is plain silence.
        let mut next = ones(4);
        f.apply(&mut next);
        assert!(next.iter().all(|&s| s == 0.0));
    }

    struct Recorder(std::sync::Arc<std::sync::Mutex<Vec<(u32, u8)>>>);
    impl AudioFilter for Recorder {
        fn name(&self) -> &str {
            "recorder"
        }
        fn apply(&mut self, _buf: &mut [f32]) {}
        fn set_format(&mut self, sample_rate: u32, channels: u8) {
            self.0.lock().unwrap().push((sample_rate, channels));
        }
    }

    // A filter pushed after configure() still learns the stream format.
    #[test]
    fn filter_chain_push_after_configure_sets_format() {
        let log = Default::default();
        let mut chain = FilterChain::new();
        chain.push(Box::new(Recorder(std::sync::Arc::clone(&log))));
        assert!(log.lock().unwrap().is_empty(), "no format known yet");
        chain.configure(44_100, 2);
        chain.push(Box::new(Recorder(std::sync::Arc::clone(&log))));
        assert_eq!(*log.lock().unwrap(), vec![(44_100, 2), (44_100, 2)]);
    }
}
