// SPDX-License-Identifier: MIT OR Apache-2.0

//! Adapters that turn plain `Read`/`Seek` byte sources into Symphonia [`MediaSource`]s, for
//! [`SymphoniaDecoder::open_source`](crate::decoder::SymphoniaDecoder::open_source).
//!
//! Symphonia already implements `MediaSource` for `std::fs::File` and `Cursor<Vec<u8>>`;
//! these cover everything else (HTTP range readers, in-memory slices, live radio streams).

use std::io::{self, Read, Seek, SeekFrom};

use symphonia::core::io::MediaSource;

/// A seekable `Read + Seek` source with a known total length.
///
/// The length enables trailing-tag probing and lets Symphonia seek accurately near the end of
/// the stream. When the caller does not supply it, [`new`](Self::new) measures it once by
/// seeking to the end and back, which costs readers that seek lazily (HTTP range readers) at
/// most one extra request. A supplied length is trusted, not verified.
///
/// The source reports itself seekable; for a reader that only supports forward progress
/// (a non-ranged HTTP body behind a `Seek` facade) call [`with_seekable(false)`](Self::with_seekable)
/// or use [`StreamSource`], so that a backward seek fails as "not seekable" rather than as an
/// I/O error halfway through.
pub struct ReadSeekSource<R> {
    inner: R,
    byte_len: Option<u64>,
    seekable: bool,
}

impl<R: Seek> ReadSeekSource<R> {
    /// Wrap `inner`; `byte_len` is the total length in bytes if known, otherwise it is probed
    /// (and stays `None` if the reader cannot seek to its end).
    pub fn new(mut inner: R, byte_len: Option<u64>) -> Self {
        let byte_len = byte_len.or_else(|| probe_len(&mut inner));
        Self {
            inner,
            byte_len,
            seekable: true,
        }
    }

    /// Declare whether the source can be seeked (default `true`).
    #[must_use]
    pub fn with_seekable(mut self, seekable: bool) -> Self {
        self.seekable = seekable;
        self
    }
}

/// Length of `reader` measured by seeking to its end and back to where it was.
fn probe_len<R: Seek>(reader: &mut R) -> Option<u64> {
    let position = reader.stream_position().ok()?;
    let len = reader.seek(SeekFrom::End(0)).ok();
    reader.seek(SeekFrom::Start(position)).ok()?;
    len
}

impl<R: Read> Read for ReadSeekSource<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.inner.read(buf)
    }
}

impl<R: Seek> Seek for ReadSeekSource<R> {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.inner.seek(pos)
    }
}

impl<R: Read + Seek + Send + Sync> MediaSource for ReadSeekSource<R> {
    fn is_seekable(&self) -> bool {
        self.seekable
    }

    fn byte_len(&self) -> Option<u64> {
        self.byte_len
    }
}

/// A non-seekable `Read` source (e.g. an internet radio stream).
///
/// Unlike [`ReadSeekSource`], seeking is never supported: `is_seekable()` is always `false`
/// and the `Seek` impl always errors, matching what a live stream can actually do.
pub struct StreamSource<R> {
    inner: R,
}

impl<R> StreamSource<R> {
    /// Wrap `inner`.
    pub fn new(inner: R) -> Self {
        Self { inner }
    }
}

impl<R: Read> Read for StreamSource<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.inner.read(buf)
    }
}

impl<R> Seek for StreamSource<R> {
    fn seek(&mut self, _pos: SeekFrom) -> io::Result<u64> {
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "seeking is not supported on live streams",
        ))
    }
}

impl<R: Read + Send + Sync> MediaSource for StreamSource<R> {
    fn is_seekable(&self) -> bool {
        false
    }

    fn byte_len(&self) -> Option<u64> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn read_seek_source_reports_seekability_and_length() {
        let mut s = ReadSeekSource::new(Cursor::new(vec![1u8, 2, 3, 4]), Some(4));
        assert!(s.is_seekable());
        assert_eq!(s.byte_len(), Some(4));
        s.seek(SeekFrom::Start(2)).unwrap();
        let mut b = [0u8; 2];
        s.read_exact(&mut b).unwrap();
        assert_eq!(b, [3, 4]);
    }

    #[test]
    fn unknown_length_is_probed_without_moving_the_reader() {
        let mut cursor = Cursor::new(vec![0u8; 10]);
        cursor.set_position(3);
        let mut s = ReadSeekSource::new(cursor, None);
        assert_eq!(s.byte_len(), Some(10));
        let mut b = [0u8; 2];
        s.read_exact(&mut b).unwrap();
        assert_eq!(s.stream_position().unwrap(), 5);
    }

    #[test]
    fn supplied_length_is_kept_and_unprobeable_readers_stay_unknown() {
        struct NoEnd(Cursor<Vec<u8>>);
        impl Read for NoEnd {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                self.0.read(buf)
            }
        }
        impl Seek for NoEnd {
            fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
                match pos {
                    SeekFrom::End(_) => Err(io::ErrorKind::Unsupported.into()),
                    other => self.0.seek(other),
                }
            }
        }
        let s = ReadSeekSource::new(Cursor::new(vec![0u8; 10]), Some(7));
        assert_eq!(s.byte_len(), Some(7));
        let s = ReadSeekSource::new(NoEnd(Cursor::new(vec![0u8; 10])), None);
        assert_eq!(s.byte_len(), None);
    }

    #[test]
    fn seekability_can_be_declared_off() {
        let s = ReadSeekSource::new(Cursor::new(vec![0u8; 4]), None).with_seekable(false);
        assert!(!s.is_seekable());
    }

    #[test]
    fn stream_source_refuses_to_seek() {
        let mut s = StreamSource::new(Cursor::new(vec![9u8; 8]));
        assert!(!s.is_seekable());
        assert_eq!(s.byte_len(), None);
        assert_eq!(
            s.seek(SeekFrom::Start(0)).unwrap_err().kind(),
            io::ErrorKind::Unsupported
        );
        let mut b = [0u8; 3];
        s.read_exact(&mut b).unwrap();
        assert_eq!(b, [9, 9, 9]);
    }
}
