//! Private, supervisor-established render channel primitives.
//!
//! This module intentionally does not create a listener or expose a CLI route. The
//! supervisor must pass a connected, private byte stream as the daemon's inherited
//! stdin/stdout channel. Frames contain metadata only; never process IDs or handles.

use std::io::{self, Read, Write};

/// Protocol marker, followed by big-endian version, type, reserved bytes, and payload length.
pub const MAGIC: [u8; 4] = *b"GRP1";
pub const VERSION: u16 = 1;
pub const HEADER_LEN: usize = 14;
pub const MAX_PAYLOAD: usize = 4096;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Request {
    Metadata {
        session_ordinal: u64,
        expected_revision: u64,
    },
    Shutdown,
}

pub enum Reply {
    Stamp {
        tick: u64,
        revision: u64,
        count: u64,
    },
    Error(u16),
}

impl Request {
    pub fn decode(frame: Frame) -> Result<Self, FrameError> {
        match (frame.kind, frame.payload.as_slice()) {
            (4, []) => Ok(Self::Shutdown),
            (5, payload) if payload.len() == 16 => {
                let session_ordinal =
                    u64::from_be_bytes(payload[..8].try_into().expect("fixed payload"));
                let expected_revision =
                    u64::from_be_bytes(payload[8..].try_into().expect("fixed payload"));
                if session_ordinal == 0 || expected_revision == 0 {
                    return Err(FrameError::BadMessage);
                }
                Ok(Self::Metadata {
                    session_ordinal,
                    expected_revision,
                })
            }
            _ => Err(FrameError::BadMessage),
        }
    }
}

impl Reply {
    pub fn encode(self) -> Frame {
        match self {
            Self::Stamp {
                tick,
                revision,
                count,
            } => Frame {
                kind: 6,
                payload: [tick, revision, count]
                    .into_iter()
                    .flat_map(u64::to_be_bytes)
                    .collect(),
            },
            Self::Error(code) => Frame {
                kind: 3,
                payload: code.to_be_bytes().to_vec(),
            },
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Frame {
    pub kind: u16,
    pub payload: Vec<u8>,
}

#[derive(Debug, Eq, PartialEq)]
pub enum FrameError {
    Io(io::ErrorKind),
    BadMagic,
    UnsupportedVersion,
    ReservedNotZero,
    Oversized,
    BadMessage,
}

impl Frame {
    pub fn write_to(&self, mut out: impl Write) -> Result<(), FrameError> {
        if self.payload.len() > MAX_PAYLOAD {
            return Err(FrameError::Oversized);
        }
        out.write_all(&MAGIC)
            .and_then(|_| out.write_all(&VERSION.to_be_bytes()))
            .and_then(|_| out.write_all(&self.kind.to_be_bytes()))
            .and_then(|_| out.write_all(&[0, 0]))
            .and_then(|_| out.write_all(&(self.payload.len() as u32).to_be_bytes()))
            .and_then(|_| out.write_all(&self.payload))
            .map_err(|e| FrameError::Io(e.kind()))
    }

    pub fn read_from(mut input: impl Read) -> Result<Self, FrameError> {
        let mut header = [0u8; HEADER_LEN];
        input
            .read_exact(&mut header)
            .map_err(|e| FrameError::Io(e.kind()))?;
        if header[..4] != MAGIC {
            return Err(FrameError::BadMagic);
        }
        if u16::from_be_bytes([header[4], header[5]]) != VERSION {
            return Err(FrameError::UnsupportedVersion);
        }
        if header[8] != 0 || header[9] != 0 {
            return Err(FrameError::ReservedNotZero);
        }
        let len = u32::from_be_bytes(header[10..14].try_into().expect("fixed header")) as usize;
        if len > MAX_PAYLOAD {
            return Err(FrameError::Oversized);
        }
        let mut payload = vec![0; len];
        input
            .read_exact(&mut payload)
            .map_err(|e| FrameError::Io(e.kind()))?;
        Ok(Self {
            kind: u16::from_be_bytes([header[6], header[7]]),
            payload,
        })
    }
}

/// Read/write halves supplied by the launching supervisor, not obtained from peer data.
/// Keeping this constructor explicit prevents accidental listener/PID-based endpoint creation.
pub struct InheritedChannel<R, W> {
    reader: R,
    writer: W,
}
impl<R: Read, W: Write> InheritedChannel<R, W> {
    pub fn from_supervisor(reader: R, writer: W) -> Self {
        Self { reader, writer }
    }
    pub fn receive(&mut self) -> Result<Frame, FrameError> {
        Frame::read_from(&mut self.reader)
    }
    pub fn send(&mut self, frame: &Frame) -> Result<(), FrameError> {
        frame.write_to(&mut self.writer)?;
        self.writer.flush().map_err(|e| FrameError::Io(e.kind()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn round_trip_frame() {
        let f = Frame {
            kind: 7,
            payload: b"session metadata".to_vec(),
        };
        let mut bytes = Vec::new();
        f.write_to(&mut bytes).unwrap();
        assert_eq!(Frame::read_from(bytes.as_slice()).unwrap(), f);
    }
    #[test]
    fn channel_preserves_frame_boundaries_and_rejects_truncated_tail() {
        let first = Frame {
            kind: 1,
            payload: vec![9; MAX_PAYLOAD],
        };
        let second = Frame {
            kind: 2,
            payload: vec![42],
        };
        let mut encoded = Vec::new();
        first.write_to(&mut encoded).unwrap();
        second.write_to(&mut encoded).unwrap();
        encoded.pop();
        let mut mirrored = Vec::new();
        let mut transport = InheritedChannel::from_supervisor(encoded.as_slice(), &mut mirrored);
        assert_eq!(transport.receive(), Ok(first.clone()));
        assert_eq!(
            transport.receive(),
            Err(FrameError::Io(io::ErrorKind::UnexpectedEof))
        );
        transport.send(&first).unwrap();
        assert_eq!(Frame::read_from(mirrored.as_slice()), Ok(first));
    }
    #[test]
    fn rejects_oversized_before_write() {
        let f = Frame {
            kind: 1,
            payload: vec![0; MAX_PAYLOAD + 1],
        };
        assert_eq!(f.write_to(Vec::new()), Err(FrameError::Oversized));
    }
    #[test]
    fn rejects_bad_magic_version_reserved_and_oversized_length() {
        let mut b = vec![0; HEADER_LEN];
        b[..4].copy_from_slice(b"NOPE");
        assert_eq!(Frame::read_from(b.as_slice()), Err(FrameError::BadMagic));
        b[..4].copy_from_slice(&MAGIC);
        b[4..6].copy_from_slice(&2u16.to_be_bytes());
        assert_eq!(
            Frame::read_from(b.as_slice()),
            Err(FrameError::UnsupportedVersion)
        );
        b[4..6].copy_from_slice(&VERSION.to_be_bytes());
        b[8] = 1;
        assert_eq!(
            Frame::read_from(b.as_slice()),
            Err(FrameError::ReservedNotZero)
        );
        b[8] = 0;
        b[10..14].copy_from_slice(&((MAX_PAYLOAD as u32) + 1).to_be_bytes());
        assert_eq!(Frame::read_from(b.as_slice()), Err(FrameError::Oversized));
    }
}
