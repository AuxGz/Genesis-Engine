//! Fixed M5 checkpoint framing preflight. This header does not authenticate data
//! or verify a payload checksum; it is not persistence or restore support.

pub const HEADER_LEN: usize = 24;
pub const MAGIC: [u8; 8] = *b"GENCP001";
pub const FORMAT_VERSION: u32 = 1;
pub const MAX_MANIFEST_LEN: u32 = 65_536;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CheckpointHeader {
    pub format_version: u32,
    pub manifest_len: u32,
    pub payload_len: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Preflight {
    pub header: CheckpointHeader,
    pub total_len: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeaderError {
    Truncated,
    InvalidMagic,
    UnsupportedVersion(u32),
    ManifestTooLarge,
    PayloadTooLarge,
    LengthOverflow,
    LengthMismatch { expected: u64, actual: u64 },
}

impl CheckpointHeader {
    pub fn encode(self) -> [u8; HEADER_LEN] {
        let mut bytes = [0; HEADER_LEN];
        bytes[..8].copy_from_slice(&MAGIC);
        bytes[8..12].copy_from_slice(&self.format_version.to_le_bytes());
        bytes[12..16].copy_from_slice(&self.manifest_len.to_le_bytes());
        bytes[16..24].copy_from_slice(&self.payload_len.to_le_bytes());
        bytes
    }

    pub fn decode(bytes: &[u8]) -> Result<Preflight, HeaderError> {
        if bytes.len() < HEADER_LEN {
            return Err(HeaderError::Truncated);
        }
        if bytes[..8] != MAGIC {
            return Err(HeaderError::InvalidMagic);
        }
        let format_version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        if format_version != FORMAT_VERSION {
            return Err(HeaderError::UnsupportedVersion(format_version));
        }
        let header = Self {
            format_version,
            manifest_len: u32::from_le_bytes(bytes[12..16].try_into().unwrap()),
            payload_len: u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
        };
        let total_len = (HEADER_LEN as u64)
            .checked_add(u64::from(header.manifest_len))
            .and_then(|n| n.checked_add(header.payload_len))
            .ok_or(HeaderError::LengthOverflow)?;
        Ok(Preflight { header, total_len })
    }

    pub fn preflight(bytes: &[u8], max_payload_len: u64) -> Result<Preflight, HeaderError> {
        let result = Self::decode(bytes)?;
        if result.header.manifest_len > MAX_MANIFEST_LEN {
            return Err(HeaderError::ManifestTooLarge);
        }
        if result.header.payload_len > max_payload_len {
            return Err(HeaderError::PayloadTooLarge);
        }
        Ok(result)
    }

    pub fn preflight_with_len(
        bytes: &[u8],
        max_payload_len: u64,
        actual_len: u64,
    ) -> Result<Preflight, HeaderError> {
        let result = Self::preflight(bytes, max_payload_len)?;
        if result.total_len != actual_len {
            return Err(HeaderError::LengthMismatch {
                expected: result.total_len,
                actual: actual_len,
            });
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_exact_little_endian_header_bytes() {
        let header = CheckpointHeader {
            format_version: 1,
            manifest_len: 0x1234,
            payload_len: 0x0102_0304_0506_0708,
        };
        assert_eq!(
            header.encode(),
            [
                b'G', b'E', b'N', b'C', b'P', b'0', b'0', b'1', 1, 0, 0, 0, 0x34, 0x12, 0, 0, 8, 7,
                6, 5, 4, 3, 2, 1
            ]
        );
    }

    #[test]
    fn decodes_header_and_preflights_total() {
        let raw = [
            b'G', b'E', b'N', b'C', b'P', b'0', b'0', b'1', 1, 0, 0, 0, 3, 0, 0, 0, 5, 0, 0, 0, 0,
            0, 0, 0,
        ];
        let decoded = CheckpointHeader::decode(&raw).unwrap();
        assert_eq!(
            decoded.header,
            CheckpointHeader {
                format_version: 1,
                manifest_len: 3,
                payload_len: 5
            }
        );
        assert_eq!(decoded.total_len, 32);
    }

    #[test]
    fn rejects_truncated_header() {
        assert_eq!(
            CheckpointHeader::decode(&[0; 23]),
            Err(HeaderError::Truncated)
        );
    }

    #[test]
    fn rejects_wrong_magic_and_incompatible_version() {
        let mut raw = CheckpointHeader {
            format_version: 1,
            manifest_len: 0,
            payload_len: 0,
        }
        .encode();
        raw[0] = 0;
        assert_eq!(
            CheckpointHeader::decode(&raw),
            Err(HeaderError::InvalidMagic)
        );
        raw[0] = b'G';
        raw[8] = 2;
        assert_eq!(
            CheckpointHeader::decode(&raw),
            Err(HeaderError::UnsupportedVersion(2))
        );
    }

    #[test]
    fn rejects_manifest_and_payload_caps_before_payload_allocation() {
        let mut raw = CheckpointHeader {
            format_version: 1,
            manifest_len: 65_537,
            payload_len: 0,
        }
        .encode();
        assert_eq!(
            CheckpointHeader::preflight(&raw, 10),
            Err(HeaderError::ManifestTooLarge)
        );
        raw = CheckpointHeader {
            format_version: 1,
            manifest_len: 1,
            payload_len: 11,
        }
        .encode();
        assert_eq!(
            CheckpointHeader::preflight(&raw, 10),
            Err(HeaderError::PayloadTooLarge)
        );
    }

    #[test]
    fn rejects_checked_total_overflow_and_wrong_actual_length() {
        let raw = CheckpointHeader {
            format_version: 1,
            manifest_len: 1,
            payload_len: u64::MAX,
        }
        .encode();
        assert_eq!(
            CheckpointHeader::preflight(&raw, u64::MAX),
            Err(HeaderError::LengthOverflow)
        );
        let raw = CheckpointHeader {
            format_version: 1,
            manifest_len: 1,
            payload_len: 2,
        }
        .encode();
        assert_eq!(
            CheckpointHeader::preflight_with_len(&raw, 10, 26),
            Err(HeaderError::LengthMismatch {
                expected: 27,
                actual: 26
            })
        );
    }
}
