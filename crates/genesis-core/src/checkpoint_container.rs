//! Bounded, I/O-agnostic M5 checkpoint framing and payload integrity verification.
use crate::checkpoint_header::{CheckpointHeader, HEADER_LEN, HeaderError, MAX_MANIFEST_LEN};
use crate::checkpoint_manifest::{CheckpointManifest, ManifestError};
use sha2::{Digest, Sha256};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContainerError {
    Header(HeaderError),
    Manifest(ManifestError),
    ManifestTooLarge,
    PayloadTooLarge,
    LengthOverflow,
    LengthMismatch { expected: usize, actual: usize },
    ChecksumMismatch,
}
impl fmt::Display for ContainerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for ContainerError {}
impl From<HeaderError> for ContainerError {
    fn from(e: HeaderError) -> Self {
        Self::Header(e)
    }
}
impl From<ManifestError> for ContainerError {
    fn from(e: ManifestError) -> Self {
        Self::Manifest(e)
    }
}

/// Encode validated manifest and payload into GENCP001 framing.
pub fn encode(
    manifest_json: &[u8],
    payload: &[u8],
    max_payload_len: u64,
) -> Result<Vec<u8>, ContainerError> {
    if manifest_json.is_empty()
        || manifest_json.len() > MAX_MANIFEST_LEN as usize
        || manifest_json.len() > u32::MAX as usize
    {
        return Err(ContainerError::ManifestTooLarge);
    }
    let parsed =
        CheckpointManifest::preflight(manifest_json, payload.len() as u64, max_payload_len)?;
    if parsed.payload_sha256 != digest(payload) {
        return Err(ContainerError::ChecksumMismatch);
    }
    let total = HEADER_LEN
        .checked_add(manifest_json.len())
        .and_then(|n| n.checked_add(payload.len()))
        .ok_or(ContainerError::LengthOverflow)?;
    let mut bytes = Vec::with_capacity(total);
    bytes.extend_from_slice(
        &CheckpointHeader {
            format_version: 1,
            manifest_len: manifest_json.len() as u32,
            payload_len: payload.len() as u64,
        }
        .encode(),
    );
    bytes.extend_from_slice(manifest_json);
    bytes.extend_from_slice(payload);
    Ok(bytes)
}

/// Validate all framing, manifest and checksum constraints before returning a payload borrow.
pub fn verify(bytes: &[u8], max_payload_len: u64) -> Result<(&[u8], &[u8]), ContainerError> {
    let header = CheckpointHeader::preflight(bytes, max_payload_len)?;
    if header.header.manifest_len == 0 {
        return Err(ContainerError::ManifestTooLarge);
    }
    let expected = usize::try_from(header.total_len).map_err(|_| ContainerError::LengthOverflow)?;
    if bytes.len() != expected {
        return Err(ContainerError::LengthMismatch {
            expected,
            actual: bytes.len(),
        });
    }
    let manifest_end = HEADER_LEN
        .checked_add(header.header.manifest_len as usize)
        .ok_or(ContainerError::LengthOverflow)?;
    let payload = &bytes[manifest_end..];
    let manifest = CheckpointManifest::preflight(
        &bytes[HEADER_LEN..manifest_end],
        header.header.payload_len,
        max_payload_len,
    )?;
    if manifest.payload_sha256 != digest(payload) {
        return Err(ContainerError::ChecksumMismatch);
    }
    Ok((&bytes[HEADER_LEN..manifest_end], payload))
}

pub fn digest(payload: &[u8]) -> String {
    format!("{:x}", Sha256::digest(payload))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn fixture(payload: &[u8]) -> Vec<u8> {
        let digest = digest(payload);
        let value = json!({
            "format_version":1,"payload_codec":"genesis-logical-v1","payload_length":payload.len(),"payload_sha256":digest,
            "engine_schema_version":"1","world_laws_version":"1","seed":"0","tick":"0",
            "config":serde_json::from_str::<serde_json::Value>(include_str!("../../../experiments/phase1-aquatic.json")).unwrap(),
            "generator":{"id":"g","version":"1","parameters":{}},
            "numerical_profile":{"id":"n","version":"1","determinism":"exact"},
            "counts":{"entities":0,"fields":0,"rng_streams":0,"interventions":0},
            "sections":[{"name":"entities","offset":0,"length":payload.len(),"count":0,"codec":"genesis-logical-v1"}]
        });
        serde_json::to_vec(&value).unwrap()
    }
    #[test]
    fn bounded_roundtrip_returns_borrowed_payload() {
        let payload = b"logical payload";
        let bytes = encode(&fixture(payload), payload, 1024).unwrap();
        let (_, decoded) = verify(&bytes, 1024).unwrap();
        assert_eq!(decoded, payload);
    }
    #[test]
    fn rejects_tampering_truncation_trailing_and_caps() {
        let payload = b"logical payload";
        let bytes = encode(&fixture(payload), payload, 1024).unwrap();
        let mut corrupt = bytes.clone();
        *corrupt.last_mut().unwrap() ^= 1;
        assert_eq!(
            verify(&corrupt, 1024),
            Err(ContainerError::ChecksumMismatch)
        );
        assert!(verify(&bytes[..bytes.len() - 1], 1024).is_err());
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(matches!(
            verify(&trailing, 1024),
            Err(ContainerError::LengthMismatch { .. })
        ));
        assert_eq!(
            verify(&bytes, 1),
            Err(ContainerError::Header(HeaderError::PayloadTooLarge))
        );
    }
}
