//! Particle checkpoint facade over canonical logical entity records.
//! Shares `genesis-logical-v1` entity bytes; does not define another section format.

pub use crate::checkpoint_entities::{EntityRecord as ParticleRecord, MAX_ENTITY_RECORDS};

/// Encode live particle records using the canonical entity section codec.
pub fn encode(records: &[ParticleRecord]) -> Result<Vec<u8>, String> {
    crate::checkpoint_entities::encode(records)
}

/// Validate the complete payload before allocating decoded particle records.
pub fn decode(bytes: &[u8]) -> Result<Vec<ParticleRecord>, String> {
    crate::checkpoint_entities::decode(bytes)
}
