//! Bounded logical entity section codec prerequisite for ADR 0010 `genesis-logical-v1`.
//! This is only the entities-section payload; it is not a complete checkpoint or restore path.
use crate::arena::Handle;

pub const MAX_ENTITY_RECORDS: usize = 1_000_000;
const HEADER_BYTES: usize = 4;
const RECORD_BYTES: usize = 40;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EntityRecord {
    pub handle: Handle,
    pub position: [f32; 3],
    pub velocity: [f32; 3],
    pub radius: f32,
    pub mass: f32,
}

fn validate(record: &EntityRecord) -> Result<(), String> {
    if record.handle.generation == 0 {
        return Err("invalid entity generation".into());
    }
    if record
        .position
        .iter()
        .chain(record.velocity.iter())
        .chain([&record.radius, &record.mass])
        .any(|v| !v.is_finite())
    {
        return Err("non-finite entity value".into());
    }
    if record.radius <= 0.0 || record.mass <= 0.0 {
        return Err("invalid entity radius or mass".into());
    }
    Ok(())
}

/// Encode count (u32 LE) then sorted records: slot, generation (u32 LE), eight f32 LE.
pub fn encode(records: &[EntityRecord]) -> Result<Vec<u8>, String> {
    if records.len() > MAX_ENTITY_RECORDS {
        return Err("entity count exceeds limit".into());
    }
    let capacity = HEADER_BYTES
        .checked_add(
            records
                .len()
                .checked_mul(RECORD_BYTES)
                .ok_or("entity payload size overflow")?,
        )
        .ok_or("entity payload size overflow")?;
    let mut sorted = records.to_vec();
    for record in &sorted {
        validate(record)?;
    }
    sorted.sort_by_key(|r| (r.handle.slot, r.handle.generation));
    if sorted
        .windows(2)
        .any(|pair| pair[0].handle.slot == pair[1].handle.slot)
    {
        return Err("duplicate live handle identity".into());
    }
    let mut bytes = Vec::with_capacity(capacity);
    bytes.extend_from_slice(&(sorted.len() as u32).to_le_bytes());
    for r in sorted {
        bytes.extend_from_slice(&r.handle.slot.to_le_bytes());
        bytes.extend_from_slice(&r.handle.generation.to_le_bytes());
        for value in r
            .position
            .into_iter()
            .chain(r.velocity)
            .chain([r.radius, r.mass])
        {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(bytes)
}

pub fn decode(bytes: &[u8]) -> Result<Vec<EntityRecord>, String> {
    if bytes.len() < HEADER_BYTES {
        return Err("truncated entity payload header".into());
    }
    let count = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
    if count > MAX_ENTITY_RECORDS {
        return Err("entity count exceeds limit".into());
    }
    let expected = HEADER_BYTES
        .checked_add(
            count
                .checked_mul(RECORD_BYTES)
                .ok_or("entity payload size overflow")?,
        )
        .ok_or("entity payload size overflow")?;
    if bytes.len() != expected {
        return Err("entity payload length mismatch".into());
    }
    let mut prior: Option<u32> = None;
    // Validate every mapping and record before allocating the decoded record array.
    for chunk in bytes[HEADER_BYTES..].as_chunks::<RECORD_BYTES>().0 {
        let u32_at = |offset| u32::from_le_bytes(chunk[offset..offset + 4].try_into().unwrap());
        let f32_at = |offset| f32::from_le_bytes(chunk[offset..offset + 4].try_into().unwrap());
        let handle = Handle {
            slot: u32_at(0),
            generation: u32_at(4),
        };
        let identity = handle.slot;
        if prior.is_some_and(|p| p >= identity) {
            return Err("duplicate or unordered live handle identity".into());
        }
        prior = Some(identity);
        let record = EntityRecord {
            handle,
            position: [f32_at(8), f32_at(12), f32_at(16)],
            velocity: [f32_at(20), f32_at(24), f32_at(28)],
            radius: f32_at(32),
            mass: f32_at(36),
        };
        validate(&record)?;
    }
    let mut records = Vec::with_capacity(count);
    for chunk in bytes[HEADER_BYTES..].as_chunks::<RECORD_BYTES>().0 {
        let u32_at = |offset| u32::from_le_bytes(chunk[offset..offset + 4].try_into().unwrap());
        let f32_at = |offset| f32::from_le_bytes(chunk[offset..offset + 4].try_into().unwrap());
        records.push(EntityRecord {
            handle: Handle {
                slot: u32_at(0),
                generation: u32_at(4),
            },
            position: [f32_at(8), f32_at(12), f32_at(16)],
            velocity: [f32_at(20), f32_at(24), f32_at(28)],
            radius: f32_at(32),
            mass: f32_at(36),
        });
    }
    Ok(records)
}
