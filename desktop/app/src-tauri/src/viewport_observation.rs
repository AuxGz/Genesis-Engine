//! Versioned adapter for the bounded, committed SI snapshot used by the desktop.
//! This is intentionally CPU-staged. It is not the native GPU frame interface.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;

pub const SNAPSHOT_LIMIT: usize = 100;
const MAX_REVISION: u64 = 9_007_199_254_740_991;

#[derive(Debug, Serialize)]
pub struct ViewportObservation {
    version: u32,
    session_id: String,
    tick: String,
    revision: String,
    bounds_m: Bounds,
    truncated: bool,
    particles: Vec<Particle>,
}

#[derive(Debug, Serialize)]
struct Bounds {
    min: [f64; 3],
    max: [f64; 3],
}

#[derive(Debug, Deserialize, Serialize)]
struct Particle {
    entity_id: String,
    position_m: [f64; 3],
    radius_m: f64,
}

#[derive(Deserialize)]
struct WireEnvelope {
    schema_version: u32,
    ok: bool,
    session_id: String,
    tick: String,
    revision: u64,
    data: WireSnapshot,
}

#[derive(Deserialize)]
struct WireSnapshot {
    unit: String,
    world_extent_m: [f64; 3],
    count: usize,
    selection_method: String,
    truncated: bool,
    particles: Vec<Particle>,
}

pub fn canonical_decimal(input: &str) -> Option<u64> {
    if input.is_empty() || input.len() > 20 {
        return None;
    }
    let value = input.parse::<u64>().ok()?;
    (value.to_string() == input).then_some(value)
}

pub fn valid_session_id(session: &str) -> bool {
    session
        .strip_prefix('s')
        .and_then(canonical_decimal)
        .is_some_and(|id| id > 0)
}

pub fn valid_revision(revision: u64) -> bool {
    (1..=MAX_REVISION).contains(&revision)
}

pub fn decode_snapshot(
    value: serde_json::Value,
    expected_session: &str,
    min_revision: u64,
) -> Result<ViewportObservation, &'static str> {
    if !valid_session_id(expected_session) || !valid_revision(min_revision) {
        return Err("Invalid viewport snapshot request");
    }
    let wire: WireEnvelope =
        serde_json::from_value(value).map_err(|_| "Malformed snapshot envelope")?;
    if wire.schema_version != 1
        || !wire.ok
        || wire.session_id != expected_session
        || canonical_decimal(&wire.tick).is_none()
        || !valid_revision(wire.revision)
        || wire.revision < min_revision
    {
        return Err("Stale or incompatible snapshot");
    }
    let data = wire.data;
    if data.unit != "m"
        || data.count != data.particles.len()
        || data.count > SNAPSHOT_LIMIT
        || !data
            .world_extent_m
            .iter()
            .all(|v| v.is_finite() && *v > 0.0)
        || if data.truncated {
            data.count != SNAPSHOT_LIMIT || data.selection_method != "bounded_prefix"
        } else {
            data.selection_method != "all"
        }
    {
        return Err("Invalid snapshot bounds or selection");
    }
    let mut ids = HashSet::with_capacity(data.count);
    for p in &data.particles {
        let Some((slot, generation)) = p.entity_id.split_once(':') else {
            return Err("Invalid particle identity");
        };
        let slot = canonical_decimal(slot).and_then(|n| u32::try_from(n).ok());
        let generation = canonical_decimal(generation).and_then(|n| u32::try_from(n).ok());
        if slot.is_none() || !generation.is_some_and(|n| n > 0) || !ids.insert(p.entity_id.as_str())
        {
            return Err("Invalid or duplicate particle identity");
        }
        if !p.radius_m.is_finite()
            || p.radius_m <= 0.0
            || p.position_m
                .iter()
                .zip(data.world_extent_m)
                .any(|(&v, max)| !v.is_finite() || v < 0.0 || v > max)
        {
            return Err("Invalid particle geometry");
        }
    }
    Ok(ViewportObservation {
        version: 1,
        session_id: wire.session_id,
        tick: wire.tick,
        revision: wire.revision.to_string(),
        bounds_m: Bounds {
            min: [0.0; 3],
            max: data.world_extent_m,
        },
        truncated: data.truncated,
        particles: data.particles,
    })
}
