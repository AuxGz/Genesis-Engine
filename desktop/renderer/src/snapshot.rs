use serde::Deserialize;

pub const MAX_PARTICLES: usize = 100_000;
pub const MAX_SNAPSHOT_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Snapshot {
    pub tick: String,
    pub revision: u64,
    #[serde(deserialize_with = "Deserialize::deserialize")]
    pub selection: Option<String>,
    pub truncated: bool,
    pub particles: Vec<Particle>,
}

#[derive(Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Particle {
    pub id: String,
    pub position_m: [f64; 3],
    pub radius_m: f64,
}

#[derive(Debug, PartialEq)]
pub enum SnapshotError {
    TooLarge,
    InvalidJson,
    InvalidTick,
    TooManyParticles,
    InvalidParticle,
}

pub fn parse_snapshot(bytes: &[u8]) -> Result<Snapshot, SnapshotError> {
    if bytes.len() > MAX_SNAPSHOT_BYTES {
        return Err(SnapshotError::TooLarge);
    }
    let snapshot: Snapshot =
        serde_json::from_slice(bytes).map_err(|_| SnapshotError::InvalidJson)?;
    if snapshot.tick.is_empty() || !snapshot.tick.bytes().all(|b| b.is_ascii_digit()) {
        return Err(SnapshotError::InvalidTick);
    }
    if snapshot.particles.len() > MAX_PARTICLES {
        return Err(SnapshotError::TooManyParticles);
    }
    if snapshot.selection.as_ref().is_some_and(String::is_empty)
        || snapshot.particles.iter().any(|p| {
            p.id.is_empty()
                || !p.radius_m.is_finite()
                || p.radius_m <= 0.0
                || p.position_m.iter().any(|v| !v.is_finite())
        })
    {
        return Err(SnapshotError::InvalidParticle);
    }
    Ok(snapshot)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn accepts_exact_provisional_actual_state_shape() {
        let raw = br#"{"tick":"18446744073709551615","revision":7,"selection":"e-1","truncated":false,"particles":[{"id":"e-1","position_m":[1.25,-2.0,0.0],"radius_m":0.5}]}"#;
        let parsed = parse_snapshot(raw).unwrap();
        assert_eq!(parsed.tick, "18446744073709551615");
        assert_eq!(parsed.revision, 7);
        assert_eq!(parsed.selection.as_deref(), Some("e-1"));
        assert_eq!(parsed.particles[0].id, "e-1");
        assert_eq!(parsed.particles[0].position_m, [1.25, -2.0, 0.0]);
        assert_eq!(parsed.particles[0].radius_m, 0.5);
        assert!(!parsed.truncated);
    }
    #[test]
    fn rejects_bad_contract_and_values() {
        for raw in [
            br#"{"tick":1,"revision":0,"selection":null,"truncated":false,"particles":[]}"#.as_slice(),
            br#"{"tick":"1x","revision":0,"selection":null,"truncated":false,"particles":[]}"#,
            br#"{"tick":"1","revision":0,"selection":null,"truncated":false,"particles":[{"id":"x","position_m":[0,0,0],"radius_m":0}]}"#,
            br#"{"tick":"1","revision":0,"selection":null,"truncated":false,"particles":[{"id":"x","position_m":[0,0,0],"radius_m":-1}]}"#,
            br#"{"tick":"1","revision":0,"truncated":false,"particles":[]}"#,
            br#"{"tick":"1","revision":0,"selection":null,"truncated":false,"particles":[],"extra":0}"#,
        ] { assert!(parse_snapshot(raw).is_err()); }
    }
    #[test]
    fn rejects_oversized_input() {
        assert_eq!(
            parse_snapshot(&vec![b' '; MAX_SNAPSHOT_BYTES + 1]),
            Err(SnapshotError::TooLarge)
        );
    }
}
