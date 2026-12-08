//! Bounded scheduler/intervention snapshot metadata. JSON payload is a standalone
//! logical section (not a full checkpoint container); label section `event_state`
//! in the checkpoint manifest. Canonical bytes use serde_json struct field order.
use serde::{Deserialize, Serialize};

pub const MAX_EVENTS: usize = 4096;
pub const MAX_BYTES: usize = 1_048_576;
pub const MAX_ACTOR_BYTES: usize = 128;
pub const MAX_ACTION_BYTES: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotionMode {
    Standard,
    Particle,
    StokesReflection,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InterventionEvent {
    pub revision: u64,
    pub tick: u64,
    pub actor: String,
    pub action: String,
    /// Numeric audit values only; all values must be finite.
    pub audit_values: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SchedulerSnapshot {
    pub revision: u64,
    pub tick: u64,
    pub field_due_count: u64,
    pub motion_mode: MotionMode,
    pub interventions: Vec<InterventionEvent>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SnapshotError {
    TooLarge,
    TooManyEvents,
    InvalidRevision,
    InvalidEvent,
    InvalidJson,
    NonCanonical,
}

impl SchedulerSnapshot {
    pub fn validate(&self) -> Result<(), SnapshotError> {
        if self.interventions.len() > MAX_EVENTS {
            return Err(SnapshotError::TooManyEvents);
        }
        let mut prev = 0;
        for event in &self.interventions {
            if event.revision == 0
                || event.revision > self.revision
                || event.revision <= prev
                || event.tick > self.tick
                || event.actor.is_empty()
                || event.actor.len() > MAX_ACTOR_BYTES
                || event.actor.chars().any(char::is_control)
                || event.action.is_empty()
                || event.action.len() > MAX_ACTION_BYTES
                || event.action.chars().any(char::is_control)
                || event.audit_values.iter().any(|v| !v.is_finite())
            {
                return Err(SnapshotError::InvalidEvent);
            }
            prev = event.revision;
        }
        Ok(())
    }
    pub fn encode(&self) -> Result<Vec<u8>, SnapshotError> {
        self.validate()?;
        let bytes = serde_json::to_vec(self).map_err(|_| SnapshotError::InvalidJson)?;
        if bytes.len() > MAX_BYTES {
            return Err(SnapshotError::TooLarge);
        }
        Ok(bytes)
    }
    pub fn decode(bytes: &[u8]) -> Result<Self, SnapshotError> {
        if bytes.is_empty() || bytes.len() > MAX_BYTES {
            return Err(SnapshotError::TooLarge);
        }
        let snapshot: Self =
            serde_json::from_slice(bytes).map_err(|_| SnapshotError::InvalidJson)?;
        snapshot.validate()?;
        if snapshot.encode()?.as_slice() != bytes {
            return Err(SnapshotError::NonCanonical);
        }
        Ok(snapshot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> SchedulerSnapshot {
        SchedulerSnapshot {
            revision: 3,
            tick: 12,
            field_due_count: 4,
            motion_mode: MotionMode::StokesReflection,
            interventions: vec![InterventionEvent {
                revision: 2,
                tick: 8,
                actor: "operator".into(),
                action: "pause".into(),
                audit_values: vec![1.25, 0.0],
            }],
        }
    }
    #[test]
    fn canonical_roundtrip_event_state_section() {
        let s = fixture();
        let bytes = s.encode().unwrap();
        assert_eq!(SchedulerSnapshot::decode(&bytes).unwrap(), s);
        assert_eq!(bytes, s.encode().unwrap());
    }
    #[test]
    fn rejects_revision_tick_and_nonfinite_audit_values() {
        let mut s = fixture();
        s.revision = 1;
        assert_eq!(s.validate(), Err(SnapshotError::InvalidEvent));
        let mut s = fixture();
        s.interventions[0].tick = 13;
        assert_eq!(s.validate(), Err(SnapshotError::InvalidEvent));
        let mut s = fixture();
        s.interventions[0].audit_values[0] = f64::NAN;
        assert_eq!(s.validate(), Err(SnapshotError::InvalidEvent));
    }
    #[test]
    fn rejects_unbounded_or_noncanonical_input() {
        let mut s = fixture();
        s.interventions = vec![s.interventions[0].clone(); MAX_EVENTS + 1];
        assert_eq!(s.validate(), Err(SnapshotError::TooManyEvents));
        assert_eq!(
            SchedulerSnapshot::decode(b"{ \"revision\":3}"),
            Err(SnapshotError::InvalidJson)
        );
    }
}
