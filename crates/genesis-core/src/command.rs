use crate::SimError;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

pub const SCHEMA_VERSION: u32 = 1;
pub const SAFE_REVISION_MAX: u64 = 9_007_199_254_740_991;
pub const MAX_STEP_TICKS: u64 = 1_000_000;
pub const MAX_LIST_LIMIT: u32 = 100;
pub const MAX_RUN_WALL_MS: u32 = 60_000;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request<T> {
    pub schema_version: u32,
    pub request_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expected_revision: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actor: Option<String>,
    pub command: T,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Command {
    Create {
        config: serde_json::Value,
    },
    CreateSeeded {
        config: serde_json::Value,
    },
    CreateParticleMotion {
        config: serde_json::Value,
        mode: String,
    },
    CreateSeededParticleMotion {
        config: serde_json::Value,
        mode: String,
    },
    CheckpointRestore {
        name: String,
    },
    CheckpointSave {
        name: String,
    },
    Status,
    Step {
        ticks: u64,
    },
    DiagnosticGravityTick,
    Run {
        max_ticks: u64,
        #[serde(default)]
        max_wall_ms: Option<u32>,
    },
    Pause,
    Close,
    List {
        #[serde(default)]
        limit: Option<u32>,
        #[serde(default)]
        cursor: Option<String>,
    },
    Validate {
        #[serde(default)]
        checks: Option<Vec<String>>,
    },
    Metrics,
    FieldSummary {
        field: String,
    },
    FieldSample {
        field: String,
        positions_m: Vec<[f64; 3]>,
    },
    FieldRegion {
        field: String,
        min_m: [f64; 3],
        max_m: [f64; 3],
    },
    FieldTransfer {
        field: String,
        position_m: [f64; 3],
        amount_mol: f64,
        reason: String,
    },
    FieldSetTemperature {
        temperature_k: f64,
        reason: String,
    },
    FieldSetLight {
        surface_irradiance_w_m2: f64,
        attenuation_m_inv: f64,
        reason: String,
    },
    ParticleSpawn {
        position_m: [f64; 3],
        velocity_m_s: [f64; 3],
        radius_m: f64,
        mass_kg: f64,
    },
    ParticleSnapshot {
        limit: u32,
    },
    ParticleInspect {
        entity_id: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Response<T> {
    pub schema_version: u32,
    pub request_id: String,
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick: Option<DecimalTick>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub data: Option<T>,
    #[serde(default)]
    pub warnings: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<ErrorEnvelope>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct DecimalTick(pub u64);
impl Serialize for DecimalTick {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.0.to_string())
    }
}
impl<'de> Deserialize<'de> for DecimalTick {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = String::deserialize(deserializer)?;
        if value.is_empty()
            || (value.len() > 1 && value.starts_with('0'))
            || !value.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(serde::de::Error::custom(
                "tick must be canonical unsigned decimal string",
            ));
        }
        value.parse().map(Self).map_err(serde::de::Error::custom)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ErrorEnvelope {
    pub code: String,
    pub message: String,
    #[serde(default)]
    pub details: serde_json::Value,
    pub retryable: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandKind {
    Create,
    Read,
    Mutation,
}
impl Command {
    pub fn kind(&self) -> CommandKind {
        match self {
            Self::Create { .. }
            | Self::CreateSeeded { .. }
            | Self::CreateParticleMotion { .. }
            | Self::CreateSeededParticleMotion { .. }
            | Self::CheckpointRestore { .. } => CommandKind::Create,
            Self::Status
            | Self::List { .. }
            | Self::Validate { .. }
            | Self::Metrics
            | Self::FieldSummary { .. }
            | Self::FieldSample { .. }
            | Self::ParticleSnapshot { .. }
            | Self::ParticleInspect { .. } => CommandKind::Read,
            Self::FieldRegion { .. } => CommandKind::Read,
            Self::Step { .. }
            | Self::DiagnosticGravityTick
            | Self::Run { .. }
            | Self::Pause
            | Self::Close
            | Self::CheckpointSave { .. }
            | Self::ParticleSpawn { .. }
            | Self::FieldTransfer { .. }
            | Self::FieldSetTemperature { .. }
            | Self::FieldSetLight { .. } => CommandKind::Mutation,
        }
    }
}

impl<T> Request<T> {
    pub fn validate(&self) -> Result<(), SimError>
    where
        T: AsRef<Command>,
    {
        if self.schema_version != SCHEMA_VERSION {
            return Err(SimError::VersionMismatch);
        }
        if self.request_id.is_empty() {
            return Err(SimError::InvalidArgument(
                "request_id must not be empty".into(),
            ));
        }
        let command = self.command.as_ref();
        let creating = matches!(
            command,
            Command::Create { .. }
                | Command::CreateSeeded { .. }
                | Command::CreateParticleMotion { .. }
                | Command::CreateSeededParticleMotion { .. }
                | Command::CheckpointRestore { .. }
                | Command::List { .. }
        );
        if creating != self.session_id.is_none() {
            return Err(SimError::InvalidArgument(
                "session_id required except for create".into(),
            ));
        }
        if command.kind() == CommandKind::Mutation && self.expected_revision.is_none() {
            return Err(SimError::InvalidArgument(
                "expected_revision required for writes".into(),
            ));
        }
        if command.kind() != CommandKind::Mutation && self.expected_revision.is_some() {
            return Err(SimError::InvalidArgument(
                "expected_revision only valid for writes".into(),
            ));
        }
        if command.kind() == CommandKind::Mutation
            && self.actor.as_deref().is_none_or(str::is_empty)
        {
            return Err(SimError::InvalidArgument(
                "actor required for writes".into(),
            ));
        }
        if self.actor.as_ref().is_some_and(String::is_empty) {
            return Err(SimError::InvalidArgument("actor must not be empty".into()));
        }
        command.validate()
    }
}
impl AsRef<Command> for Command {
    fn as_ref(&self) -> &Command {
        self
    }
}

impl Command {
    pub fn validate(&self) -> Result<(), SimError> {
        match self {
            Self::Step { ticks } if *ticks == 0 || *ticks > MAX_STEP_TICKS => {
                Err(SimError::LimitExceeded)
            }
            Self::CreateParticleMotion { mode, .. } | Self::CreateSeededParticleMotion { mode, .. } if !matches!(mode.as_str(), "gravity_reflection" | "stokes_reflection" | "stokes_position_contacts") => Err(SimError::InvalidArgument("unsupported particle motion mode".into())),
            Self::Run {
                max_ticks,
                max_wall_ms,
            } if *max_ticks == 0
                || *max_ticks > MAX_STEP_TICKS
                || max_wall_ms.is_some_and(|v| v == 0 || v > MAX_RUN_WALL_MS) =>
            {
                Err(SimError::LimitExceeded)
            }
            Self::List { limit, cursor }
                if limit.is_some_and(|v| v == 0 || v > MAX_LIST_LIMIT)
                    || cursor.as_ref().is_some_and(String::is_empty) =>
            {
                Err(SimError::LimitExceeded)
            }
            Self::ParticleSnapshot { limit } if *limit == 0 || *limit > MAX_LIST_LIMIT => Err(SimError::LimitExceeded),
            Self::ParticleInspect { entity_id } if entity_id.is_empty() || entity_id.len() > 64 => Err(SimError::InvalidArgument("invalid entity_id".into())),
            Self::Validate { checks }
                if checks
                    .as_ref()
                    .is_some_and(|v| v.iter().any(String::is_empty)) =>
            {
                Err(SimError::InvalidArgument(
                    "validation check names must not be empty".into(),
                ))
            }
            Self::ParticleSpawn {
                position_m,
                velocity_m_s,
                radius_m,
                mass_kg,
            } if position_m
                .iter()
                .chain(velocity_m_s)
                .any(|v| !v.is_finite())
                || !radius_m.is_finite()
                || *radius_m <= 0.0
                || !mass_kg.is_finite()
                || *mass_kg <= 0.0 =>
            {
                Err(SimError::InvalidArgument(
                    "particle values must be finite; radius and mass positive".into(),
                ))
            }
            Self::FieldSummary { field } if field.is_empty() => Err(SimError::InvalidArgument("field must not be empty".into())),
            Self::FieldSample { field, .. } if field.is_empty() => Err(SimError::InvalidArgument("field must not be empty".into())),
            Self::FieldSample { positions_m, .. } if !(1..=100).contains(&positions_m.len()) => Err(SimError::LimitExceeded),
            Self::FieldSample { positions_m, .. } if positions_m.iter().flatten().any(|v| !v.is_finite()) => Err(SimError::InvalidArgument("sample positions must be finite".into())),
            Self::FieldRegion { field, min_m, max_m } if field.is_empty() || field != "tracer" || min_m.iter().chain(max_m.iter()).any(|v| !v.is_finite()) || (0..3).any(|i| min_m[i] >= max_m[i]) => Err(SimError::InvalidArgument("field region requires tracer and finite ordered min_m/max_m bounds".into())),
            Self::FieldTransfer { field, position_m, amount_mol, reason } if field != "tracer" || position_m.iter().any(|v| !v.is_finite()) || !amount_mol.is_finite() || *amount_mol == 0.0 || reason.trim().is_empty() || reason.len() > 256 => Err(SimError::InvalidArgument("tracer transfer requires finite position, finite nonzero amount, and non-empty reason of at most 256 bytes".into())),
            Self::FieldSetTemperature { temperature_k, reason } if !temperature_k.is_finite() || !(0.0..=1000.0).contains(temperature_k) || reason.trim().is_empty() || reason.len() > 256 => Err(SimError::InvalidArgument("temperature must be in [0, 1000] K and reason non-empty, at most 256 bytes".into())),
            Self::FieldSetLight { surface_irradiance_w_m2, attenuation_m_inv, reason } if !surface_irradiance_w_m2.is_finite() || !(0.0..=1.0e9).contains(surface_irradiance_w_m2) || !attenuation_m_inv.is_finite() || !(0.0..=1.0e6).contains(attenuation_m_inv) || reason.trim().is_empty() || reason.len() > 256 => Err(SimError::InvalidArgument("light irradiance must be in [0, 1e9] W/m2, attenuation in [0, 1e6] m^-1, and reason non-empty, at most 256 bytes".into())),
            _ => Ok(()),
        }
    }
}

pub fn checked_revision_increment(revision: u64) -> Result<u64, SimError> {
    if revision > SAFE_REVISION_MAX {
        return Err(SimError::LimitExceeded);
    }
    revision
        .checked_add(1)
        .filter(|next| *next <= SAFE_REVISION_MAX)
        .ok_or(SimError::LimitExceeded)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn write(command: Command, revision: u64) -> Request<Command> {
        Request {
            schema_version: 1,
            request_id: "r1".into(),
            session_id: Some("s1".into()),
            expected_revision: Some(revision),
            actor: Some("agent:test".into()),
            command,
        }
    }
    #[test]
    fn ticks_serialize_as_decimal_strings() {
        assert_eq!(
            serde_json::to_string(&DecimalTick(u64::MAX)).unwrap(),
            format!("\"{}\"", u64::MAX)
        );
        assert!(serde_json::from_str::<DecimalTick>("12").is_err());
    }
    #[test]
    fn tracer_transfer_requires_bounded_audit_reason_and_finite_nonzero_amount() {
        let valid = Command::FieldTransfer {
            field: "tracer".into(),
            position_m: [0.0; 3],
            amount_mol: 1.0,
            reason: "experiment intervention".into(),
        };
        assert!(valid.validate().is_ok());
        for (amount_mol, reason) in [
            (0.0, "reason".to_string()),
            (f64::NAN, "reason".to_string()),
            (1.0, String::new()),
            (1.0, "x".repeat(257)),
        ] {
            assert!(
                Command::FieldTransfer {
                    field: "tracer".into(),
                    position_m: [0.0; 3],
                    amount_mol,
                    reason,
                }
                .validate()
                .is_err()
            );
        }
    }

    #[test]
    fn checked_revisions_reject_unsafe_values_and_overflow() {
        assert_eq!(
            checked_revision_increment(SAFE_REVISION_MAX - 1),
            Ok(SAFE_REVISION_MAX)
        );
        assert!(checked_revision_increment(SAFE_REVISION_MAX).is_err());
        assert!(checked_revision_increment(u64::MAX).is_err());
    }
    #[test]
    fn write_requires_actor_and_revision_and_enforces_bounds() {
        assert!(write(Command::Step { ticks: 10 }, 2).validate().is_ok());
        assert!(write(Command::Step { ticks: 0 }, 2).validate().is_err());
        assert!(
            write(
                Command::Step {
                    ticks: MAX_STEP_TICKS + 1
                },
                2
            )
            .validate()
            .is_err()
        );
        let mut request = write(Command::Pause, 2);
        request.actor = None;
        assert!(request.validate().is_err());
    }
    #[test]
    fn create_and_read_have_correct_envelope_requirements() {
        let create = Request {
            schema_version: 1,
            request_id: "r".into(),
            session_id: None,
            expected_revision: None,
            actor: None,
            command: Command::Create {
                config: serde_json::json!({}),
            },
        };
        assert!(create.validate().is_ok());
        let status = Request {
            schema_version: 1,
            request_id: "r".into(),
            session_id: Some("s".into()),
            expected_revision: None,
            actor: None,
            command: Command::Status,
        };
        assert!(status.validate().is_ok());
    }
    #[test]
    fn unknown_schema_and_oversized_list_rejected() {
        let mut request = write(Command::Close, 1);
        request.schema_version = 2;
        assert!(matches!(request.validate(), Err(SimError::VersionMismatch)));
        assert!(
            Command::List {
                limit: Some(MAX_LIST_LIMIT + 1),
                cursor: None
            }
            .validate()
            .is_err()
        );
    }
}
