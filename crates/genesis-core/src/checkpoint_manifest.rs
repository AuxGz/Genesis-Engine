//! Bounded checkpoint manifest DTO and allocation-free structural preflight.
use serde::Deserialize;
use std::collections::BTreeSet;

pub const MAX_SECTIONS: usize = 16;
pub const MAX_IDENTIFIER_LEN: usize = 128;
pub const CODEC: &str = "genesis-logical-v1";

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckpointManifest {
    pub format_version: u32,
    pub payload_codec: String,
    pub payload_length: u64,
    pub payload_sha256: String,
    pub engine_schema_version: String,
    pub world_laws_version: String,
    pub seed: String,
    pub tick: String,
    pub config: serde_json::Value,
    pub generator: Generator,
    pub numerical_profile: NumericalProfile,
    pub counts: Counts,
    pub sections: Vec<Section>,
}
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Generator {
    pub id: String,
    pub version: String,
    pub parameters: serde_json::Value,
}
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NumericalProfile {
    pub id: String,
    pub version: String,
    pub determinism: String,
}
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Counts {
    pub entities: u64,
    pub fields: u64,
    pub rng_streams: u64,
    pub interventions: u64,
}
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Section {
    pub name: String,
    pub offset: u64,
    pub length: u64,
    pub count: u64,
    pub codec: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ManifestError {
    InvalidJson,
    UnsupportedVersion(u32),
    UnsupportedCodec,
    InvalidPayloadLength,
    InvalidDigest,
    InvalidIdentifier,
    InvalidDecimal,
    InvalidConfig,
    TooManySections,
    UnknownSection(String),
    DuplicateSection(String),
    InvalidSectionCodec,
    InvalidRanges,
    CountMismatch,
}

impl CheckpointManifest {
    /// Deserialize bounded JSON and validate metadata before any payload/live-state allocation.
    pub fn preflight(
        bytes: &[u8],
        expected_payload_len: u64,
        max_payload_len: u64,
    ) -> Result<Self, ManifestError> {
        if bytes.is_empty() || bytes.len() > 65_536 {
            return Err(ManifestError::InvalidJson);
        }
        let value: Self = serde_json::from_slice(bytes).map_err(|_| ManifestError::InvalidJson)?;
        value.validate(expected_payload_len, max_payload_len)?;
        Ok(value)
    }
    pub fn validate(
        &self,
        expected_payload_len: u64,
        max_payload_len: u64,
    ) -> Result<(), ManifestError> {
        if self.format_version != 1 {
            return Err(ManifestError::UnsupportedVersion(self.format_version));
        }
        if self.payload_codec != CODEC {
            return Err(ManifestError::UnsupportedCodec);
        }
        if self.payload_length != expected_payload_len || self.payload_length > max_payload_len {
            return Err(ManifestError::InvalidPayloadLength);
        }
        if self.payload_sha256.len() != 64
            || !self
                .payload_sha256
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(ManifestError::InvalidDigest);
        }
        for s in [
            &self.engine_schema_version,
            &self.world_laws_version,
            &self.generator.id,
            &self.generator.version,
            &self.numerical_profile.id,
            &self.numerical_profile.version,
            &self.numerical_profile.determinism,
        ] {
            if s.is_empty() || s.len() > MAX_IDENTIFIER_LEN || s.chars().any(char::is_control) {
                return Err(ManifestError::InvalidIdentifier);
            }
        }
        decimal(&self.seed)?;
        decimal(&self.tick)?;
        let config: crate::Config = serde_json::from_value(self.config.clone())
            .map_err(|_| ManifestError::InvalidConfig)?;
        config
            .validate()
            .map_err(|_| ManifestError::InvalidConfig)?;
        if self.sections.len() > MAX_SECTIONS {
            return Err(ManifestError::TooManySections);
        }
        let mut names = BTreeSet::new();
        let mut end = 0u64;
        let mut counts = Counts {
            entities: 0,
            fields: 0,
            rng_streams: 0,
            interventions: 0,
        };
        for section in &self.sections {
            if !matches!(
                section.name.as_str(),
                "entities" | "fields" | "rng_state" | "event_state" | "interventions"
            ) {
                return Err(ManifestError::UnknownSection(section.name.clone()));
            }
            if !names.insert(section.name.as_str()) {
                return Err(ManifestError::DuplicateSection(section.name.clone()));
            }
            if section.codec != CODEC {
                return Err(ManifestError::InvalidSectionCodec);
            }
            if section.offset != end {
                return Err(ManifestError::InvalidRanges);
            }
            end = section
                .offset
                .checked_add(section.length)
                .ok_or(ManifestError::InvalidRanges)?;
            match section.name.as_str() {
                "entities" => counts.entities = section.count,
                "fields" => counts.fields = section.count,
                "rng_state" => counts.rng_streams = section.count,
                "interventions" => counts.interventions = section.count,
                _ => {}
            }
        }
        if end != self.payload_length {
            return Err(ManifestError::InvalidRanges);
        }
        if counts.entities != self.counts.entities
            || counts.fields != self.counts.fields
            || counts.rng_streams != self.counts.rng_streams
            || counts.interventions != self.counts.interventions
        {
            return Err(ManifestError::CountMismatch);
        }
        Ok(())
    }
}
fn decimal(s: &str) -> Result<u64, ManifestError> {
    if s.is_empty() || (s.len() > 1 && s.starts_with('0')) || !s.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(ManifestError::InvalidDecimal);
    }
    s.parse().map_err(|_| ManifestError::InvalidDecimal)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn manifest() -> CheckpointManifest {
        CheckpointManifest {
            format_version: 1,
            payload_codec: CODEC.into(),
            payload_length: 3,
            payload_sha256: "a".repeat(64),
            engine_schema_version: "1".into(),
            world_laws_version: "1".into(),
            seed: "0".into(),
            tick: "12".into(),
            config: serde_json::from_str(include_str!("../../../experiments/phase1-aquatic.json"))
                .unwrap(),
            generator: Generator {
                id: "g".into(),
                version: "1".into(),
                parameters: serde_json::json!({}),
            },
            numerical_profile: NumericalProfile {
                id: "n".into(),
                version: "1".into(),
                determinism: "exact".into(),
            },
            counts: Counts {
                entities: 0,
                fields: 0,
                rng_streams: 0,
                interventions: 0,
            },
            sections: vec![Section {
                name: "entities".into(),
                offset: 0,
                length: 3,
                count: 0,
                codec: CODEC.into(),
            }],
        }
    }
    #[test]
    fn validates_manifest_with_real_config() {
        assert!(manifest().validate(3, 3).is_ok());
    }
    #[test]
    fn rejects_unsupported_and_bad_ranges() {
        let mut m = manifest();
        m.format_version = 2;
        assert_eq!(m.validate(3, 3), Err(ManifestError::UnsupportedVersion(2)));
        let mut m = manifest();
        m.sections[0].offset = 1;
        assert_eq!(m.validate(3, 3), Err(ManifestError::InvalidRanges));
    }
    #[test]
    fn rejects_payload_and_digest_lengths() {
        let m = manifest();
        assert_eq!(m.validate(4, 10), Err(ManifestError::InvalidPayloadLength));
        let mut m = manifest();
        m.payload_sha256.pop();
        assert_eq!(m.validate(3, 3), Err(ManifestError::InvalidDigest));
    }
}
