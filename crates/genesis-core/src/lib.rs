pub mod checkpoint_container;
pub mod checkpoint_header;
pub mod checkpoint_manifest;
pub mod checkpoint_name;
pub mod checkpoint_payload;
pub mod command;
pub mod scales;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::{cmp::Ordering, fmt};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SimError {
    InvalidArgument(String),
    VersionMismatch,
    LimitExceeded,
}
impl SimError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::InvalidArgument(_) => "INVALID_ARGUMENT",
            Self::VersionMismatch => "VERSION_MISMATCH",
            Self::LimitExceeded => "LIMIT_EXCEEDED",
        }
    }
}
impl fmt::Display for SimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}",
            match self {
                Self::InvalidArgument(s) => s,
                Self::VersionMismatch => "unsupported schema version",
                Self::LimitExceeded => "integer limit exceeded",
            }
        )
    }
}
impl std::error::Error for SimError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct EntityId(pub u64);
impl Serialize for EntityId {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.0.to_string())
    }
}
impl<'de> Deserialize<'de> for EntityId {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        if s.is_empty()
            || (s.len() > 1 && s.starts_with('0'))
            || !s.bytes().all(|b| b.is_ascii_digit())
        {
            return Err(serde::de::Error::custom(
                "ID must be canonical unsigned decimal string",
            ));
        }
        s.parse().map(EntityId).map_err(serde::de::Error::custom)
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct SimTick(pub u64);
impl SimTick {
    pub fn checked_add(self, n: u64) -> Result<Self, SimError> {
        self.0
            .checked_add(n)
            .map(Self)
            .ok_or(SimError::LimitExceeded)
    }
}
impl Serialize for SimTick {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.0.to_string())
    }
}
impl<'de> Deserialize<'de> for SimTick {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let id = EntityId::deserialize(d)?;
        Ok(Self(id.0))
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub schema_version: u32,
    pub name: String,
    pub seed: String,
    pub world: World,
    pub clock: Clock,
    pub scales: Scales,
    pub fields: Fields,
    pub particles: Particles,
    pub numeric_profile: String,
    pub deterministic: bool,
    pub biology_enabled: bool,
    #[serde(default)]
    pub contact_solver: ContactSolverConfig,
}

pub const DEFAULT_CONTACT_VELOCITY_ITERATION_BUDGET: u32 = 64;

fn default_contact_velocity_iteration_budget() -> u32 {
    DEFAULT_CONTACT_VELOCITY_ITERATION_BUDGET
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContactSolverConfig {
    #[serde(default = "default_contact_velocity_iteration_budget")]
    pub velocity_iteration_budget: u32,
}

impl Default for ContactSolverConfig {
    fn default() -> Self {
        Self {
            velocity_iteration_budget: default_contact_velocity_iteration_budget(),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct World {
    pub size_m: [f64; 3],
    pub boundary: String,
    pub gravity_m_s2: [f64; 3],
    pub fluid: Fluid,
    pub terrain: Terrain,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fluid {
    pub density_kg_m3: f64,
    pub dynamic_viscosity_pa_s: f64,
    pub velocity_m_s: [f64; 3],
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Terrain {
    pub kind: String,
    pub height_m: f64,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Clock {
    #[serde(deserialize_with = "decimal_u64")]
    pub tick_duration_ns: u64,
    pub field_period_ticks: u64,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scales {
    pub length_m: f64,
    pub mass_kg: f64,
    pub time_s: f64,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fields {
    pub grid_shape: [u32; 3],
    pub tracer: Species,
    pub oxygen: Species,
    pub nutrient: Species,
    pub temperature_k: f64,
    pub light: Light,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Species {
    pub unit: String,
    #[serde(default)]
    pub diffusivity_m2_s: Option<f64>,
    pub initial: Initial,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Initial {
    pub kind: String,
    pub concentration: f64,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Light {
    pub surface_irradiance_w_m2: f64,
    pub attenuation_m_inv: f64,
}
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Particles {
    pub count: u64,
    pub radius_m: f64,
    pub density_kg_m3: f64,
    pub initial_velocity_m_s: [f64; 3],
    pub placement: String,
}
fn decimal_u64<'de, D: Deserializer<'de>>(d: D) -> Result<u64, D::Error> {
    let id = EntityId::deserialize(d)?;
    Ok(id.0)
}
impl Config {
    pub fn from_json(text: &str) -> Result<Self, SimError> {
        let c: Self =
            serde_json::from_str(text).map_err(|e| SimError::InvalidArgument(e.to_string()))?;
        c.validate()?;
        Ok(c)
    }
    pub fn validate(&self) -> Result<(), SimError> {
        if !(1..=256).contains(&self.contact_solver.velocity_iteration_budget) {
            return Err(SimError::InvalidArgument(
                "contact velocity iteration budget must be in 1..=256".into(),
            ));
        }
        if self.schema_version != 1 {
            return Err(SimError::VersionMismatch);
        }
        let mut vals = vec![];
        vals.extend(self.world.size_m);
        vals.extend(self.world.gravity_m_s2);
        vals.extend(self.world.fluid.velocity_m_s);
        vals.extend([
            self.world.fluid.density_kg_m3,
            self.world.fluid.dynamic_viscosity_pa_s,
            self.world.terrain.height_m,
            self.scales.length_m,
            self.scales.mass_kg,
            self.scales.time_s,
            self.fields.temperature_k,
            self.fields.tracer.initial.concentration,
            self.fields.oxygen.initial.concentration,
            self.fields.nutrient.initial.concentration,
            self.fields.light.surface_irradiance_w_m2,
            self.fields.light.attenuation_m_inv,
            self.particles.radius_m,
            self.particles.density_kg_m3,
        ]);
        vals.extend(self.particles.initial_velocity_m_s);
        if vals.iter().any(|x| !x.is_finite())
            || self.world.size_m.iter().any(|x| *x <= 0.)
            || self.world.fluid.density_kg_m3 <= 0.
            || self.world.fluid.dynamic_viscosity_pa_s <= 0.
            || [
                self.scales.length_m,
                self.scales.mass_kg,
                self.scales.time_s,
            ]
            .iter()
            .any(|x| *x <= 0.)
            || self.fields.temperature_k <= 0.
            || self.fields.light.surface_irradiance_w_m2 < 0.
            || self.fields.light.attenuation_m_inv < 0.
            || self.particles.radius_m <= 0.
            || self.particles.density_kg_m3 <= 0.
            || self.clock.tick_duration_ns == 0
            || self.clock.field_period_ticks == 0
            || self.fields.grid_shape.contains(&0)
        {
            return Err(SimError::InvalidArgument(
                "non-finite, missing-unit, or out-of-range configuration value".into(),
            ));
        }
        for s in [
            &self.fields.tracer,
            &self.fields.oxygen,
            &self.fields.nutrient,
        ] {
            if s.unit != "mol/m3"
                || !s.initial.concentration.is_finite()
                || s.initial.concentration < 0.
                || s.diffusivity_m2_s.is_some_and(|x| !x.is_finite() || x < 0.)
            {
                return Err(SimError::InvalidArgument(
                    "species requires mol/m3 and finite nonnegative values".into(),
                ));
            }
        }
        (self.fields.grid_shape[0] as u64)
            .checked_mul(self.fields.grid_shape[1] as u64)
            .and_then(|x| x.checked_mul(self.fields.grid_shape[2] as u64))
            .ok_or(SimError::LimitExceeded)?;
        if self.name.is_empty()
            || self.seed.is_empty()
            || self.world.boundary != "closed"
            || self.numeric_profile != "reference"
            || self.biology_enabled
        {
            return Err(SimError::InvalidArgument(
                "unsupported M0 config selection".into(),
            ));
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Serialize)]
pub struct LogRecord {
    pub code: String,
    pub level: String,
    pub message: String,
}
impl LogRecord {
    pub fn new(code: &str, level: &str, message: &str) -> Self {
        Self {
            code: code.into(),
            level: level.into(),
            message: message.into(),
        }
    }
}
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub struct EventKey {
    pub tick: u64,
    pub phase: u32,
    pub entity_id: u64,
    pub sequence: u64,
}
impl Ord for EventKey {
    fn cmp(&self, o: &Self) -> Ordering {
        (self.tick, self.phase, self.entity_id, self.sequence).cmp(&(
            o.tick,
            o.phase,
            o.entity_id,
            o.sequence,
        ))
    }
}
impl PartialOrd for EventKey {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
