use genesis_core::Config;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldKind {
    Temperature,
    Oxygen,
    Nutrient,
    Light,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FieldMetadata {
    pub name: &'static str,
    pub unit: &'static str,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnsupportedField;

const REGISTRY: [FieldMetadata; 4] = [
    FieldMetadata {
        name: "temperature",
        unit: "K",
    },
    FieldMetadata {
        name: "oxygen",
        unit: "mol/m3",
    },
    FieldMetadata {
        name: "nutrient",
        unit: "mol/m3",
    },
    FieldMetadata {
        name: "light",
        unit: "W/m2",
    },
];

pub fn registry() -> &'static [FieldMetadata] {
    &REGISTRY
}

impl FieldKind {
    pub fn from_name(name: &str) -> Result<Self, UnsupportedField> {
        match name {
            "temperature" => Ok(Self::Temperature),
            "oxygen" => Ok(Self::Oxygen),
            "nutrient" => Ok(Self::Nutrient),
            "light" => Ok(Self::Light),
            _ => Err(UnsupportedField),
        }
    }

    /// Sample supported spatially uniform config values in SI units. Light attenuates with depth
    /// measured downwards from the water surface (world y = size_y).
    pub fn sample(self, config: &Config, point_m: [f64; 3]) -> Result<f64, UnsupportedField> {
        if point_m.iter().any(|v| !v.is_finite())
            || point_m
                .iter()
                .enumerate()
                .any(|(i, v)| *v < 0.0 || *v > config.world.size_m[i])
        {
            return Err(UnsupportedField);
        }
        let f = &config.fields;
        let val = match self {
            Self::Temperature => f.temperature_k,
            Self::Oxygen if f.oxygen.initial.kind == "uniform" => f.oxygen.initial.concentration,
            Self::Nutrient if f.nutrient.initial.kind == "uniform" => {
                f.nutrient.initial.concentration
            }
            Self::Light => {
                let depth = config.world.size_m[1] - point_m[1];
                f.light.surface_irradiance_w_m2 * (-f.light.attenuation_m_inv * depth).exp()
            }
            _ => return Err(UnsupportedField),
        };
        if val.is_finite() {
            Ok(val)
        } else {
            Err(UnsupportedField)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn config() -> Config {
        Config::from_json(include_str!("../../../experiments/phase1-aquatic.json")).unwrap()
    }
    #[test]
    fn exposes_four_static_si_fields() {
        assert_eq!(
            registry()
                .iter()
                .map(|m| (m.name, m.unit))
                .collect::<Vec<_>>(),
            vec![
                ("temperature", "K"),
                ("oxygen", "mol/m3"),
                ("nutrient", "mol/m3"),
                ("light", "W/m2")
            ]
        );
    }
    #[test]
    fn samples_config_values_and_beer_lambert_depth() {
        let c = config();
        let p = [0.001, 0.001, 0.001];
        assert_eq!(FieldKind::Temperature.sample(&c, p), Ok(293.15));
        assert_eq!(FieldKind::Oxygen.sample(&c, p), Ok(0.25));
        assert_eq!(FieldKind::Nutrient.sample(&c, p), Ok(0.1));
        let surface = FieldKind::Light
            .sample(&c, [0.0, c.world.size_m[1], 0.0])
            .unwrap();
        assert_eq!(surface, 100.0);
        let expected = 100.0 * (-10.0_f64 * 0.0016).exp();
        assert!(
            (FieldKind::Light.sample(&c, [0.0, 0.0016, 0.0]).unwrap() - expected).abs() < 1e-12
        );
    }
    #[test]
    fn rejects_unknown_names_unsupported_initials_and_out_of_bounds_points() {
        assert!(FieldKind::from_name("tracer").is_err());
        let c = config();
        assert!(FieldKind::Oxygen.sample(&c, [-1.0, 0.0, 0.0]).is_err());
        assert!(FieldKind::Light.sample(&c, [f64::NAN, 0.0, 0.0]).is_err());
        let mut json: serde_json::Value =
            serde_json::from_str(include_str!("../../../experiments/phase1-aquatic.json")).unwrap();
        json["fields"]["oxygen"]["initial"]["kind"] = "gradient".into();
        let unsupported = Config::from_json(&json.to_string()).unwrap();
        assert!(FieldKind::Oxygen.sample(&unsupported, [0.0; 3]).is_err());
    }
}
