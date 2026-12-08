//! Explicit SI-to-internal unit boundary. Inputs and references are SI; returned values are FP32.

use crate::SimError;

/// Positive SI reference units defining one internal length, mass, and time unit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Scales {
    pub length_m: f64,
    pub mass_kg: f64,
    pub time_s: f64,
}

impl Scales {
    pub fn new(length_m: f64, mass_kg: f64, time_s: f64) -> Result<Self, SimError> {
        if [length_m, mass_kg, time_s]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err(SimError::InvalidArgument(
                "reference scales must be finite and positive".into(),
            ));
        }
        Ok(Self {
            length_m,
            mass_kg,
            time_s,
        })
    }

    /// Convert SI length, mass, and time independently to internal FP32 values.
    pub fn length(self, metres: f64) -> Result<f32, SimError> {
        narrow(metres, self.length_m)
    }
    pub fn mass(self, kilograms: f64) -> Result<f32, SimError> {
        narrow(kilograms, self.mass_kg)
    }
    pub fn time(self, seconds: f64) -> Result<f32, SimError> {
        narrow(seconds, self.time_s)
    }

    /// Convert SI velocity (m/s) to internal L0/T0 units.
    pub fn velocity(self, metres_per_second: f64) -> Result<f32, SimError> {
        narrow(metres_per_second, self.length_m / self.time_s)
    }

    /// Convert SI acceleration (m/s²) to internal L0/T0² units.
    pub fn acceleration(self, metres_per_second_squared: f64) -> Result<f32, SimError> {
        narrow(
            metres_per_second_squared,
            self.length_m / self.time_s / self.time_s,
        )
    }
}

fn narrow(value_si: f64, reference_si: f64) -> Result<f32, SimError> {
    if !value_si.is_finite() {
        return Err(invalid("SI value must be finite"));
    }
    let scaled = value_si / reference_si;
    if !scaled.is_finite() {
        return Err(invalid("scaled value overflows f64"));
    }
    if value_si != 0.0 && scaled == 0.0 {
        return Err(invalid("scaled value underflows f64"));
    }
    let narrowed = scaled as f32;
    if !narrowed.is_finite() {
        return Err(invalid("scaled value overflows f32"));
    }
    if scaled != 0.0 && narrowed == 0.0 {
        return Err(invalid("scaled value underflows f32"));
    }
    Ok(narrowed)
}

fn invalid(message: &str) -> SimError {
    SimError::InvalidArgument(message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scales() -> Scales {
        Scales::new(1.0e-6, 1.0e-15, 1.0e-3).unwrap()
    }

    #[test]
    fn positive_finite_references_required() {
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert!(Scales::new(bad, 1.0, 1.0).is_err());
            assert!(Scales::new(1.0, bad, 1.0).is_err());
            assert!(Scales::new(1.0, 1.0, bad).is_err());
        }
    }

    #[test]
    fn converts_si_to_expected_internal_values() {
        let s = scales();
        assert_eq!(s.length(2.5e-6).unwrap(), 2.5);
        assert_eq!(s.mass(3.0e-15).unwrap(), 3.0);
        assert_eq!(s.time(4.0e-3).unwrap(), 4.0);
        assert_eq!(s.velocity(2.0e-3).unwrap(), 2.0);
        assert_eq!(s.acceleration(2.0).unwrap(), 2.0);
    }

    #[test]
    fn rejects_nonfinite_si_values() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(scales().length(bad).is_err());
        }
    }

    #[test]
    fn rejects_f64_and_f32_overflow() {
        assert!(
            Scales::new(f64::MIN_POSITIVE, 1.0, 1.0)
                .unwrap()
                .length(f64::MAX)
                .is_err()
        );
        assert!(scales().length(f64::MAX).is_err());
    }

    #[test]
    fn rejects_f64_and_f32_underflow_but_accepts_zero() {
        assert_eq!(scales().length(0.0).unwrap(), 0.0);
        assert!(
            Scales::new(f64::MAX, 1.0, 1.0)
                .unwrap()
                .length(f64::MIN_POSITIVE)
                .is_err()
        );
        assert!(
            Scales::new(f64::MAX, 1.0, 1.0)
                .unwrap()
                .length(1.0)
                .is_err()
        );
    }
}
