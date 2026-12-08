//! Checked SI-to-FP32 parameters for prescribed-current, low-Re sphere dynamics.
//!
//! Stokes drag is accepted only when Re <= 0.1, a conservative creeping-flow
//! limit. Since no particle velocity is supplied, the bound uses the larger
//! of initial-current relative speed (particle initially at rest) and the
//! buoyancy-adjusted Stokes terminal relative speed.

use genesis_core::{SimError, scales::Scales};
use std::f64::consts::PI;

pub const MAX_STOKES_REYNOLDS: f64 = 0.1;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StokesParams {
    /// Relaxation time m/(6πμr), in internal time units.
    pub tau: f32,
    /// Gravity plus buoyancy acceleration, in internal acceleration units.
    pub acceleration: [f32; 3],
    /// Prescribed fluid current, in internal velocity units.
    pub current: [f32; 3],
}

/// SI medium/particle inputs. Gravity and current are y-up vectors (gravity
/// normally points along negative y). Density in kg/m³, viscosity in Pa·s,
/// mass in kg, radius in m, vectors in m/s or m/s².
#[derive(Debug, Clone, Copy)]
pub struct StokesInput {
    pub fluid_density_kg_m3: f64,
    pub dynamic_viscosity_pa_s: f64,
    pub current_m_s: [f64; 3],
    pub gravity_m_s2: [f64; 3],
    pub particle_mass_kg: f64,
    pub particle_radius_m: f64,
}

impl StokesParams {
    pub fn from_si(input: StokesInput, scales: Scales) -> Result<Self, SimError> {
        let scalars = [
            input.fluid_density_kg_m3,
            input.dynamic_viscosity_pa_s,
            input.particle_mass_kg,
            input.particle_radius_m,
        ];
        if scalars.iter().any(|x| !x.is_finite() || *x <= 0.0)
            || input
                .current_m_s
                .iter()
                .chain(input.gravity_m_s2.iter())
                .any(|x| !x.is_finite())
        {
            return Err(invalid(
                "aquatic SI parameters must be finite; densities, viscosity, mass and radius must be positive",
            ));
        }
        let volume = (4.0 / 3.0) * PI * input.particle_radius_m.powi(3);
        let drag = 6.0 * PI * input.dynamic_viscosity_pa_s * input.particle_radius_m;
        let tau_s = input.particle_mass_kg / drag;
        let displaced_mass = input.fluid_density_kg_m3 * volume;
        if !volume.is_finite()
            || !drag.is_finite()
            || drag <= 0.0
            || !tau_s.is_finite()
            || !displaced_mass.is_finite()
        {
            return Err(invalid(
                "aquatic derived SI parameter is non-finite or out of range",
            ));
        }
        let acceleration_si = input
            .gravity_m_s2
            .map(|g| g * (1.0 - displaced_mass / input.particle_mass_kg));
        if acceleration_si.iter().any(|x| !x.is_finite()) {
            return Err(invalid("buoyancy-adjusted acceleration is non-finite"));
        }
        // Stokes terminal slip is tau * acceleration. Compare against initial
        // particle-at-rest slip in the prescribed current, componentwise norm.
        let initial_speed = norm(input.current_m_s);
        let terminal_speed = norm(acceleration_si) * tau_s;
        let max_slip = initial_speed.max(terminal_speed);
        let reynolds = input.fluid_density_kg_m3 * (2.0 * input.particle_radius_m) * max_slip
            / input.dynamic_viscosity_pa_s;
        if !reynolds.is_finite() || reynolds > MAX_STOKES_REYNOLDS {
            return Err(invalid(
                "Stokes drag unsupported: conservative Reynolds bound exceeds 0.1",
            ));
        }
        let tau = scales.time(tau_s)?;
        let acceleration = [
            scales.acceleration(acceleration_si[0])?,
            scales.acceleration(acceleration_si[1])?,
            scales.acceleration(acceleration_si[2])?,
        ];
        let current = [
            scales.velocity(input.current_m_s[0])?,
            scales.velocity(input.current_m_s[1])?,
            scales.velocity(input.current_m_s[2])?,
        ];
        Ok(Self {
            tau,
            acceleration,
            current,
        })
    }
}

fn invalid(message: &str) -> SimError {
    SimError::InvalidArgument(message.into())
}
fn norm(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}
#[cfg(test)]
mod tests {
    use super::*;
    fn scales() -> Scales {
        Scales::new(1.0e-6, 1.0e-15, 1.0e-3).unwrap()
    }
    fn input() -> StokesInput {
        StokesInput {
            fluid_density_kg_m3: 1000.0,
            dynamic_viscosity_pa_s: 1.0e-3,
            current_m_s: [1.0e-6, 0.0, 0.0],
            gravity_m_s2: [0.0, -9.81, 0.0],
            particle_mass_kg: 4.0e-15,
            particle_radius_m: 1.0e-6,
        }
    }
    #[test]
    fn converts_tau_acceleration_and_current_with_given_scales() {
        let p = StokesParams::from_si(input(), scales()).unwrap();
        let expected_tau = 4.0e-15 / (6.0 * PI * 1.0e-3 * 1.0e-6) / 1.0e-3;
        assert!((p.tau as f64 - expected_tau).abs() < 1e-5);
        assert_eq!(p.current, [0.001, 0.0, 0.0]);
        let buoyant_g = -9.81 * (1.0 - 1000.0 * (4.0 / 3.0) * PI * 1.0e-18 / 4.0e-15);
        assert!((p.acceleration[1] as f64 - buoyant_g).abs() < 1e-3);
    }
    #[test]
    fn matched_density_cancels_buoyancy() {
        let mut i = input();
        i.particle_mass_kg = 1000.0 * (4.0 / 3.0) * PI * i.particle_radius_m.powi(3);
        i.current_m_s = [0.0; 3];
        let p = StokesParams::from_si(i, scales()).unwrap();
        assert!(p.acceleration[1].abs() < 1e-4, "{:?}", p.acceleration);
    }
    #[test]
    fn rejects_high_re_current() {
        let mut i = input();
        i.current_m_s = [1.0, 0.0, 0.0];
        assert!(StokesParams::from_si(i, scales()).is_err());
    }
    #[test]
    fn rejects_nonpositive_or_nonfinite_inputs() {
        for value in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut i = input();
            i.dynamic_viscosity_pa_s = value;
            assert!(StokesParams::from_si(i, scales()).is_err());
        }
        let mut i = input();
        i.gravity_m_s2[0] = f64::NAN;
        assert!(StokesParams::from_si(i, scales()).is_err());
    }
}
