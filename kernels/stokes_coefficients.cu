// Per-particle coefficient kernel for eight-plane arena state.
// Plane layout: x,y,z,vx,vy,vz,mass_kg,radius_m. Output SoA planes:
// effective acceleration xyz then relaxation time tau_s.
extern "C" __global__ void stokes_coefficients(
    const float* state, float* output, unsigned capacity, unsigned live,
    float fluid_density_kg_m3, float viscosity_pa_s,
    float gravity_x, float gravity_y, float gravity_z) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= live) return;
  float m = state[6 * capacity + i];
  float r = state[7 * capacity + i];
  float rho = fluid_density_kg_m3;
  if (!(isfinite(m) && m > 0.0f && isfinite(r) && r > 0.0f &&
        isfinite(rho) && rho >= 0.0f && isfinite(viscosity_pa_s) && viscosity_pa_s > 0.0f &&
        isfinite(gravity_x) && isfinite(gravity_y) && isfinite(gravity_z))) {
    output[i] = output[capacity+i] = output[2*capacity+i] = output[3*capacity+i] = __int_as_float(0x7fffffff);
    return;
  }
  // F_b / m = rho_fluid * (4*pi*r^3/3) * g / m; a_eff includes buoyancy.
  float volume = (4.0f / 3.0f) * 3.14159265358979323846f * r * r * r;
  float scale = rho * volume / m;
  float tau = m / (6.0f * 3.14159265358979323846f * viscosity_pa_s * r);
  float ax = gravity_x * (1.0f - scale);
  float ay = gravity_y * (1.0f - scale);
  float az = gravity_z * (1.0f - scale);
  if (!(isfinite(tau) && tau > 0.0f && isfinite(ax) && isfinite(ay) && isfinite(az)))
    ax = ay = az = tau = __int_as_float(0x7fffffff);
  output[i] = ax; output[capacity+i] = ay;
  output[2*capacity+i] = az; output[3*capacity+i] = tau;
}
