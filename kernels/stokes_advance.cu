// Analytic homogeneous-fluid Stokes step for inert physical particles.
// State planes: x,y,z,vx,vy,vz,mass_kg,radius_m. Coefficients: ax,ay,az,tau.
// Rejected lanes mark their six candidate values non-finite. The caller must
// reject the entire candidate if any such lane exists. Preserve the source.
extern "C" __global__ void stokes_advance(
    const float* state, const float* coefficients, float* candidate,
    unsigned capacity, unsigned live, float dt_s,
    float fluid_x_m_s, float fluid_y_m_s, float fluid_z_m_s,
    float fluid_density_kg_m3, float viscosity_pa_s) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= live) return;
  const float nan = __int_as_float(0x7fffffff);
  float x=state[i], y=state[capacity+i], z=state[2*capacity+i];
  float vx=state[3*capacity+i], vy=state[4*capacity+i], vz=state[5*capacity+i];
  float radius=state[7*capacity+i];
  float ax=coefficients[i], ay=coefficients[capacity+i], az=coefficients[2*capacity+i];
  float tau=coefficients[3*capacity+i];
  if (!(isfinite(x)&&isfinite(y)&&isfinite(z)&&isfinite(vx)&&isfinite(vy)&&isfinite(vz)&&
        isfinite(radius)&&radius>0.0f&&isfinite(ax)&&isfinite(ay)&&isfinite(az)&&
        isfinite(tau)&&tau>0.0f&&isfinite(dt_s)&&dt_s>=0.0f&&
        isfinite(fluid_x_m_s)&&isfinite(fluid_y_m_s)&&isfinite(fluid_z_m_s)&&
        isfinite(fluid_density_kg_m3)&&fluid_density_kg_m3>=0.0f&&
        isfinite(viscosity_pa_s)&&viscosity_pa_s>0.0f)) {
    for(unsigned p=0;p<6;++p) candidate[p*capacity+i]=nan;
    return;
  }
  double t=dt_s, u=t/(double)tau, decay=exp(-u), q=-(double)tau*expm1(-u);
  // Cancellation-safe t-q for a short step relative to relaxation time.
  double lag=u<1.e-3 ? t*u*(0.5-u/6.+u*u/24.-u*u*u/120.) : t-q;
  double ux=fluid_x_m_s, uy=fluid_y_m_s, uz=fluid_z_m_s;
  double wx=vx-ux, wy=vy-uy, wz=vz-uz;
  double wnx=wx*decay+ax*q, wny=wy*decay+ay*q, wnz=wz*decay+az*q;
  float nvx=(float)(ux+wnx), nvy=(float)(uy+wny), nvz=(float)(uz+wnz);
  float nx=(float)(x+ux*t+wx*q+ax*tau*lag);
  float ny=(float)(y+uy*t+wy*q+ay*tau*lag);
  float nz=(float)(z+uz*t+wz*q+az*tau*lag);
  double factor=2.0*radius*fluid_density_kg_m3/viscosity_pa_s;
  double re0=factor*sqrt(wx*wx+wy*wy+wz*wz);
  double re1=factor*sqrt(wnx*wnx+wny*wny+wnz*wnz);
  if (!(isfinite(nx)&&isfinite(ny)&&isfinite(nz)&&isfinite(nvx)&&isfinite(nvy)&&isfinite(nvz)&&
        isfinite(re0)&&isfinite(re1)&&re0<=0.1f&&re1<=0.1f)) {
    for(unsigned p=0;p<6;++p) candidate[p*capacity+i]=nan;
    return;
  }
  candidate[i]=nx; candidate[capacity+i]=ny; candidate[2*capacity+i]=nz;
  candidate[3*capacity+i]=nvx; candidate[4*capacity+i]=nvy; candidate[5*capacity+i]=nvz;
}
