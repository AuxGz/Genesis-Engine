// Staged zero-restitution impulse for isolated sphere pairs only.
// Arena is immutable: x,y,z,vx,vy,vz,radius,mass, capacity-strided planes.
// pairs is packed (i,j) dense-index pairs; degree is pair-incidence count per particle.
// delta_v is three capacity-strided planes; unsupported pairs leave zero output.
// status bits: 1 invalid pair/index/geometry, 2 invalid mass/velocity, 4 invalid result.
extern "C" __global__ void contact_impulse(
    const float* arena, const unsigned* pairs, const unsigned* degree,
    float* delta_v, unsigned* status, unsigned capacity, unsigned active,
    unsigned pair_count) {
  unsigned p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= pair_count) return;
  unsigned i = pairs[2*p], j = pairs[2*p+1];
  if (i >= active || j >= active || i == j) { atomicOr(status, 1u); return; }
  // Only symmetric degree-one pairs are in this initial supported slice.
  if (degree[i] != 1u || degree[j] != 1u) return;
  float dx=arena[j]-arena[i], dy=arena[capacity+j]-arena[capacity+i], dz=arena[2*capacity+j]-arena[2*capacity+i];
  float d2=dx*dx+dy*dy+dz*dz;
  float ri=arena[6*capacity+i], rj=arena[6*capacity+j];
  if (!isfinite(dx)||!isfinite(dy)||!isfinite(dz)||!isfinite(d2)||!isfinite(ri)||!isfinite(rj)||ri<=0.f||rj<=0.f) { atomicOr(status,1u); return; }
  if (d2 >= (ri+rj)*(ri+rj)) return;
  float mi=arena[7*capacity+i], mj=arena[7*capacity+j];
  float vix=arena[3*capacity+i], viy=arena[4*capacity+i], viz=arena[5*capacity+i];
  float vjx=arena[3*capacity+j], vjy=arena[4*capacity+j], vjz=arena[5*capacity+j];
  if (!isfinite(mi)||!isfinite(mj)||mi<=0.f||mj<=0.f||!isfinite(vix)||!isfinite(viy)||!isfinite(viz)||!isfinite(vjx)||!isfinite(vjy)||!isfinite(vjz)) { atomicOr(status,2u); return; }
  float dist=sqrtf(d2);
  if (!(dist>1.e-20f)) { atomicOr(status,1u); return; }
  float nx=dx/dist, ny=dy/dist, nz=dz/dist;
  // n points i->j. Apply impulse only while closing; restitution is exactly zero.
  float rvx=vjx-vix, rvy=vjy-viy, rvz=vjz-viz;
  float vn=rvx*nx+rvy*ny+rvz*nz;
  if (vn >= 0.f) return;
  float inv_i=1.f/mi, inv_j=1.f/mj, denom=inv_i+inv_j;
  float impulse=-vn/denom;
  float dix=-impulse*inv_i*nx, diy=-impulse*inv_i*ny, diz=-impulse*inv_i*nz;
  float djx= impulse*inv_j*nx, djy= impulse*inv_j*ny, djz= impulse*inv_j*nz;
  if (!isfinite(impulse)||!isfinite(dix)||!isfinite(diy)||!isfinite(diz)||!isfinite(djx)||!isfinite(djy)||!isfinite(djz)) { atomicOr(status,4u); return; }
  delta_v[i]=dix; delta_v[capacity+i]=diy; delta_v[2*capacity+i]=diz;
  delta_v[j]=djx; delta_v[capacity+j]=djy; delta_v[2*capacity+j]=djz;
}
