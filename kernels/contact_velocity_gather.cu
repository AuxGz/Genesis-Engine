// One thread per sorted active ordinal. Reads immutable source velocities and
// positions; writes only this particle's three candidate velocity lanes.
// ranges stores [starts, counts], each active*27; sorted_dense is padded to stride.
// arena planes: x,y,z,vx,vy,vz,radius,mass; each plane has capacity stride.
// relaxation must be positive and <= 1 / maximum pair degree for this pass.
// status bits: 1 invalid geometry/range/index, 2 invalid mass/velocity,
// 4 invalid computed candidate, 8 an approaching normal exceeds tolerance.
extern "C" __global__ void contact_velocity_gather(
    const float* arena, const unsigned* sorted_dense,
    const unsigned* ranges, const unsigned* valid,
    float* candidate_velocity, unsigned* status,
    unsigned capacity, unsigned active, unsigned stride,
    unsigned maximum_pair_degree, float relaxation, float tolerance) {
  unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
  if (lane >= active) return;
  if (active > 0xffffffffu / 27u || stride < active || capacity < active ||
      maximum_pair_degree == 0 || !isfinite(relaxation) || relaxation <= 0.f ||
      relaxation > 1.f / (float)maximum_pair_degree || !isfinite(tolerance) || tolerance < 0.f) {
    atomicOr(status, 1u); return;
  }
  unsigned i = sorted_dense[lane];
  if (i >= active || i >= capacity) { atomicOr(status, 1u); return; }
  float px=arena[i], py=arena[capacity+i], pz=arena[2*capacity+i];
  float ri=arena[6*capacity+i], mi=arena[7*capacity+i];
  float vi[3]={arena[3*capacity+i],arena[4*capacity+i],arena[5*capacity+i]};
  if (!isfinite(px)||!isfinite(py)||!isfinite(pz)||!isfinite(ri)||ri<=0.f) {
    atomicOr(status,1u); return;
  }
  if (!isfinite(mi)||mi<=0.f||!isfinite(vi[0])||!isfinite(vi[1])||!isfinite(vi[2])) {
    atomicOr(status,2u); return;
  }
  float dv[3]={0.f,0.f,0.f};
  unsigned degree=0;
  bool approaching=false;
  for (unsigned q=0;q<27;++q) {
    unsigned qi=lane*27+q;
    if (!valid[qi]) continue;
    unsigned begin=ranges[qi], length=ranges[active*27+qi];
    if (begin>active || length>active-begin) { atomicOr(status,1u); return; }
    for (unsigned at=begin;at<begin+length;++at) {
      if (at>=stride) { atomicOr(status,1u); return; }
      unsigned j=sorted_dense[at];
      if (j>=active || j>=capacity) { atomicOr(status,1u); return; }
      if (j==i) continue;
      float n[3]={arena[j]-px,arena[capacity+j]-py,arena[2*capacity+j]-pz};
      float rj=arena[6*capacity+j], mj=arena[7*capacity+j];
      float vj[3]={arena[3*capacity+j],arena[4*capacity+j],arena[5*capacity+j]};
      if (!isfinite(n[0])||!isfinite(n[1])||!isfinite(n[2])||!isfinite(rj)||rj<=0.f) { atomicOr(status,1u); return; }
      if (!isfinite(mj)||mj<=0.f||!isfinite(vj[0])||!isfinite(vj[1])||!isfinite(vj[2])) { atomicOr(status,2u); return; }
      float d2=n[0]*n[0]+n[1]*n[1]+n[2]*n[2], target=ri+rj;
      if (!isfinite(d2)||!isfinite(target)||!isfinite(target*target)) { atomicOr(status,1u); return; }
      if (d2>=target*target) continue;
      ++degree;
      float dist=sqrtf(d2);
      if (dist>1.e-20f) { n[0]/=dist; n[1]/=dist; n[2]/=dist; }
      else {
        unsigned axis=(i<j?i:j)%3; float sign=i<j?1.f:-1.f;
        n[0]=axis==0?sign:0.f; n[1]=axis==1?sign:0.f; n[2]=axis==2?sign:0.f;
      }
      float vn=(vj[0]-vi[0])*n[0]+(vj[1]-vi[1])*n[1]+(vj[2]-vi[2])*n[2];
      float inv_i=1.f/mi, inv_j=1.f/mj, denom=inv_i+inv_j;
      if (!isfinite(vn)||!isfinite(inv_i)||!isfinite(inv_j)||!isfinite(denom)||denom<=0.f) { atomicOr(status,2u); return; }
      if (vn<0.f) {
        approaching |= vn < -tolerance;
        float impulse=(-vn/denom)*relaxation;
        dv[0]-=impulse*inv_i*n[0]; dv[1]-=impulse*inv_i*n[1]; dv[2]-=impulse*inv_i*n[2];
      }
    }
  }
  if (degree>maximum_pair_degree) { atomicOr(status,1u); return; }
  for (unsigned a=0;a<3;++a) {
    float out=vi[a]+dv[a];
    if (!isfinite(out)) { atomicOr(status,4u); return; }
    candidate_velocity[a*capacity+i]=out;
  }
  if (approaching) atomicOr(status,8u);
}
