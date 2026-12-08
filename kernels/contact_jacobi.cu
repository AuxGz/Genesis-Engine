// One lane per sorted resident particle. Arena and input workspace stay immutable.
// Arena planes: x,y,z,vx,vy,vz,radius,mass; each plane has capacity stride.
// ranges stores [starts, counts], each active*27; sorted_dense is padded to stride.
// delta is three capacity-stride planes indexed by dense arena index.
// status bits: 1 invalid geometry/range/index, 2 invalid mass, 4 invalid delta,
// 8 at least one strict overlap (independent of cancellation of net delta).
extern "C" __global__ void contact_jacobi(
    const float* arena, const unsigned* sorted_dense,
    const unsigned* ranges, const unsigned* valid,
    float* delta, unsigned* status,
    unsigned capacity, unsigned active, unsigned stride,
    float max_correction, float cell_width) {
  unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
  if (lane >= active) return;
  unsigned i = sorted_dense[lane];
  if (i >= active) { atomicOr(status, 1u); return; }
  float px=arena[i], py=arena[capacity+i], pz=arena[2*capacity+i];
  float ri=arena[6*capacity+i], mi=arena[7*capacity+i];
  if (!isfinite(px)||!isfinite(py)||!isfinite(pz)||!isfinite(ri)||ri<=0.f||ri>0.5*cell_width||!isfinite(max_correction)||max_correction<=0.f) { atomicOr(status,1u); return; }
  if (!isfinite(mi)||mi<=0.f) { atomicOr(status,2u); return; }
  float dx=0.f,dy=0.f,dz=0.f;
  bool overlap=false;
  for (unsigned q=0;q<27;++q) {
    unsigned qi=lane*27+q;
    if (!valid[qi]) continue;
    unsigned begin=ranges[qi], length=ranges[active*27+qi];
    if (begin>active || length>active-begin) { atomicOr(status,1u); return; }
    for (unsigned at=begin;at<begin+length;++at) {
      unsigned j=sorted_dense[at];
      if (j>=active) { atomicOr(status,1u); return; }
      if (j==i) continue;
      float x=px-arena[j], y=py-arena[capacity+j], z=pz-arena[2*capacity+j];
      float rj=arena[6*capacity+j], mj=arena[7*capacity+j];
      if (!isfinite(x)||!isfinite(y)||!isfinite(z)||!isfinite(rj)||rj<=0.f) { atomicOr(status,1u); return; }
      if (!isfinite(mj)||mj<=0.f) { atomicOr(status,2u); return; }
      float d2=x*x+y*y+z*z, target=ri+rj;
      if (!isfinite(d2)||!isfinite(target)||!isfinite(target*target)) { atomicOr(status,1u); return; }
      if (d2>=target*target) continue;
      overlap=true;
      float dist=sqrtf(d2), nx,ny,nz;
      if (dist>1.e-20f) { nx=x/dist; ny=y/dist; nz=z/dist; }
      else { unsigned axis=(i<j?i:j)%3; float sign=i<j?1.f:-1.f; nx=axis==0?sign:0.f; ny=axis==1?sign:0.f; nz=axis==2?sign:0.f; }
      float wi=1.f/mi, wj=1.f/mj, sum=wi+wj;
      if (!isfinite(wi)||!isfinite(wj)||!isfinite(sum)||sum<=0.f) { atomicOr(status,2u); return; }
      float correction=fminf(target-dist,max_correction), share=correction*wi/sum;
      dx+=nx*share; dy+=ny*share; dz+=nz*share;
    }
  }
  float mag=sqrtf(dx*dx+dy*dy+dz*dz);
  if (!isfinite(dx)||!isfinite(dy)||!isfinite(dz)||!isfinite(mag)) { atomicOr(status,4u); return; }
  if (mag>max_correction && mag>0.f) { float s=max_correction/mag; dx*=s;dy*=s;dz*=s; }
  delta[i]=dx; delta[capacity+i]=dy; delta[2*capacity+i]=dz;
  if (overlap) atomicOr(status,8u);
}
