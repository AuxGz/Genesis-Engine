// One lane per sorted resident particle. Inputs remain immutable; each lane writes
// exactly one dense-index output. UINT_MAX means zero or multiple neighbors.
// ranges stores [starts, counts], each active*27; sorted_dense is padded to stride.
// arena planes: x,y,z,vx,vy,vz,radius,mass, capacity stride per plane.
extern "C" __global__ void contact_partner(
    const float* arena, const unsigned* sorted_dense,
    const unsigned* ranges, const unsigned* valid,
    unsigned* partner, unsigned* status,
    unsigned capacity, unsigned active, unsigned stride) {
  unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
  if (lane >= active) return;
  unsigned missing = 0xffffffffu;
  unsigned i = sorted_dense[lane];
  if (i >= active || i >= capacity) { atomicOr(status, 1u); return; }
  float px = arena[i], py = arena[capacity+i], pz = arena[2*capacity+i];
  float ri = arena[6*capacity+i];
  if (!isfinite(px)||!isfinite(py)||!isfinite(pz)||!isfinite(ri)||ri<=0.f) {
    atomicOr(status, 1u); return;
  }
  if (active > 0xffffffffu / 27u || stride < active) { atomicOr(status,1u); return; }
  unsigned found = missing;
  bool multiple = false;
  unsigned degree = 0;
  unsigned base = lane * 27;
  for (unsigned q=0; q<27; ++q) {
    unsigned qi = base+q;
    if (qi >= active*27) { atomicOr(status,1u); return; }
    if (!valid[qi]) continue;
    unsigned begin = ranges[qi], length = ranges[active*27+qi];
    if (begin > active || length > active-begin) { atomicOr(status,1u); return; }
    for (unsigned at=begin; at<begin+length; ++at) {
      if (at >= stride) { atomicOr(status,1u); return; }
      unsigned j = sorted_dense[at];
      if (j >= active || j >= capacity) { atomicOr(status,1u); return; }
      if (j == i) continue;
      float dx=px-arena[j], dy=py-arena[capacity+j], dz=pz-arena[2*capacity+j];
      float rj=arena[6*capacity+j];
      if (!isfinite(dx)||!isfinite(dy)||!isfinite(dz)||!isfinite(rj)||rj<=0.f) {
        atomicOr(status,1u); return;
      }
      float target=ri+rj, d2=dx*dx+dy*dy+dz*dz;
      if (!isfinite(target)||!isfinite(d2)) { atomicOr(status,1u); return; }
      if (!isfinite(target*target)) { atomicOr(status,1u); return; }
      if (d2 < target*target) {
        ++degree; // Production ranges are disjoint; duplicates can only overestimate.
        if (found == missing) found = j;
        else if (found != j) multiple = true;
      }
    }
  }
  partner[i] = multiple ? missing : found;
  if (multiple) atomicMax(status + 1, degree);
}

// A mutual degree-one pair gets a zero-restitution normal impulse. Each lane
// writes only its own velocity in a clone of the frozen source arena.
extern "C" __global__ void contact_partner_velocity(
    const float* source, const unsigned* partner, float* candidate,
    unsigned* status, unsigned capacity, unsigned active) {
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=active) return;
  unsigned j=partner[i];
  if (j==0xffffffffu) return;
  if (j>=active || j==i) { atomicOr(status,2u); return; }
  if (partner[j]!=i) return;
  double n[3], vi[3], vj[3], d2=0.;
  for (unsigned a=0;a<3;++a) {
    n[a]=(double)source[a*capacity+j]-source[a*capacity+i];
    vi[a]=source[(a+3)*capacity+i]; vj[a]=source[(a+3)*capacity+j];
    d2+=n[a]*n[a];
  }
  if (d2==0.) {
    unsigned axis=(i<j?i:j)%3;
    n[axis]=i<j?1.:-1.;
  } else {
    double length=sqrt(d2);
    for (unsigned a=0;a<3;++a) n[a]/=length;
  }
  double vn=0.;
  for (unsigned a=0;a<3;++a) vn+=(vj[a]-vi[a])*n[a];
  double mi=source[7*capacity+i], mj=source[7*capacity+j];
  if (!isfinite(vn)||!isfinite(mi)||!isfinite(mj)||mi<=0.||mj<=0.) {
    atomicOr(status,2u); return;
  }
  if (vn>=0.) return;
  float v[3];
  for (unsigned a=0;a<3;++a) {
    v[a]=(float)(vi[a]+vn*(mj/(mi+mj))*n[a]);
    if (!isfinite(v[a])) { atomicOr(status,2u); return; }
  }
  for (unsigned a=0;a<3;++a) candidate[(a+3)*capacity+i]=v[a];
}
