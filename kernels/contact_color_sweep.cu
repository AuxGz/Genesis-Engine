// One 1-D CUDA grid processes one color group of disjoint particle pairs.
// ABI: (arena, pairs, delta_v, status, capacity, active, pair_count).
// arena: 8 capacity-strided float planes x,y,z,vx,vy,vz,radius,mass.
// pairs: pair_count consecutive (i,j) uint32 pairs. Pair endpoints must be
// disjoint within this group. delta_v: 3 capacity-strided float planes.
// Caller zeros delta_v and status before launch. Status bits: 1 bad index/
// geometry, 2 bad mass/velocity, 4 non-finite result, 8 invalid launch/extent.
// Supply at least pair_count threads. No thread writes for an invalid extent.
// Only closing, overlapping pairs receive impulse. The caller must reject output
// on any status bit and validate disjointness before submitting a group.
extern "C" __global__ void contact_color_sweep(
    const float* arena, const unsigned* pairs, float* delta_v,
    unsigned* status, unsigned capacity, unsigned active,
    unsigned pair_count) {
  const unsigned long long threads = (unsigned long long)gridDim.x * blockDim.x;
  if (gridDim.y != 1 || gridDim.z != 1 || blockDim.y != 1 || blockDim.z != 1 ||
      active > capacity || pair_count > active / 2u || threads < pair_count) {
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0 &&
        blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) atomicOr(status, 8u);
    return;
  }
  const unsigned long long p = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= pair_count) return;
  const unsigned long long stride = capacity;
  const unsigned i = pairs[2u * p], j = pairs[2u * p + 1u];
  if (i >= active || j >= active || i == j) { atomicOr(status, 1u); return; }
  const double dx=(double)arena[j]-arena[i], dy=(double)arena[stride+j]-arena[stride+i];
  const double dz=(double)arena[2u*stride+j]-arena[2u*stride+i];
  const double d2=dx*dx+dy*dy+dz*dz;
  const float ri=arena[6u*stride+i], rj=arena[6u*stride+j];
  if (!isfinite(dx)||!isfinite(dy)||!isfinite(dz)||!isfinite(d2)||
      !isfinite(ri)||!isfinite(rj)||ri<=0.f||rj<=0.f) {
    atomicOr(status,1u); return;
  }
  const double radius=(double)ri+rj;
  if (d2 >= radius*radius) return;
  const float mi=arena[7u*stride+i], mj=arena[7u*stride+j];
  const float vix=arena[3u*stride+i], viy=arena[4u*stride+i], viz=arena[5u*stride+i];
  const float vjx=arena[3u*stride+j], vjy=arena[4u*stride+j], vjz=arena[5u*stride+j];
  if (!isfinite(mi)||!isfinite(mj)||mi<=0.f||mj<=0.f||!isfinite(vix)||!isfinite(viy)||!isfinite(viz)||!isfinite(vjx)||!isfinite(vjy)||!isfinite(vjz)) {
    atomicOr(status,2u); return;
  }
  const double dist=sqrt(d2);
  if (!(dist>1.e-20f)) { atomicOr(status,1u); return; }
  const float nx=dx/dist, ny=dy/dist, nz=dz/dist;
  const float vn=(vjx-vix)*nx+(vjy-viy)*ny+(vjz-viz)*nz;
  if (vn >= 0.f) return;
  const float inv_i=1.f/mi, inv_j=1.f/mj;
  const float impulse=-vn/(inv_i+inv_j);
  const float dix=-impulse*inv_i*nx, diy=-impulse*inv_i*ny, diz=-impulse*inv_i*nz;
  const float djx=impulse*inv_j*nx, djy=impulse*inv_j*ny, djz=impulse*inv_j*nz;
  if (!isfinite(impulse)||!isfinite(dix)||!isfinite(diy)||!isfinite(diz)||!isfinite(djx)||!isfinite(djy)||!isfinite(djz)) {
    atomicOr(status,4u); return;
  }
  delta_v[i]=dix; delta_v[stride+i]=diy; delta_v[2u*stride+i]=diz;
  delta_v[j]=djx; delta_v[stride+j]=djy; delta_v[2u*stride+j]=djz;
}
