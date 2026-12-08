// Maximum closing normal speed across the complete canonical contact list.
//
// ABI: (arena, pairs, max_closing_speed, status, capacity, active, pair_count).
// arena: eight capacity-strided float planes x,y,z,vx,vy,vz,radius,mass.
// pairs: pair_count consecutive (i,j) uint32 dense indices, canonical orientation
//        with n pointing from i to j. Endpoints may recur across pairs.
// max_closing_speed: one uint32 output word, initialized to 0 by caller. Its
//        bit pattern is a nonnegative IEEE-754 float (reinterpret as float after
//        completion). It is maximum approaching normal speed over overlapping
//        pairs; zero means none. status: one uint32 word, initialized to 0.
// Status bits OR together: 1 bad pair/index/geometry, 2 bad velocity,
// 4 non-finite computed result, 8 invalid launch/extent. Reject result if set.
// Supply one-dimensional grid/block and at least pair_count threads. The caller
// must provide buffers sized for arena's 8*capacity floats and 2*pair_count
// indices. No pointer-length metadata exists in this ABI, so allocation extents
// are caller obligations. Empty pair list is valid and leaves output zero.
//
// Geometry and velocity conventions match contact_color_sweep: overlap iff
// |xj-xi|^2 < (ri+rj)^2; n=(xj-xi)/distance; vn=(vj-vi).n. Closing speed is
// max(0,-vn), evaluated only for overlapping pairs. Coincident centers are
// invalid geometry. No mass or impulse is needed by this reduction.
extern "C" __global__ void contact_color_residual(
    const float* arena, const unsigned* pairs, unsigned* max_closing_speed,
    unsigned* status, unsigned capacity, unsigned active, unsigned pair_count) {
  const unsigned long long threads =
      (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
  if (gridDim.y != 1 || gridDim.z != 1 || blockDim.y != 1 || blockDim.z != 1 ||
      active > capacity || threads < pair_count) {
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0 &&
        blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)
      atomicOr(status, 8u);
    return;
  }
  const unsigned long long p =
      (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= pair_count) return;
  const unsigned i = pairs[2ull * p], j = pairs[2ull * p + 1ull];
  if (i >= j || j >= active) {
    atomicOr(status, 1u);
    return;
  }
  const unsigned long long stride = capacity;
  const double dx = (double)arena[j] - arena[i];
  const double dy = (double)arena[stride + j] - arena[stride + i];
  const double dz = (double)arena[2ull * stride + j] - arena[2ull * stride + i];
  const double d2 = dx * dx + dy * dy + dz * dz;
  const float ri = arena[6ull * stride + i], rj = arena[6ull * stride + j];
  if (!isfinite(dx) || !isfinite(dy) || !isfinite(dz) || !isfinite(d2) ||
      !isfinite(ri) || !isfinite(rj) || ri <= 0.f || rj <= 0.f) {
    atomicOr(status, 1u);
    return;
  }
  const double radius = (double)ri + rj;
  if (!isfinite(radius)) {
    atomicOr(status, 1u);
    return;
  }
  if (d2 >= radius * radius) return;
  const double dist = sqrt(d2);
  if (!(dist > 1.e-20f)) {
    atomicOr(status, 1u);
    return;
  }
  const float vix = arena[3ull * stride + i], viy = arena[4ull * stride + i];
  const float viz = arena[5ull * stride + i], vjx = arena[3ull * stride + j];
  const float vjy = arena[4ull * stride + j], vjz = arena[5ull * stride + j];
  if (!isfinite(vix) || !isfinite(viy) || !isfinite(viz) || !isfinite(vjx) ||
      !isfinite(vjy) || !isfinite(vjz)) {
    atomicOr(status, 2u);
    return;
  }
  const float vn = ((vjx - vix) * (dx / dist) +
                    (vjy - viy) * (dy / dist) +
                    (vjz - viz) * (dz / dist));
  if (!isfinite(vn)) {
    atomicOr(status, 4u);
    return;
  }
  const float closing = vn < 0.f ? -vn : 0.f;
  if (!isfinite(closing)) {
    atomicOr(status, 4u);
    return;
  }
  // Positive finite float IEEE-754 bit patterns sort monotonically as uint32.
  atomicMax(max_closing_speed, __float_as_uint(closing));
}
