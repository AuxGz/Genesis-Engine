// Pack active resident arena particles for a graphics vertex buffer.
// ABI: arena is scaled SoA with capacity-sized planes: x=0, y=1, z=2,
// radius=6. graphics receives active float4 values in dense arena-index order.
// xyz are SI position metres divided by max(world_extent_m); w is SI radius
// metres divided by same uniform world scale. Coordinates keep arena origin.
// length_m converts internal lengths to SI metres (internal * length_m).
// Caller must provide finite positive length_m and all three SI extents, and
// active <= capacity. Invalid global domain or invalid particle (non-finite
// position/radius, radius <= 0) causes that lane to leave output untouched.
// Tail [active, capacity) is never read or written.
extern "C" __global__ void render_particles(
    const float* arena, float4* graphics, unsigned capacity, unsigned active,
    double length_m, double extent_x_m, double extent_y_m, double extent_z_m) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= active || active > capacity) return;
  if (!isfinite(length_m) || length_m <= 0.0 ||
      !isfinite(extent_x_m) || extent_x_m <= 0.0 ||
      !isfinite(extent_y_m) || extent_y_m <= 0.0 ||
      !isfinite(extent_z_m) || extent_z_m <= 0.0) return;

  const double world_scale_m = fmax(extent_x_m, fmax(extent_y_m, extent_z_m));
  const double x_si = (double)arena[i] * length_m;
  const double y_si = (double)arena[(unsigned long long)capacity + i] * length_m;
  const double z_si = (double)arena[(unsigned long long)2 * capacity + i] * length_m;
  const double radius_si = (double)arena[(unsigned long long)6 * capacity + i] * length_m;
  if (!isfinite(x_si) || !isfinite(y_si) || !isfinite(z_si) ||
      !isfinite(radius_si) || radius_si <= 0.0) return;

  float4 packed = make_float4((float)(x_si / world_scale_m),
                              (float)(y_si / world_scale_m),
                              (float)(z_si / world_scale_m),
                              (float)(radius_si / world_scale_m));
  if (!isfinite(packed.x) || !isfinite(packed.y) ||
      !isfinite(packed.z) || !isfinite(packed.w) || packed.w <= 0.0f) return;
  graphics[i] = packed;
}
