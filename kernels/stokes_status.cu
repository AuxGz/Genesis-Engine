// Reduce the invalid-lane contract to a single host-readable status word.
extern "C" __global__ void stokes_status(const float* candidate, unsigned* error,
                                         unsigned capacity, unsigned live) {
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=live) return;
  for(unsigned p=0;p<6;++p) {
    if(!isfinite(candidate[p*capacity+i])) { atomicOr(error,1u); return; }
  }
}
