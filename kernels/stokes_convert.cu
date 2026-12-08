// Convert only live arena lanes between scaled runtime and dedicated SI layout.
// Runtime: x,y,z,vx,vy,vz,radius,mass. SI: x,y,z,vx,vy,vz,mass,radius.
extern "C" __global__ void stokes_convert(const float* source, float* target,
    unsigned* error, unsigned cap, unsigned live, double length, double speed,
    double mass, unsigned to_si) {
  unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=live) return;
  for(unsigned p=0;p<8;++p) {
    unsigned from=(p>=6 && to_si)?13-p:p;
    if(!to_si && p>=6) continue; // exact original material planes stay in destination
    double factor=p<3?length:p<6?speed:p==6?mass:length;
    double original=source[(unsigned long long)from*cap+i];
    double scaled=to_si?original*factor:original/factor;
    float out=(float)scaled;
    if(!isfinite(out)||(out==0.0f&&original!=0.0)) { atomicOr(error,1u); return; }
    target[(unsigned long long)p*cap+i]=out;
  }
}
