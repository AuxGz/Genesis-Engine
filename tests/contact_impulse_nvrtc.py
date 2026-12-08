"""NVRTC direct test/emitter for isolated-pair impulse kernel. Not run without parent queue."""
import ctypes as C
import math
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "kernels/contact_impulse.cu"


def test_contact_impulse_nvrtc_execution(emit_ptx=False):
    import torch
    assert torch.cuda.is_available(), "CUDA device required for this verification"
    libdir = pathlib.Path(torch.__file__).parent / "lib"
    if os.name == "nt":
        os.add_dll_directory(str(libdir))
    nvrtc = C.CDLL(str(libdir / ("nvrtc64_120_0.dll" if os.name == "nt" else "libnvrtc.so")))
    driver = C.WinDLL("nvcuda.dll") if os.name == "nt" else C.CDLL("libcuda.so.1")
    I, P, SZ = C.c_int, C.c_void_p, C.c_size_t

    def bind(lib, name, restype, argtypes):
        fn = getattr(lib, name); fn.restype = restype; fn.argtypes = argtypes; return fn

    def check(code, lib=driver):
        if code:
            name = C.c_char_p()
            bind(lib, "cuGetErrorName", I, [I, C.POINTER(C.c_char_p)])(code, C.byref(name))
            raise AssertionError(name.value.decode() if name.value else str(code))

    prog = P(); text = SOURCE.read_bytes()
    check(bind(nvrtc, "nvrtcCreateProgram", I, [C.POINTER(P), C.c_char_p, C.c_char_p, I, C.POINTER(C.c_char_p), C.POINTER(C.c_char_p)])(C.byref(prog), text, b"contact_impulse.cu", 0, None, None), nvrtc)
    opts = (C.c_char_p*2)(b"--gpu-architecture=compute_89", b"--std=c++14")
    rc = bind(nvrtc, "nvrtcCompileProgram", I, [P, I, C.POINTER(C.c_char_p)])(prog, 2, opts)
    if rc:
        n=SZ(); bind(nvrtc,"nvrtcGetProgramLogSize",I,[P,C.POINTER(SZ)])(prog,C.byref(n)); log=C.create_string_buffer(n.value); bind(nvrtc,"nvrtcGetProgramLog",I,[P,C.c_char_p])(prog,log); raise AssertionError(log.value.decode())
    n=SZ(); bind(nvrtc,"nvrtcGetPTXSize",I,[P,C.POINTER(SZ)])(prog,C.byref(n)); ptx=C.create_string_buffer(n.value); bind(nvrtc,"nvrtcGetPTX",I,[P,C.c_char_p])(prog,ptx); bind(nvrtc,"nvrtcDestroyProgram",I,[C.POINTER(P)])(C.byref(prog))
    check(bind(driver,"cuInit",I,[I])(0)); dev=I(); check(bind(driver,"cuDeviceGet",I,[C.POINTER(I),I])(C.byref(dev),0)); ctx=P(); check(bind(driver,"cuCtxCreate_v2",I,[C.POINTER(P),I,I])(C.byref(ctx),0,dev)); mod=P(); check(bind(driver,"cuModuleLoadData",I,[C.POINTER(P),P])(C.byref(mod),C.cast(ptx,P))); kernel=P(); check(bind(driver,"cuModuleGetFunction",I,[C.POINTER(P),P,C.c_char_p])(C.byref(kernel),mod,b"contact_impulse"))
    cap, active, pair_count = 4, 4, 2
    # Two disjoint pairs: equal masses and unequal masses. Pair approach speed=2;
    # tangential components unchanged. Positions overlap but centers distinct.
    planes = [0., 0.8, 3., 3.8, 0.,0.,0.,0.,0.,0.,0.,0., 1.,-1.,2.,0., 0.,0.,0.,0., 0.,0.,0.,0., .75,.75,.75,.75, 1.,1.,1.,3.]
    pairs, degree = [0,1,2,3], [1,1,1,1]
    out = [0.] * (3*cap); status=[0]
    def alloc(vals, typ):
        arr=(typ*len(vals))(*vals); ptr=C.c_void_p(); check(bind(driver,"cuMemAlloc_v2",I,[C.POINTER(C.c_ulonglong),SZ])(C.cast(C.byref(ptr),C.POINTER(C.c_ulonglong)),C.sizeof(arr))); check(bind(driver,"cuMemcpyHtoD_v2",I,[C.c_ulonglong,P,SZ])(ptr.value,C.cast(arr,P),C.sizeof(arr))); return ptr
    da=alloc(planes,C.c_float); dp=alloc(pairs,C.c_uint); dd=alloc(degree,C.c_uint); dv=alloc(out,C.c_float); ds=alloc(status,C.c_uint)
    args=(P*8)(*[C.cast(C.byref(x),P) for x in (da,dp,dd,dv,ds)],C.cast(C.pointer(C.c_uint(cap)),P),C.cast(C.pointer(C.c_uint(active)),P),C.cast(C.pointer(C.c_uint(pair_count)),P))
    check(bind(driver,"cuLaunchKernel",I,[P,I,I,I,I,I,I,I,P,C.POINTER(P),C.POINTER(P)])(kernel,1,1,1,32,1,1,0,None,args,None)); check(bind(driver,"cuCtxSynchronize",I,[])())
    got=(C.c_float*(3*cap))(); check(bind(driver,"cuMemcpyDtoH_v2",I,[P,C.c_ulonglong,SZ])(C.cast(got,P),dv.value,C.sizeof(got)))
    # Independently derived 1-D normal impulse. Equal: post velocities 0,0;
    # unequal (m1=1,m2=3): post velocities 0.5,0.5. Tangential unchanged.
    # Delta-v only: equal pair deltas (-1,+1), unequal pair (-1.5,+.5).
    expected=[-1.,1.,-1.5,.5, 0.,0.,0.,0., 0.,0.,0.,0.]
    assert all(math.isclose(a,b,rel_tol=2e-6,abs_tol=2e-6) for a,b in zip(got,expected)), (list(got), expected)
    # Momentum impulse cancellation, zero post-contact normal relative velocity,
    # and unchanged tangent components, checked from deltas independently.
    assert math.isclose(1*got[0]+1*got[1],0,abs_tol=2e-6)
    assert math.isclose(1*got[2]+3*got[3],0,abs_tol=2e-6)
    assert math.isclose((-1+got[1])-(1+got[0]),0,abs_tol=2e-6)
    assert math.isclose((0+got[3])-(2+got[2]),0,abs_tol=2e-6)
    assert all(got[4+i] == 0 and got[8+i] == 0 for i in range(4))
    st=(C.c_uint*1)(); check(bind(driver,"cuMemcpyDtoH_v2",I,[P,C.c_ulonglong,SZ])(C.cast(st,P),ds.value,C.sizeof(st))); assert st[0] == 0, st[0]
    print("PASS: isolated equal/unequal pair zero-restitution impulse invariants")
    if emit_ptx:
        (ROOT / "kernels/contact_impulse.generated.ptx").write_bytes(b"\n".join(x.rstrip() for x in ptx.value.splitlines()).rstrip()+b"\n")


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument("--emit-ptx",action="store_true")
    test_contact_impulse_nvrtc_execution(parser.parse_args().emit_ptx)
