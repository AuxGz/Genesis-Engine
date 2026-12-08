"""Real CUDA test for staged multi-particle Jacobi contact correction."""
import ctypes as C
import math
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "kernels/contact_jacobi.cu"


def test_contact_jacobi_nvrtc_execution(emit_ptx=False):
    import torch
    assert torch.cuda.is_available(), "CUDA device required for this verification"
    libdir = pathlib.Path(torch.__file__).parent / "lib"
    dll_dirs = [os.add_dll_directory(str(libdir))] if os.name == "nt" else []
    nvrtc = C.CDLL(str(libdir / ("nvrtc64_120_0.dll" if os.name == "nt" else "libnvrtc.so")))
    driver = C.WinDLL("nvcuda.dll") if os.name == "nt" else C.CDLL("libcuda.so.1")
    I, P, SZ = C.c_int, C.c_void_p, C.c_size_t
    def bind(lib, name, restype, argtypes):
        fn = getattr(lib, name); fn.restype = restype; fn.argtypes = argtypes; return fn
    def nvcheck(code):
        assert code == 0, bind(nvrtc, "nvrtcGetErrorString", C.c_char_p, [I])(code).decode()
    def cucheck(code):
        if code:
            name = C.c_char_p(); bind(driver, "cuGetErrorName", I, [I, C.POINTER(C.c_char_p)])(code, C.byref(name))
            raise AssertionError(name.value.decode() if name.value else str(code))
    prog = P(); text = SOURCE.read_bytes()
    nvcheck(bind(nvrtc,"nvrtcCreateProgram",I,[C.POINTER(P),C.c_char_p,C.c_char_p,I,C.POINTER(C.c_char_p),C.POINTER(C.c_char_p)])(C.byref(prog),text,b"contact_jacobi.cu",0,None,None))
    opts=(C.c_char_p*2)(b"--gpu-architecture=compute_89",b"--std=c++14")
    rc=bind(nvrtc,"nvrtcCompileProgram",I,[P,I,C.POINTER(C.c_char_p)])(prog,2,opts)
    if rc:
        n=SZ(); bind(nvrtc,"nvrtcGetProgramLogSize",I,[P,C.POINTER(SZ)])(prog,C.byref(n)); log=C.create_string_buffer(n.value); bind(nvrtc,"nvrtcGetProgramLog",I,[P,C.c_char_p])(prog,log); raise AssertionError(log.value.decode())
    nvcheck(rc); n=SZ(); nvcheck(bind(nvrtc,"nvrtcGetPTXSize",I,[P,C.POINTER(SZ)])(prog,C.byref(n))); ptx=C.create_string_buffer(n.value); nvcheck(bind(nvrtc,"nvrtcGetPTX",I,[P,C.c_char_p])(prog,ptx)); bind(nvrtc,"nvrtcDestroyProgram",I,[C.POINTER(P)])(C.byref(prog))
    cucheck(bind(driver,"cuInit",I,[I])(0)); dev=I(); cucheck(bind(driver,"cuDeviceGet",I,[C.POINTER(I),I])(C.byref(dev),0)); ctx=P(); cucheck(bind(driver,"cuCtxCreate_v2",I,[C.POINTER(P),I,I])(C.byref(ctx),0,dev)); mod=P(); cucheck(bind(driver,"cuModuleLoadData",I,[C.POINTER(P),P])(C.byref(mod),C.cast(ptx,P))); kernel=P(); cucheck(bind(driver,"cuModuleGetFunction",I,[C.POINTER(P),P,C.c_char_p])(C.byref(kernel),mod,b"contact_jacobi"))
    # Arena capacity exceeds active count; positions/radius/mass use capacity stride.
    active=3; cap=5; stride=4
    arena=[0.]*(8*cap)
    for plane, values in enumerate(([-0.5,0.5,0.,91,92],[0.,0.,0.8,91,92],[0.,0.,0.,91,92],[0.]*cap,[0.]*cap,[0.]*cap,[1.,1.,0.75,91,92],[1.,1.,2.,91,92])):
        arena[plane*cap:(plane+1)*cap]=values
    original=list(arena)
    sorted_dense=[0,1,2,0xFFFFFFFF]
    ranges=[0]*(2*active*27); valid=[0]*(active*27)
    for lane in range(active):
        ranges[active*27+lane*27]=active
        valid[lane*27]=1
    def alloc(vals, typ):
        arr=(typ*len(vals))(*vals); ptr=C.c_void_p(); cucheck(bind(driver,"cuMemAlloc_v2",I,[C.POINTER(C.c_ulonglong),SZ])(C.cast(C.byref(ptr),C.POINTER(C.c_ulonglong)),C.sizeof(arr))); cucheck(bind(driver,"cuMemcpyHtoD_v2",I,[C.c_ulonglong,P,SZ])(ptr.value,C.cast(arr,P),C.sizeof(arr))); return ptr
    da=alloc(arena,C.c_float); ds=alloc(sorted_dense,C.c_uint); dr=alloc(ranges,C.c_uint); dv=alloc(valid,C.c_uint); dout=alloc([99.]*(3*cap),C.c_float); dstatus=alloc([0],C.c_uint)
    args=(P*11)(*[C.cast(C.byref(x),P) for x in (da,ds,dr,dv,dout,dstatus)],C.cast(C.pointer(C.c_uint(cap)),P),C.cast(C.pointer(C.c_uint(active)),P),C.cast(C.pointer(C.c_uint(stride)),P),C.cast(C.pointer(C.c_float(0.5)),P),C.cast(C.pointer(C.c_float(2.0)),P))
    cucheck(bind(driver,"cuLaunchKernel",I,[P,I,I,I,I,I,I,I,P,C.POINTER(P),C.POINTER(P)])(kernel,1,1,1,32,1,1,0,None,args,None)); cucheck(bind(driver,"cuCtxSynchronize",I,[])())
    result=(C.c_float*(3*cap))(); cucheck(bind(driver,"cuMemcpyDtoH_v2",I,[P,C.c_ulonglong,SZ])(C.cast(result,P),dout.value,C.sizeof(result)))
    dist=math.hypot(0.5,0.8); x=0.25+0.5/(3*dist); y=-0.8/(3*dist); scale=min(1.,0.5/math.hypot(x,y))
    expected=[-x*scale,x*scale,0.,99.,99., y*scale,y*scale,0.8/(3*dist),99.,99., 0.,0.,0.,99.,99.]
    assert all(math.isclose(g,w,rel_tol=2e-5,abs_tol=2e-5) for g,w in zip(result,expected)), (list(result),expected)
    status=(C.c_uint*1)(); cucheck(bind(driver,"cuMemcpyDtoH_v2",I,[P,C.c_ulonglong,SZ])(C.cast(status,P),dstatus.value,C.sizeof(status))); assert status[0]==8,status[0]
    after=(C.c_float*len(arena))(); cucheck(bind(driver,"cuMemcpyDtoH_v2",I,[P,C.c_ulonglong,SZ])(C.cast(after,P),da.value,C.sizeof(after))); assert list(after)==[C.c_float(v).value for v in original]
    assert all(math.isclose(result[p*cap+i],expected[p*cap+i],abs_tol=2e-5) for p in range(3) for i in range(active))
    print("PASS: arena capacity-stride Jacobi, sorted dense/ranges, strict overlap status, immutable input")
    if emit_ptx:
        normalized = b"\n".join(line.rstrip() for line in ptx.value.splitlines()).rstrip() + b"\n"
        (ROOT / "kernels/contact_jacobi.generated.ptx").write_bytes(normalized)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--emit-ptx", action="store_true")
    test_contact_jacobi_nvrtc_execution(parser.parse_args().emit_ptx)
