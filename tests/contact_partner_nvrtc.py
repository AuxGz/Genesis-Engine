"""NVRTC direct test/emitter for bounded contact partner producer. Not run without parent queue."""
import ctypes as C
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "kernels/contact_partner.cu"


def test_contact_partner_nvrtc_execution(emit_ptx=False):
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
    check(bind(nvrtc, "nvrtcCreateProgram", I, [C.POINTER(P), C.c_char_p, C.c_char_p, I, C.POINTER(C.c_char_p), C.POINTER(C.c_char_p)])(C.byref(prog), text, b"contact_partner.cu", 0, None, None), nvrtc)
    opts = (C.c_char_p*2)(b"--gpu-architecture=compute_89", b"--std=c++14")
    rc = bind(nvrtc, "nvrtcCompileProgram", I, [P, I, C.POINTER(C.c_char_p)])(prog, 2, opts)
    if rc:
        n=SZ(); bind(nvrtc,"nvrtcGetProgramLogSize",I,[P,C.POINTER(SZ)])(prog,C.byref(n)); log=C.create_string_buffer(n.value); bind(nvrtc,"nvrtcGetProgramLog",I,[P,C.c_char_p])(prog,log); raise AssertionError(log.value.decode())
    n=SZ(); bind(nvrtc,"nvrtcGetPTXSize",I,[P,C.POINTER(SZ)])(prog,C.byref(n)); ptx=C.create_string_buffer(n.value); bind(nvrtc,"nvrtcGetPTX",I,[P,C.c_char_p])(prog,ptx); bind(nvrtc,"nvrtcDestroyProgram",I,[C.POINTER(P)])(C.byref(prog))
    check(bind(driver,"cuInit",I,[I])(0)); dev=I(); check(bind(driver,"cuDeviceGet",I,[C.POINTER(I),I])(C.byref(dev),0)); ctx=P(); check(bind(driver,"cuCtxCreate_v2",I,[C.POINTER(P),I,I])(C.byref(ctx),0,dev)); mod=P(); check(bind(driver,"cuModuleLoadData",I,[C.POINTER(P),P])(C.byref(mod),C.cast(ptx,P))); kernel=P(); check(bind(driver,"cuModuleGetFunction",I,[C.POINTER(P),P,C.c_char_p])(C.byref(kernel),mod,b"contact_partner"))
    cap=active=6
    stride=8
    # 0/1 overlap across cells; 2/3 coincide; 4 is isolated; 5 touches 0 but not 1.
    planes=[0.98,1.05,4.,4.,8.,0.84]+[0.]*(5*cap)+[.1,.1,.1,.1,.1,.075]+[1.]*cap
    ids=list(range(active))+[0xffffffff]*(stride-active)
    valid=[0]*(active*27); starts=[0]*(active*27); counts=[0]*(active*27)
    candidates=[[1,5],[0],[3],[2],[],[0]]
    for lane, js in enumerate(candidates):
        for offset, other in enumerate(js):
            q=lane*27+offset; valid[q]=1; starts[q]=other; counts[q]=1
    ranges=starts+counts
    out=[0xffffffff]*active; status=[0,0]
    def alloc(vals, typ):
        arr=(typ*len(vals))(*vals); ptr=C.c_void_p(); check(bind(driver,"cuMemAlloc_v2",I,[C.POINTER(C.c_ulonglong),SZ])(C.cast(C.byref(ptr),C.POINTER(C.c_ulonglong)),C.sizeof(arr))); check(bind(driver,"cuMemcpyHtoD_v2",I,[C.c_ulonglong,P,SZ])(ptr.value,C.cast(arr,P),C.sizeof(arr))); return ptr
    da=alloc(planes,C.c_float); di=alloc(ids,C.c_uint); dr=alloc(ranges,C.c_uint); dvld=alloc(valid,C.c_uint); dout=alloc(out,C.c_uint); ds=alloc(status,C.c_uint)
    args=(P*9)(*[C.cast(C.byref(x),P) for x in (da,di,dr,dvld,dout,ds)],C.cast(C.pointer(C.c_uint(cap)),P),C.cast(C.pointer(C.c_uint(active)),P),C.cast(C.pointer(C.c_uint(stride)),P))
    check(bind(driver,"cuLaunchKernel",I,[P,I,I,I,I,I,I,I,P,C.POINTER(P),C.POINTER(P)])(kernel,1,1,1,32,1,1,0,None,args,None)); check(bind(driver,"cuCtxSynchronize",I,[])())
    got=(C.c_uint*active)(); check(bind(driver,"cuMemcpyDtoH_v2",I,[P,C.c_ulonglong,SZ])(C.cast(got,P),dout.value,C.sizeof(got)))
    assert list(got)==[0xffffffff,0,3,2,0xffffffff,0], list(got)
    st=(C.c_uint*2)(); check(bind(driver,"cuMemcpyDtoH_v2",I,[P,C.c_ulonglong,SZ])(C.cast(st,P),ds.value,C.sizeof(st))); assert list(st)==[0,2], list(st)
    print("PASS: boundary overlap, coincidence, isolated and multi-contact particles")
    if emit_ptx:
        (ROOT / "kernels/contact_partner.generated.ptx").write_bytes(b"\n".join(x.rstrip() for x in ptx.value.splitlines()).rstrip()+b"\n")


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument("--emit-ptx",action="store_true")
    test_contact_partner_nvrtc_execution(parser.parse_args().emit_ptx)
