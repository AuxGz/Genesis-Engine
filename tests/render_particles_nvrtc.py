"""Known-answer NVRTC/CUDA execution test for render_particles packing."""
import argparse
import ctypes as C
import math
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "kernels/render_particles.cu"
SENTINEL = -12345.25


def test_render_particles_nvrtc_execution(emit_ptx=False, check_ptx=False):
    import torch
    assert torch.cuda.is_available(), "CUDA device required for this verification"
    libdir = pathlib.Path(torch.__file__).parent / "lib"
    if os.name == "nt":
        os.add_dll_directory(str(libdir))
        nvrtc = C.CDLL(str(libdir / "nvrtc64_120_0.dll"))
        driver = C.WinDLL("nvcuda.dll")
    else:
        nvrtc = C.CDLL(str(libdir / "libnvrtc.so"))
        driver = C.CDLL("libcuda.so.1")
    I, P, SZ = C.c_int, C.c_void_p, C.c_size_t

    def bind(lib, name, restype, argtypes):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = restype, argtypes
        return fn

    def check(code, lib=driver):
        if code:
            if lib is nvrtc:
                bind(nvrtc, "nvrtcGetErrorString", C.c_char_p, [I])
                raise AssertionError(nvrtc.nvrtcGetErrorString(code).decode())
            name = C.c_char_p()
            bind(lib, "cuGetErrorName", I, [I, C.POINTER(C.c_char_p)])(code, C.byref(name))
            raise AssertionError(name.value.decode() if name.value else str(code))

    prog = P()
    source = SOURCE.read_bytes()
    check(bind(nvrtc, "nvrtcCreateProgram", I, [C.POINTER(P), C.c_char_p, C.c_char_p, I, C.POINTER(C.c_char_p), C.POINTER(C.c_char_p)])(C.byref(prog), source, b"render_particles.cu", 0, None, None), nvrtc)
    options = (C.c_char_p * 2)(b"--gpu-architecture=compute_89", b"--std=c++14")
    rc = bind(nvrtc, "nvrtcCompileProgram", I, [P, I, C.POINTER(C.c_char_p)])(prog, 2, options)
    if rc:
        n = SZ()
        bind(nvrtc, "nvrtcGetProgramLogSize", I, [P, C.POINTER(SZ)])(prog, C.byref(n))
        log = C.create_string_buffer(n.value)
        bind(nvrtc, "nvrtcGetProgramLog", I, [P, C.c_char_p])(prog, log)
        raise AssertionError(log.value.decode(errors="replace"))
    n = SZ()
    check(bind(nvrtc, "nvrtcGetPTXSize", I, [P, C.POINTER(SZ)])(prog, C.byref(n)), nvrtc)
    ptx = C.create_string_buffer(n.value)
    check(bind(nvrtc, "nvrtcGetPTX", I, [P, C.c_char_p])(prog, ptx), nvrtc)
    check(bind(nvrtc, "nvrtcDestroyProgram", I, [C.POINTER(P)])(C.byref(prog)), nvrtc)
    artifact = SOURCE.with_suffix(".ptx")
    canonical_ptx = b"\n".join(line.rstrip() for line in ptx.value.splitlines()).rstrip() + b"\n"
    if check_ptx:
        assert artifact.read_bytes().replace(b"\r\n", b"\n") == canonical_ptx, "bundled PTX does not match NVRTC output"

    check(bind(driver, "cuInit", I, [I])(0))
    device = I()
    check(bind(driver, "cuDeviceGet", I, [C.POINTER(I), I])(C.byref(device), 0))
    ctx = P()
    check(bind(driver, "cuCtxCreate_v2", I, [C.POINTER(P), I, I])(C.byref(ctx), 0, device))
    module = P()
    check(bind(driver, "cuModuleLoadData", I, [C.POINTER(P), P])(C.byref(module), C.cast(ptx, P)))
    kernel = P()
    check(bind(driver, "cuModuleGetFunction", I, [C.POINTER(P), P, C.c_char_p])(C.byref(kernel), module, b"render_particles"))

    capacity, active = 6, 5
    # Capacity-strided arena planes. Deliberately distinct axes and SI scale.
    arena = [0.0] * (8 * capacity)
    positions = [(2.0, -4.0, 1.0), (-3.0, 6.0, 9.0), (0.25, -0.5, 2.0)]
    radii = [0.5, 1.25, 0.125]
    for i, (xyz, radius) in enumerate(zip(positions, radii)):
        for axis in range(3):
            arena[axis * capacity + i] = xyz[axis]
        arena[6 * capacity + i] = radius
    # Non-finite position and non-positive radius must preserve lane sentinel.
    arena[3] = float("nan")
    arena[6 * capacity + 4] = -1.0
    output = [SENTINEL] * (4 * capacity)

    def alloc(values, typ):
        arr = (typ * len(values))(*values)
        ptr = P()
        check(bind(driver, "cuMemAlloc_v2", I, [C.POINTER(C.c_ulonglong), SZ])(C.cast(C.byref(ptr), C.POINTER(C.c_ulonglong)), C.sizeof(arr)))
        check(bind(driver, "cuMemcpyHtoD_v2", I, [C.c_ulonglong, P, SZ])(ptr.value, C.cast(arr, P), C.sizeof(arr)))
        return ptr

    arena_dev = alloc(arena, C.c_float)
    out_dev = alloc(output, C.c_float)
    cap, live = C.c_uint(capacity), C.c_uint(active)
    length, ex, ey, ez = (C.c_double(v) for v in (2.0, 8.0, 4.0, 6.0))
    args = (P * 8)(*(C.cast(C.byref(v), P) for v in (arena_dev, out_dev, cap, live, length, ex, ey, ez)))
    check(bind(driver, "cuLaunchKernel", I, [P, I, I, I, I, I, I, I, P, C.POINTER(P), C.POINTER(P)])(kernel, 1, 1, 1, capacity, 1, 1, 0, None, args, None))
    check(bind(driver, "cuCtxSynchronize", I, [])())
    got = (C.c_float * len(output))()
    check(bind(driver, "cuMemcpyDtoH_v2", I, [P, C.c_ulonglong, SZ])(C.cast(got, P), out_dev.value, C.sizeof(got)))

    scale = max(8.0, 4.0, 6.0)
    for i in range(len(positions)):
        expected = [*(v * 2.0 / scale for v in positions[i]), radii[i] * 2.0 / scale]
        for component, want in enumerate(expected):
            actual = got[4 * i + component]
            assert math.isclose(actual, want, rel_tol=0.0, abs_tol=1e-7), (i, component, actual, want)
    # Two invalid active float4 lanes and the inactive tail stay untouched.
    for i in range(len(positions), capacity):
        assert got[4 * i:4 * (i + 1)] == [SENTINEL] * 4, (i, got[4 * i:4 * (i + 1)])
    print("PASS: render_particles exact ABI, uniform max-extent normalization, invalid-lane and capacity-tail preservation")
    if emit_ptx:
        with artifact.open("xb") as f:
            f.write(canonical_ptx)
        print(f"GENERATED: {artifact.name}")
    if check_ptx:
        print(f"PASS: {artifact.name} matches regenerated NVRTC output")
    print("NOTE: ABI has no status/output channel; invalid inputs are signaled only by untouched output sentinel.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--emit-ptx", action="store_true")
    mode.add_argument("--check-ptx", action="store_true")
    args = parser.parse_args()
    test_render_particles_nvrtc_execution(args.emit_ptx, args.check_ptx)
