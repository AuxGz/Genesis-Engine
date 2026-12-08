"""Compile and execute heterogeneous Stokes kernel through Torch's NVRTC/CUDA."""
import ctypes as C
import math
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "kernels/stokes_coefficients.cu"


def test_stokes_coefficients_nvrtc_execution(emit_ptx=False):
    import torch
    assert torch.cuda.is_available(), "CUDA device required for this verification"
    libdir = pathlib.Path(torch.__file__).parent / "lib"
    # Torch bundles NVRTC 12.0 and matching 12.4-built-in header payload.
    dll_dirs = [os.add_dll_directory(str(libdir))]
    nvrtc_path = libdir / "nvrtc64_120_0.dll"
    nvrtc = C.CDLL(str(nvrtc_path))
    driver = C.WinDLL("nvcuda.dll") if os.name == "nt" else C.CDLL("libcuda.so.1")
    def bind(lib, name, restype, argtypes):
        fn = getattr(lib, name); fn.restype = restype; fn.argtypes = argtypes; return fn
    I, P, SZ = C.c_int, C.c_void_p, C.c_size_t
    check_nv = bind(nvrtc, "nvrtcGetErrorString", C.c_char_p, [I])
    def nvcheck(code):
        assert code == 0, check_nv(code).decode()
    prog = P()
    text = b"\n".join((ROOT / "kernels" / name).read_bytes() for name in (
        "stokes_coefficients.cu", "stokes_advance.cu", "stokes_status.cu", "stokes_convert.cu"
    ))
    nvcheck(bind(nvrtc, "nvrtcCreateProgram", I, [C.POINTER(P), C.c_char_p, C.c_char_p, I, C.POINTER(C.c_char_p), C.POINTER(C.c_char_p)])(C.byref(prog), text, b"stokes_coefficients.cu", 0, None, None))
    compile_fn = bind(nvrtc, "nvrtcCompileProgram", I, [P, I, C.POINTER(C.c_char_p)])
    options = (C.c_char_p * 2)(b"--gpu-architecture=compute_89", b"--std=c++14")
    compile_code = compile_fn(prog, len(options), options)
    if compile_code:
        log_size = SZ(); bind(nvrtc, "nvrtcGetProgramLogSize", I, [P, C.POINTER(SZ)])(prog, C.byref(log_size))
        log = C.create_string_buffer(log_size.value); bind(nvrtc, "nvrtcGetProgramLog", I, [P, C.c_char_p])(prog, log)
        raise AssertionError(log.value.decode(errors="replace"))
    nvcheck(compile_code)
    size = SZ()
    nvcheck(bind(nvrtc, "nvrtcGetPTXSize", I, [P, C.POINTER(SZ)])(prog, C.byref(size)))
    ptx = C.create_string_buffer(size.value)
    nvcheck(bind(nvrtc, "nvrtcGetPTX", I, [P, C.c_char_p])(prog, ptx))
    bind(nvrtc, "nvrtcDestroyProgram", I, [C.POINTER(P)])(C.byref(prog))

    check_cu = bind(driver, "cuGetErrorName", I, [I, C.POINTER(C.c_char_p)])
    def cucheck(code):
        if code:
            name = C.c_char_p(); check_cu(code, C.byref(name)); raise AssertionError(name.value.decode() if name.value else str(code))
    cucheck(bind(driver, "cuInit", I, [I])(0))
    device = I(); cucheck(bind(driver, "cuDeviceGet", I, [C.POINTER(I), I])(C.byref(device), 0))
    ctx = P(); cucheck(bind(driver, "cuCtxCreate_v2", I, [C.POINTER(P), I, I])(C.byref(ctx), 0, device))
    module = P(); cucheck(bind(driver, "cuModuleLoadData", I, [C.POINTER(P), P])(C.byref(module), C.cast(ptx, P)))
    kernel = P(); cucheck(bind(driver, "cuModuleGetFunction", I, [C.POINTER(P), P, C.c_char_p])(C.byref(kernel), module, b"stokes_coefficients"))
    capacity = 5
    # Deliberately unequal SI masses/radii, one neutral particle, plus invalid mass.
    radii = [3.2e-6, 5.1e-6, 2.7e-6, 4.4e-6, 2.0e-6]
    masses = [2.1e-12, 8.3e-12, 997.0 * (4.0 * math.pi * radii[2]**3 / 3.0), 4.2e-12, 0.0]
    state = [0.0] * (8 * capacity)
    for i, (m, r) in enumerate(zip(masses, radii)):
        state[6 * capacity + i] = m; state[7 * capacity + i] = r
    state[3 * capacity:4 * capacity] = [0.002, -0.001, 0.001, 1.0, 0.0]
    output = [0.0] * (4 * capacity)
    def alloc(values):
        arr = (C.c_float * len(values))(*values); ptr = P()
        cucheck(bind(driver, "cuMemAlloc_v2", I, [C.POINTER(C.c_ulonglong), SZ])(C.cast(C.byref(ptr), C.POINTER(C.c_ulonglong)), C.sizeof(arr)))
        cucheck(bind(driver, "cuMemcpyHtoD_v2", I, [C.c_ulonglong, P, SZ])(ptr.value, C.cast(arr, P), C.sizeof(arr)))
        return ptr
    sdev, odev = alloc(state), alloc(output)
    cap, live = C.c_uint(capacity), C.c_uint(capacity)
    rho, mu, gx, gy, gz = (C.c_float(x) for x in (997.0, 1.13e-3, 1.25, -2.5, -9.81))
    args = (P * 9)(C.cast(C.byref(sdev), P), C.cast(C.byref(odev), P), C.cast(C.byref(cap), P), C.cast(C.byref(live), P), *(C.cast(C.byref(x), P) for x in (rho, mu, gx, gy, gz)))
    cucheck(bind(driver, "cuMemsetD8_v2", I, [C.c_ulonglong, C.c_ubyte, SZ])(odev.value, 0x5a, len(output) * C.sizeof(C.c_float)))
    cucheck(bind(driver, "cuLaunchKernel", I, [P, I, I, I, I, I, I, I, P, C.POINTER(P), C.POINTER(P)])(kernel, 1, 1, 1, capacity, 1, 1, 0, None, args, None))
    cucheck(bind(driver, "cuCtxSynchronize", I, [])())
    result = (C.c_float * len(output))()
    cucheck(bind(driver, "cuMemcpyDtoH_v2", I, [P, C.c_ulonglong, SZ])(C.cast(result, P), odev.value, C.sizeof(result)))
    for i in range(4):
        m, r = masses[i], radii[i]
        buoyancy_factor = 1.0 - 997.0 * (4.0 * math.pi * r**3 / 3.0) / m
        expected = [1.25 * buoyancy_factor, -2.5 * buoyancy_factor, -9.81 * buoyancy_factor, m / (6.0 * math.pi * 1.13e-3 * r)]
        for plane, want in enumerate(expected):
            got = result[plane * capacity + i]
            assert math.isfinite(got) and math.isclose(got, want, rel_tol=3e-6, abs_tol=3e-6), (i, plane, got, want)
    for plane in range(4):
        assert math.isnan(result[plane * capacity + 4]), (plane, result[plane * capacity + 4])
    advance = P()
    cucheck(bind(driver, "cuModuleGetFunction", I, [C.POINTER(P), P, C.c_char_p])(C.byref(advance), module, b"stokes_advance"))
    candidate = alloc(state)
    dt, ux, uy, uz = (C.c_float(x) for x in (0.025, 0.001, 0.0, 0.0))
    advance_args = (P * 11)(*(C.cast(C.byref(x), P) for x in (sdev, odev, candidate, cap, live, dt, ux, uy, uz, rho, mu)))
    cucheck(bind(driver, "cuLaunchKernel", I, [P, I, I, I, I, I, I, I, P, C.POINTER(P), C.POINTER(P)])(advance, 1, 1, 1, capacity, 1, 1, 0, None, advance_args, None))
    cucheck(bind(driver, "cuCtxSynchronize", I, [])())
    next_state = (C.c_float * len(state))()
    original = (C.c_float * len(state))()
    for dst, src in ((next_state, candidate), (original, sdev)):
        cucheck(bind(driver, "cuMemcpyDtoH_v2", I, [P, C.c_ulonglong, SZ])(C.cast(dst, P), src.value, C.sizeof(dst)))
    assert list(original) == [C.c_float(v).value for v in state]
    for i in range(3):
        m, r = original[6 * capacity+i], original[7 * capacity+i]
        tau = m / (6 * math.pi * mu.value * r)
        buoyancy = 1 - rho.value * 4 * math.pi * r**3 / (3*m)
        decay = math.exp(-dt.value / tau)
        q = -tau * math.expm1(-dt.value / tau)
        for axis, (u, g) in enumerate(zip((ux.value, uy.value, uz.value), (gx.value, gy.value, gz.value))):
            relative = original[(3+axis)*capacity+i] - u
            a = g * buoyancy
            expected_v = u + relative * decay + a*q
            expected_x = original[axis*capacity+i] + u*dt.value + relative*q + a*tau*(dt.value-q)
            assert math.isclose(next_state[axis*capacity+i], expected_x, rel_tol=1e-5, abs_tol=1e-10)
            assert math.isclose(next_state[(3+axis)*capacity+i], expected_v, rel_tol=1e-5, abs_tol=1e-9)
    for i in (3,4):
        assert all(math.isnan(next_state[plane*capacity+i]) for plane in range(6))
    assert list(next_state[6*capacity:]) == list(original[6*capacity:])
    print("PASS: resident Stokes coefficients to analytic advance; neutral, terminal approach, Reynolds rejection, source unchanged")
    # Invalid fluid/viscosity must produce explicit NaN status on every output plane.
    mu.value = 0.0
    cucheck(bind(driver, "cuLaunchKernel", I, [P, I, I, I, I, I, I, I, P, C.POINTER(P), C.POINTER(P)])(kernel, 1, 1, 1, capacity, 1, 1, 0, None, args, None))
    cucheck(bind(driver, "cuCtxSynchronize", I, [])())
    cucheck(bind(driver, "cuMemcpyDtoH_v2", I, [P, C.c_ulonglong, SZ])(C.cast(result, P), odev.value, C.sizeof(result)))
    assert all(math.isnan(result[plane * capacity + i]) for plane in range(4) for i in range(capacity))
    if emit_ptx:
        normalized = b"\n".join(line.rstrip() for line in ptx.value.splitlines()).rstrip() + b"\n"
        (ROOT / "kernels/stokes_stage.generated.ptx").write_bytes(normalized)
    print("PASS: NVRTC compute_89 compile, CUDA launch, eight-plane input, four-plane SI oracle, neutral and invalid status")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--emit-ptx", action="store_true")
    test_stokes_coefficients_nvrtc_execution(parser.parse_args().emit_ptx)
