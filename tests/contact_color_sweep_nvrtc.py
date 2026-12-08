"""Independent CPU oracle and explicit NVRTC ABI gate for contact color sweeps.

Run CPU oracle: python tests/contact_color_sweep_nvrtc.py --cpu-only
GPU execution requires the exact checked ABI in kernels/contact_color_sweep.cu;
unknown entry points or signatures are rejected rather than guessed.
"""
import argparse
import math
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "kernels/contact_color_sweep.cu"

# Capacity 6, active 4: (0,1) and (2,3) form two independent contact pairs;
# a later color connects those pairs. Inactive lanes must remain untouched.
CAPACITY = 6
ACTIVE = 4
PAIR_COUNT = 2
INITIAL = {
    "x": (0., .8, 2.2, 3., 99., 101.),
    "vx": (2., 0., 2., 0., 77., 88.),
    "radius": (.75,) * CAPACITY,
    "mass": (1., 1., 1., 3., 9., 11.),
}
PAIRS = ((0, 1), (2, 3))
# Sequential colors share arena. Second color reuses particle 1, so its
# impulse must consume velocity written by the first color.
COLOR_GROUPS = (PAIRS, ((1, 2),))


def apply_color_delta_reference(velocities, pairs):
    """FP64 1D inelastic impulses; mutate velocity state between colors."""
    result = list(velocities)
    for i, j in pairs:
        dx = INITIAL["x"][j] - INITIAL["x"][i]
        if abs(dx) >= INITIAL["radius"][i] + INITIAL["radius"][j]:
            continue
        n = 1. if dx > 0. else -1.
        closing = (result[j] - result[i]) * n
        if closing < 0.:
            mi, mj = INITIAL["mass"][i], INITIAL["mass"][j]
            impulse = -closing / (1. / mi + 1. / mj)
            result[i] -= impulse / mi * n
            result[j] += impulse / mj * n
    return result


def expected_sequential_velocities():
    velocities = list(INITIAL["vx"])
    for group in COLOR_GROUPS:
        velocities = apply_color_delta_reference(velocities, group)
    return tuple(velocities)


def expected_delta_v():
    """Closed-form 1D perfectly inelastic impulses, independent of CUDA code."""
    dv = [0.] * CAPACITY
    for i, j in PAIRS:
        mi, mj = INITIAL["mass"][i], INITIAL["mass"][j]
        vi, vj = INITIAL["vx"][i], INITIAL["vx"][j]
        n = 1. if INITIAL["x"][j] > INITIAL["x"][i] else -1.
        closing = (vj - vi) * n
        if closing < 0.:
            impulse = -closing / (1. / mi + 1. / mj)
            dv[i] -= impulse / mi * n
            dv[j] += impulse / mj * n
    return tuple(dv)


class ContactColorSweepCpuOracle(unittest.TestCase):
    def test_fixture_pairs_are_disjoint_and_strict_overlaps(self):
        self.assertEqual(len({v for edge in PAIRS for v in edge}), 2 * len(PAIRS))
        for i, j in PAIRS:
            self.assertLess(abs(INITIAL["x"][j] - INITIAL["x"][i]),
                            INITIAL["radius"][i] + INITIAL["radius"][j])

    def test_known_pair_deltas_match_closed_form(self):
        self.assertEqual(expected_delta_v(), (-1., 1., -1.5, .5, 0., 0.))

    def test_pair_impulses_conserve_momentum_and_do_not_increase_energy(self):
        dv = expected_delta_v()
        for i, j in PAIRS:
            m1, m2 = INITIAL["mass"][i], INITIAL["mass"][j]
            v1, v2 = INITIAL["vx"][i], INITIAL["vx"][j]
            self.assertTrue(math.isclose(m1 * dv[i] + m2 * dv[j], 0., abs_tol=1e-14))
            before = .5 * m1 * v1**2 + .5 * m2 * v2**2
            after = .5 * m1 * (v1 + dv[i])**2 + .5 * m2 * (v2 + dv[j])**2
            expected_after = .5 * (m1 + m2) * ((m1 * v1 + m2 * v2) / (m1 + m2))**2
            self.assertTrue(math.isclose(after, expected_after, abs_tol=1e-14))
            self.assertLessEqual(after, before + 1e-14)
            self.assertTrue(math.isclose(v1 + dv[i], v2 + dv[j], abs_tol=1e-14))

    def test_padded_particle_outputs_are_zero(self):
        self.assertEqual(expected_delta_v()[ACTIVE:], (0., 0.))


def test_contact_color_sweep_nvrtc_execution(emit_ptx=False):
    """Launch single and sequential groups on real CUDA driver allocations."""
    import ctypes as C
    import os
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

    prog=P(); text=SOURCE.read_bytes() + b'''\nextern "C" __global__ void apply_velocity_delta(float* arena, const float* delta_v, unsigned capacity) {\n  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;\n  if (i < capacity) { arena[3u*capacity+i] += delta_v[i]; arena[4u*capacity+i] += delta_v[capacity+i]; arena[5u*capacity+i] += delta_v[2u*capacity+i]; }\n}\n'''
    text += b"\n" + SOURCE.with_name("contact_color_residual.cu").read_bytes()
    check(bind(nvrtc,"nvrtcCreateProgram",I,[C.POINTER(P),C.c_char_p,C.c_char_p,I,C.POINTER(C.c_char_p),C.POINTER(C.c_char_p)])(C.byref(prog),text,b"contact_color_sweep.cu",0,None,None),nvrtc)
    opts=(C.c_char_p*2)(b"--gpu-architecture=compute_89",b"--std=c++14")
    rc=bind(nvrtc,"nvrtcCompileProgram",I,[P,I,C.POINTER(C.c_char_p)])(prog,2,opts)
    if rc:
        n=SZ(); bind(nvrtc,"nvrtcGetProgramLogSize",I,[P,C.POINTER(SZ)])(prog,C.byref(n)); log=C.create_string_buffer(n.value); bind(nvrtc,"nvrtcGetProgramLog",I,[P,C.c_char_p])(prog,log); raise AssertionError(log.value.decode())
    n=SZ(); bind(nvrtc,"nvrtcGetPTXSize",I,[P,C.POINTER(SZ)])(prog,C.byref(n)); ptx=C.create_string_buffer(n.value); bind(nvrtc,"nvrtcGetPTX",I,[P,C.c_char_p])(prog,ptx); bind(nvrtc,"nvrtcDestroyProgram",I,[C.POINTER(P)])(C.byref(prog))
    check(bind(driver,"cuInit",I,[I])(0)); dev=I(); check(bind(driver,"cuDeviceGet",I,[C.POINTER(I),I])(C.byref(dev),0)); ctx=P(); check(bind(driver,"cuCtxCreate_v2",I,[C.POINTER(P),I,I])(C.byref(ctx),0,dev)); mod=P(); check(bind(driver,"cuModuleLoadData",I,[C.POINTER(P),P])(C.byref(mod),C.cast(ptx,P))); kernel=P(); check(bind(driver,"cuModuleGetFunction",I,[C.POINTER(P),P,C.c_char_p])(C.byref(kernel),mod,b"contact_color_sweep"))
    planes=[0.]* (8*CAPACITY)
    # The fixture is 1D. Keep all other position/velocity planes zero.
    planes[0:CAPACITY]=INITIAL["x"]; planes[3*CAPACITY:4*CAPACITY]=INITIAL["vx"]
    planes[6*CAPACITY:7*CAPACITY]=INITIAL["radius"]; planes[7*CAPACITY:8*CAPACITY]=INITIAL["mass"]
    pairs=[v for group in COLOR_GROUPS for edge in group for v in edge]; out=[0.]*(3*CAPACITY); status=[0]
    def alloc(vals, typ):
        arr=(typ*len(vals))(*vals); ptr=C.c_void_p(); check(bind(driver,"cuMemAlloc_v2",I,[C.POINTER(C.c_ulonglong),SZ])(C.cast(C.byref(ptr),C.POINTER(C.c_ulonglong)),C.sizeof(arr))); check(bind(driver,"cuMemcpyHtoD_v2",I,[C.c_ulonglong,P,SZ])(ptr.value,C.cast(arr,P),C.sizeof(arr))); return ptr
    da=alloc(planes,C.c_float); dp=alloc(pairs,C.c_uint); dv=alloc(out,C.c_float); ds=alloc(status,C.c_uint)
    scalars=[C.c_uint(x) for x in (CAPACITY,ACTIVE,PAIR_COUNT)]
    args=(P*7)(*[C.cast(C.byref(x),P) for x in (da,dp,dv,ds,*scalars)])
    check(bind(driver,"cuLaunchKernel",I,[P,I,I,I,I,I,I,I,P,C.POINTER(P),C.POINTER(P)])(kernel,1,1,1,32,1,1,0,None,args,None)); check(bind(driver,"cuCtxSynchronize",I,[])())
    got=(C.c_float*(3*CAPACITY))(); check(bind(driver,"cuMemcpyDtoH_v2",I,[P,C.c_ulonglong,SZ])(C.cast(got,P),dv.value,C.sizeof(got)))
    expected=expected_delta_v()+ (0.,)*(2*CAPACITY)
    assert all(math.isclose(a,b,rel_tol=2e-6,abs_tol=2e-6) for a,b in zip(got,expected)), (list(got),expected)
    st=(C.c_uint*1)(); check(bind(driver,"cuMemcpyDtoH_v2",I,[P,C.c_ulonglong,SZ])(C.cast(st,P),ds.value,C.sizeof(st))); assert st[0]==0,st[0]
    launch = bind(driver, "cuLaunchKernel", I, [P,I,I,I,I,I,I,I,P,C.POINTER(P),C.POINTER(P)])
    clear = bind(driver, "cuMemsetD8_v2", I, [C.c_ulonglong, C.c_ubyte, SZ])
    read = bind(driver, "cuMemcpyDtoH_v2", I, [P, C.c_ulonglong, SZ])
    assert PAIR_COUNT > 1
    for blocks, expected_status in ((PAIR_COUNT, 0), (1, 8)):
        check(clear(dv.value, 0, C.sizeof(got)))
        check(clear(ds.value, 0, C.sizeof(st)))
        check(launch(kernel, blocks, 1, 1, 1, 1, 1, 0, None, args, None))
        check(bind(driver, "cuCtxSynchronize", I, [])())
        check(read(C.cast(st, P), ds.value, C.sizeof(st)))
        check(read(C.cast(got, P), dv.value, C.sizeof(got)))
        assert st[0] == expected_status, st[0]
        if expected_status:
            assert not any(got), list(got)
        else:
            assert all(math.isclose(a, b, rel_tol=2e-6, abs_tol=2e-6) for a, b in zip(got, expected)), list(got)
    apply = P()
    check(bind(driver, "cuModuleGetFunction", I, [C.POINTER(P), P, C.c_char_p])(C.byref(apply), mod, b"apply_velocity_delta"))
    apply_capacity = C.c_uint(CAPACITY)
    apply_args = (P * 3)(*[C.cast(C.byref(v), P) for v in (da, dv, apply_capacity)])
    offset = 0
    for group in COLOR_GROUPS:
        group_ptr = P(dp.value + offset * 2 * C.sizeof(C.c_uint))
        count = C.c_uint(len(group))
        group_args = (P * 7)(*[C.cast(C.byref(v), P) for v in (da, group_ptr, dv, ds, scalars[0], scalars[1], count)])
        check(clear(dv.value, 0, C.sizeof(got)))
        check(clear(ds.value, 0, C.sizeof(st)))
        check(launch(kernel, 1, 1, 1, 32, 1, 1, 0, None, group_args, None))
        check(read(C.cast(st, P), ds.value, C.sizeof(st)))
        assert st[0] == 0, st[0]
        check(launch(apply, 1, 1, 1, 32, 1, 1, 0, None, apply_args, None))
        offset += len(group)
    check(bind(driver, "cuCtxSynchronize", I, [])())
    final = (C.c_float * len(planes))()
    check(read(C.cast(final, P), da.value, C.sizeof(final)))
    observed = list(final[3 * CAPACITY:4 * CAPACITY])
    expected_seq = expected_sequential_velocities()
    assert expected_seq != tuple(INITIAL["vx"][i] + expected_delta_v()[i] for i in range(CAPACITY))
    assert all(math.isclose(a, b, rel_tol=2e-6, abs_tol=2e-6) for a, b in zip(observed, expected_seq)), (observed, expected_seq)
    assert observed[ACTIVE:] == list(INITIAL["vx"][ACTIVE:])
    print("PASS: sequential CUDA colors consume prior impulses in the same device arena")

    # Dense 12-particle, 3D lattice from the independent FP64 sweep oracle.
    # Each graph color is vertex-disjoint; each pass reads updated device state.
    from contact_coloring_oracle import TOLERANCE, dense12, enumerate_edges, color_edges, sweep
    points, radii, masses, velocities = dense12()
    edges = enumerate_edges(points, radii)
    colors = color_edges(edges)
    oracle = sweep(points, radii, masses, velocities, "colored")
    assert len(edges) > 1 and len(colors) > 1 and oracle["passes"] > 1
    dense_capacity, dense_active = len(points), len(points)
    dense_planes = [0.] * (8 * dense_capacity)
    for axis in range(3):
        dense_planes[axis*dense_capacity:(axis+1)*dense_capacity] = [p[axis] for p in points]
        dense_planes[(3+axis)*dense_capacity:(4+axis)*dense_capacity] = [v[axis] for v in velocities]
    dense_planes[6*dense_capacity:7*dense_capacity] = radii
    dense_planes[7*dense_capacity:8*dense_capacity] = masses
    dense_pairs = [index for group in colors for edge in group for index in edge[:2]]
    dense_da = alloc(dense_planes, C.c_float)
    dense_dp = alloc(dense_pairs, C.c_uint)
    dense_dv = alloc([0.]*(3*dense_capacity), C.c_float)
    dense_ds = alloc([0], C.c_uint)
    dense_scalars = [C.c_uint(dense_capacity), C.c_uint(dense_active)]
    dense_apply_capacity = C.c_uint(dense_capacity)
    dense_apply_args = (P*3)(*[C.cast(C.byref(v),P) for v in (dense_da,dense_dv,dense_apply_capacity)])
    dense_offset = 0
    dense_status = (C.c_uint*1)()
    for color in colors:
        group_count = C.c_uint(len(color))
        group_ptr = P(dense_dp.value + dense_offset*2*C.sizeof(C.c_uint))
        group_args = (P*7)(*[C.cast(C.byref(v),P) for v in
            (dense_da,group_ptr,dense_dv,dense_ds,dense_scalars[0],dense_scalars[1],group_count)])
        check(clear(dense_dv.value, 0, C.sizeof(C.c_float)*3*dense_capacity))
        check(clear(dense_ds.value, 0, C.sizeof(dense_status)))
        check(launch(kernel, 1, 1, 1, 32, 1, 1, 0, None, group_args, None))
        check(launch(apply, 1, 1, 1, 32, 1, 1, 0, None, dense_apply_args, None))
        dense_offset += len(color)
    for _ in range(oracle["passes"]-1):
        dense_offset = 0
        for color in colors:
            group_count = C.c_uint(len(color))
            group_ptr = P(dense_dp.value + dense_offset*2*C.sizeof(C.c_uint))
            group_args = (P*7)(*[C.cast(C.byref(v),P) for v in
                (dense_da,group_ptr,dense_dv,dense_ds,dense_scalars[0],dense_scalars[1],group_count)])
            check(clear(dense_dv.value, 0, C.sizeof(C.c_float)*3*dense_capacity))
            check(clear(dense_ds.value, 0, C.sizeof(dense_status)))
            check(launch(kernel, 1, 1, 1, 32, 1, 1, 0, None, group_args, None))
            check(read(C.cast(dense_status,P), dense_ds.value, C.sizeof(dense_status)))
            assert dense_status[0] == 0, dense_status[0]
            check(launch(apply, 1, 1, 1, 32, 1, 1, 0, None, dense_apply_args, None))
            dense_offset += len(color)
    check(bind(driver, "cuCtxSynchronize", I, [])())
    dense_final = (C.c_float*(8*dense_capacity))()
    check(read(C.cast(dense_final,P), dense_da.value, C.sizeof(dense_final)))
    observed_dense = [[dense_final[(3+k)*dense_capacity+i] for k in range(3)] for i in range(dense_active)]
    assert all(math.isfinite(x) for row in observed_dense for x in row), observed_dense
    residual = max(max(0., -sum((observed_dense[j][k]-observed_dense[i][k])*normal[k]
        for k in range(3))) for i,j,normal in edges)
    f32_allowance = 2e-7  # m/s: twice fixed 1e-7 oracle stop threshold
    assert residual <= TOLERANCE + f32_allowance, (residual, TOLERANCE, f32_allowance)
    for index in range(dense_active):
        for axis in range(3):
            assert abs(observed_dense[index][axis]-oracle["velocity"][index][axis]) <= 2e-6, (index, axis, observed_dense[index][axis], oracle["velocity"][index][axis])
    print(f"PASS: dense12 {len(edges)} edges, {len(colors)} colors, {oracle['passes']} sweeps; residual={residual:.3g} m/s")
    # Independent larger heterogeneous cases use same FP64 colored-sweep oracle.
    from contact_coloring_oracle import heterogeneous
    residual_kernel = P()
    check(bind(driver,"cuModuleGetFunction",I,[C.POINTER(P),P,C.c_char_p])(C.byref(residual_kernel),mod,b"contact_color_residual"))
    for count in (36, 72):
        hp, hr, hm, hv = heterogeneous(count, .055)
        # Evaluate the FP64 oracle on the exact values uploaded to FP32 storage.
        f32 = lambda value: C.c_float(value).value
        hp = [tuple(map(f32, point)) for point in hp]
        hr, hm = list(map(f32, hr)), list(map(f32, hm))
        hv = [tuple(map(f32, velocity)) for velocity in hv]
        he = enumerate_edges(hp, hr)
        hc = color_edges(he)
        ho = sweep(hp, hr, hm, hv, "colored")
        hplanes = [0.] * (8 * count)
        for axis in range(3):
            hplanes[axis*count:(axis+1)*count] = [p[axis] for p in hp]
            hplanes[(3+axis)*count:(4+axis)*count] = [v[axis] for v in hv]
        hplanes[6*count:7*count] = hr
        hplanes[7*count:8*count] = hm
        hpair_data = [index for group in hc for edge in group for index in edge[:2]]
        hda = alloc(hplanes, C.c_float)
        hdp = alloc(hpair_data, C.c_uint)
        hdv = alloc([0.]*(3*count), C.c_float)
        hds = alloc([0], C.c_uint)
        hmax = alloc([0], C.c_uint)
        hcapacity, hactive, happly_capacity = C.c_uint(count), C.c_uint(count), C.c_uint(count)
        happly_args = (P*3)(*[C.cast(C.byref(v),P) for v in (hda,hdv,happly_capacity)])
        hstatus = (C.c_uint*1)()
        he_count = C.c_uint(len(he))
        residual_args = (P*7)(*[C.cast(C.byref(v),P) for v in (hda,hdp,hmax,hds,hcapacity,hactive,he_count)])
        measured = C.c_float()
        limit = 128
        for sweeps in range(limit + 1):
            check(clear(hmax.value, 0, C.sizeof(measured)))
            check(clear(hds.value, 0, C.sizeof(hstatus)))
            check(launch(residual_kernel, (len(he)+31)//32, 1, 1, 32, 1, 1, 0, None, residual_args, None))
            check(read(C.cast(C.byref(measured), P), hmax.value, C.sizeof(measured)))
            check(read(C.cast(hstatus,P), hds.value, C.sizeof(hstatus)))
            assert hstatus[0] == 0 and math.isfinite(measured.value), (count, hstatus[0], measured.value)
            if measured.value <= TOLERANCE:
                break
            assert sweeps < limit, (count, measured.value)
            hoffset = 0
            for color in hc:
                hcount = C.c_uint(len(color))
                hgroup_ptr = P(hdp.value + hoffset*2*C.sizeof(C.c_uint))
                hargs = (P*7)(*[C.cast(C.byref(v),P) for v in
                    (hda,hgroup_ptr,hdv,hds,hcapacity,hactive,hcount)])
                check(clear(hdv.value, 0, C.sizeof(C.c_float)*3*count))
                check(clear(hds.value, 0, C.sizeof(hstatus)))
                check(launch(kernel, (len(color)+31)//32, 1, 1, 32, 1, 1, 0, None, hargs, None))
                check(read(C.cast(hstatus,P), hds.value, C.sizeof(hstatus)))
                assert hstatus[0] == 0, (count, hstatus[0])
                check(launch(apply, (count+31)//32, 1, 1, 32, 1, 1, 0, None, happly_args, None))
                hoffset += len(color)
        check(bind(driver, "cuCtxSynchronize", I, [])())
        hfinal = (C.c_float*(8*count))()
        check(read(C.cast(hfinal,P), hda.value, C.sizeof(hfinal)))
        hobserved = [[hfinal[(3+k)*count+i] for k in range(3)] for i in range(count)]
        assert all(math.isfinite(x) for row in hobserved for x in row), (count, "non-finite")
        hresidual = max((max(0., -sum((hobserved[j][k]-hobserved[i][k])*normal[k]
            for k in range(3))) for i,j,normal in he), default=0.)
        allowance = 2e-7
        assert hresidual <= TOLERANCE + allowance, (count, hresidual, TOLERANCE, allowance)
        hmax_error = max(abs(hobserved[i][k]-ho["velocity"][i][k])
            for i in range(count) for k in range(3))
        assert hmax_error <= 2e-6, (count, hmax_error)
        print(f"PASS: hetero{count} {len(he)} edges, {len(hc)} colors, {sweeps} adaptive sweeps; "
              f"GPU residual={measured.value:.3g} m/s, host residual={hresidual:.3g} m/s, max oracle error={hmax_error:.3g} m/s")
        for ptr in (hda,hdp,hdv,hds,hmax): check(bind(driver,"cuMemFree_v2",I,[C.c_ulonglong])(ptr.value))
    for ptr in (dense_da,dense_dp,dense_dv,dense_ds): check(bind(driver,"cuMemFree_v2",I,[C.c_ulonglong])(ptr.value))
    if emit_ptx:
        (ROOT/"kernels/contact_color_sweep.generated.ptx").write_bytes(b"\\n".join(x.rstrip() for x in ptx.value.splitlines()).rstrip()+b"\\n")
    for ptr in (da,dp,dv,ds): check(bind(driver,"cuMemFree_v2",I,[C.c_ulonglong])(ptr.value))
    check(bind(driver,"cuModuleUnload",I,[P])(mod)); check(bind(driver,"cuCtxDestroy_v2",I,[P])(ctx))
    print("PASS: CUDA disjoint contact group, multi-block parity, and underfilled-grid rejection")


def test_kernel_source_declares_checked_abi():
    source=SOURCE.read_text()
    for token in ("contact_color_sweep", "const float* arena", "const unsigned* pairs", "float* delta_v", "unsigned* status", "pair_count"):
        assert token in source, token
    assert "atomicOr(status,1u)" in source and "atomicOr(status,2u)" in source and "atomicOr(status,4u)" in source



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--emit-ptx", action="store_true")
    args = parser.parse_args()
    if args.cpu_only:
        unittest.main(argv=[__file__])
    else:
        test_contact_color_sweep_nvrtc_execution(args.emit_ptx)
