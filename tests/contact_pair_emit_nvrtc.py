"""GPU acceptance gate for contact_pair_emit against contact_counts arena ABI.

Run on parent-owned CUDA worker: python tests/contact_pair_emit_nvrtc.py
Compiles the emitter with NVRTC and uses CPU-generated data matching the checked
range ABI (sorted dense IDs, disjoint ranges, validity flags, exclusive offsets).
"""
import ctypes as C
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = ROOT / "kernels/contact_pair_emit.cu"
OFFSETS_SOURCE = ROOT / "kernels/contact_pair_offsets.cu"
U32_MAX = 0xFFFFFFFF


def build_fixture(cap, positions, radii, width):
    """Build production ABI SoA arena and disjoint per-lane candidate ranges."""
    active = len(positions)
    ids = sorted(range(active), key=lambda i: tuple(
        int((positions[i][axis] // width)) for axis in range(3)) + (i,))
    keys = [tuple(int(positions[i][axis] // width) for axis in range(3))
            for i in ids]
    arena = [0.0] * (8 * cap)
    for i, xyz in enumerate(positions):
        for axis in range(3):
            arena[axis * cap + i] = xyz[axis]
        arena[6 * cap + i] = radii[i]
    # Exact equivalent of range lookup over lexicographically sorted cell keys;
    # each lane gets each of its 27 unique neighbor-cell ranges at most once.
    starts = [0] * (active * 27)
    lengths = [0] * (active * 27)
    valid = [0] * (active * 27)
    counts = [0] * active
    for lane, key in enumerate(keys):
        neighbor_keys = {(key[0] + dx, key[1] + dy, key[2] + dz)
                         for dx in (-1, 0, 1)
                         for dy in (-1, 0, 1)
                         for dz in (-1, 0, 1)}
        for q, neighbor in enumerate(sorted(neighbor_keys)):
            members = [p for p, other in enumerate(keys) if other == neighbor]
            if members:
                index = lane * 27 + q
                starts[index], lengths[index], valid[index] = members[0], len(members), 1
                for p in members:
                    j = ids[p]
                    if p > lane:
                        d2 = sum((positions[ids[lane]][a] - positions[j][a]) ** 2
                                 for a in range(3))
                        if d2 < (radii[ids[lane]] + radii[j]) ** 2:
                            counts[lane] += 1
    offsets = [0]
    for n in counts:
        offsets.append(offsets[-1] + n)
    # Emitter consumes ranges as starts plane followed by lengths plane.
    return arena, ids, starts + lengths, valid, counts, offsets


def test_contact_pair_emit_nvrtc_execution():
    import torch
    assert torch.cuda.is_available(), "CUDA device required; parent owns GPU acceptance run"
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

    # Fixture uses sparse/unsorted arena IDs but stable sort ties by ID.
    # Dense IDs here are deliberately non-cell-order in original arena order.
    width, cap = 2.0, 8
    positions = [(3.05, 0., 0.), (0.1, 0., 0.), (1.05, 0., 0.),
                 (6., 0., 0.), (0.9, 0., 0.), (7., 0., 0.)]
    radii = [0.6, 0.55, 0.55, 0.2, 0.55, 0.2]
    active = len(positions)
    arena, ids, ranges, valid, counts, offsets = build_fixture(cap, positions, radii, width)
    total = offsets[-1]
    expected = sorted((min(i, j), max(i, j))
                      for i in range(active) for j in range(i + 1, active)
                      if sum((positions[i][a] - positions[j][a]) ** 2 for a in range(3))
                      < (radii[i] + radii[j]) ** 2)
    assert total == len(expected)

    opts = (C.c_char_p * 2)(b"--gpu-architecture=compute_89", b"--std=c++14")

    def compile_source(path):
        prog = P(); source = path.read_bytes()
        check(bind(nvrtc, "nvrtcCreateProgram", I, [C.POINTER(P), C.c_char_p, C.c_char_p, I, C.POINTER(C.c_char_p), C.POINTER(C.c_char_p)])(C.byref(prog), source, path.name.encode(), 0, None, None), nvrtc)
        rc = bind(nvrtc, "nvrtcCompileProgram", I, [P, I, C.POINTER(C.c_char_p)])(prog, 2, opts)
        if rc:
            n = SZ(); bind(nvrtc, "nvrtcGetProgramLogSize", I, [P, C.POINTER(SZ)])(prog, C.byref(n)); log = C.create_string_buffer(n.value); bind(nvrtc, "nvrtcGetProgramLog", I, [P, C.c_char_p])(prog, log); raise AssertionError(log.value.decode())
        n = SZ(); bind(nvrtc, "nvrtcGetPTXSize", I, [P, C.POINTER(SZ)])(prog, C.byref(n)); ptx = C.create_string_buffer(n.value); bind(nvrtc, "nvrtcGetPTX", I, [P, C.c_char_p])(prog, ptx); bind(nvrtc, "nvrtcDestroyProgram", I, [C.POINTER(P)])(C.byref(prog))
        return ptx

    emit_ptx = compile_source(SOURCE); offsets_ptx = compile_source(OFFSETS_SOURCE)
    check(bind(driver, "cuInit", I, [I])(0)); dev = I(); check(bind(driver, "cuDeviceGet", I, [C.POINTER(I), I])(C.byref(dev), 0)); ctx = P(); check(bind(driver, "cuCtxCreate_v2", I, [C.POINTER(P), I, I])(C.byref(ctx), 0, dev)); mod = P(); check(bind(driver, "cuModuleLoadData", I, [C.POINTER(P), P])(C.byref(mod), C.cast(emit_ptx, P))); kernel = P(); check(bind(driver, "cuModuleGetFunction", I, [C.POINTER(P), P, C.c_char_p])(C.byref(kernel), mod, b"contact_pair_emit")); offsets_mod = P(); check(bind(driver, "cuModuleLoadData", I, [C.POINTER(P), P])(C.byref(offsets_mod), C.cast(offsets_ptx, P))); offsets_kernel = P(); check(bind(driver, "cuModuleGetFunction", I, [C.POINTER(P), P, C.c_char_p])(C.byref(offsets_kernel), offsets_mod, b"contact_pair_offsets"))

    def alloc(values, typ):
        arr = (typ * len(values))(*values); ptr = C.c_void_p()
        check(bind(driver, "cuMemAlloc_v2", I, [C.POINTER(C.c_ulonglong), SZ])(C.cast(C.byref(ptr), C.POINTER(C.c_ulonglong)), C.sizeof(arr)))
        check(bind(driver, "cuMemcpyHtoD_v2", I, [C.c_ulonglong, P, SZ])(ptr.value, C.cast(arr, P), C.sizeof(arr)))
        return ptr

    def launch(fn, grid, block, args):
        check(bind(driver, "cuLaunchKernel", I, [P, I, I, I, I, I, I, I, P, C.POINTER(P), C.POINTER(P)])(fn, grid, 1, 1, block, 1, 1, 0, None, args, None))

    def run(pair_capacity):
        sentinel = 0xA5A5A5A5
        sentinels = [sentinel] * max(1, pair_capacity * 2)
        da = alloc(arena, C.c_float); di = alloc(ids, C.c_uint); dr = alloc(ranges, C.c_uint); dv = alloc(valid, C.c_uint)
        dc = alloc(counts, C.c_uint); do = alloc([sentinel] * (active + 1), C.c_uint); dt = alloc([0], C.c_ulonglong)
        dp = alloc(sentinels, C.c_uint); ds = alloc([0], C.c_uint)
        active_arg, capacity_arg = C.c_uint(active), C.c_uint(pair_capacity)
        scan_args = (P * 6)(*[C.cast(C.byref(x), P) for x in (dc, do, dt, ds, active_arg, capacity_arg)])
        launch(offsets_kernel, 1, 1, scan_args); check(bind(driver, "cuCtxSynchronize", I, [])())
        scan_status, scanned_total = (C.c_uint * 1)(), (C.c_ulonglong * 1)()
        check(bind(driver, "cuMemcpyDtoH_v2", I, [P, C.c_ulonglong, SZ])(C.cast(scan_status, P), ds.value, C.sizeof(scan_status)))
        check(bind(driver, "cuMemcpyDtoH_v2", I, [P, C.c_ulonglong, SZ])(C.cast(scanned_total, P), dt.value, C.sizeof(scanned_total)))
        offsets_out = (C.c_uint * (active + 1))()
        check(bind(driver, "cuMemcpyDtoH_v2", I, [P, C.c_ulonglong, SZ])(C.cast(offsets_out, P), do.value, C.sizeof(offsets_out)))
        if pair_capacity >= total:
            assert scan_status[0] == 0, f"scan status={scan_status[0]}"
            assert scanned_total[0] == total, f"scan total={scanned_total[0]}, expected={total}"
            assert list(offsets_out) == offsets, f"scan offsets={list(offsets_out)}, expected={offsets}"
            cap_arg, width_arg = C.c_uint(cap), C.c_float(width)
            args = (P * 11)(*[C.cast(C.byref(x), P) for x in (da, di, dr, dv, do, dp, ds, cap_arg, active_arg, capacity_arg, width_arg)])
            launch(kernel, 1, 32, args); check(bind(driver, "cuCtxSynchronize", I, [])())
        else:
            assert scan_status[0] & 2, f"scan capacity overflow status={scan_status[0]}"
            assert scanned_total[0] == total, f"overflow total={scanned_total[0]}, expected={total}"
            assert list(offsets_out) == [sentinel] * (active + 1), f"overflow modified offsets: {list(offsets_out)}"
        out = (C.c_uint * len(sentinels))(); emit_status = (C.c_uint * 1)()
        check(bind(driver, "cuMemcpyDtoH_v2", I, [P, C.c_ulonglong, SZ])(C.cast(out, P), dp.value, C.sizeof(out)))
        check(bind(driver, "cuMemcpyDtoH_v2", I, [P, C.c_ulonglong, SZ])(C.cast(emit_status, P), ds.value, C.sizeof(emit_status)))
        for ptr in (ds, dp, dt, do, dc, dv, dr, di, da):
            check(bind(driver, "cuMemFree_v2", I, [C.c_ulonglong])(ptr.value))
        return list(out), emit_status[0]

    result, status = run(total)
    assert status == 0, f"full capacity status={status}"
    actual = [tuple(result[k:k + 2]) for k in range(0, 2 * total, 2)]
    assert sorted(actual) == expected, (sorted(actual), expected)
    _, overflow = run(max(0, total - 1))
    assert overflow & 2, f"scan overflow status={overflow}"
    check(bind(driver, "cuModuleUnload", I, [P])(mod)); check(bind(driver, "cuModuleUnload", I, [P])(offsets_mod))
    check(bind(driver, "cuCtxDestroy_v2", I, [P])(ctx))
    print(f"PASS: {len(expected)} canonical pairs, exact device scan, direct device offsets, untouched overflow offsets")


if __name__ == "__main__":
    test_contact_pair_emit_nvrtc_execution()
