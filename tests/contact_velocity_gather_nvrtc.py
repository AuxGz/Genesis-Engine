"""Run the actual CUDA gather kernel on a three-sphere chain using resident ping-pong arenas."""
import argparse
import ctypes as C
import os
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def run(emit):
    assert torch.cuda.is_available(), 'real CUDA device required'
    libdir = Path(torch.__file__).parent / 'lib'
    dll = os.add_dll_directory(str(libdir))
    nvrtc = C.CDLL(str(libdir / 'nvrtc64_120_0.dll'))
    driver = C.WinDLL('nvcuda.dll')
    P, I, Z, U = C.c_void_p, C.c_int, C.c_size_t, C.c_uint32

    def call(lib, name, types, *args):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = I, types
        rc = fn(*args)
        assert rc == 0, (name, rc)

    source = (ROOT / 'kernels/contact_velocity_gather.cu').read_bytes()
    prog, size = P(), Z()
    call(nvrtc, 'nvrtcCreateProgram', [C.POINTER(P), C.c_char_p, C.c_char_p, I, P, P],
         C.byref(prog), source, b'contact_velocity_gather.cu', 0, None, None)
    opts = (C.c_char_p * 2)(b'--gpu-architecture=compute_89', b'--std=c++14')
    call(nvrtc, 'nvrtcCompileProgram', [P, I, P], prog, len(opts), opts)
    call(nvrtc, 'nvrtcGetPTXSize', [P, C.POINTER(Z)], prog, C.byref(size))
    ptx = C.create_string_buffer(size.value)
    call(nvrtc, 'nvrtcGetPTX', [P, P], prog, ptx)
    call(nvrtc, 'nvrtcDestroyProgram', [C.POINTER(P)], C.byref(prog))
    active, capacity, stride = 3, 5, 4
    arena = torch.zeros((8, capacity), device='cuda', dtype=torch.float32)
    arena[0, :3] = torch.tensor([0, .9, 1.8], device='cuda')
    arena[3, :3] = torch.tensor([1., 0., -1.], device='cuda')
    arena[6, :3] = .5
    arena[7, :3] = 1
    ids = torch.tensor([0, 1, 2, -1], dtype=torch.int32, device='cuda')
    ranges = torch.zeros((2, active, 27), dtype=torch.int32, device='cuda')
    ranges[1, :, 0] = 3
    valid = torch.zeros((active, 27), dtype=torch.int32, device='cuda')
    valid[:, 0] = 1
    candidate = torch.full((3, capacity), 99., device='cuda')
    status = torch.zeros(1, dtype=torch.int32, device='cuda')
    module, kernel = P(), P()
    call(driver, 'cuModuleLoadData', [C.POINTER(P), P], C.byref(module), ptx)
    call(driver, 'cuModuleGetFunction', [C.POINTER(P), P, C.c_char_p], C.byref(kernel), module, b'contact_velocity_gather')
    def launch(degree):
        status.zero_()
        vals = [P(x.data_ptr()) for x in (arena, ids, ranges, valid, candidate, status)] + [U(capacity), U(active), U(stride), U(degree), C.c_float(.5), C.c_float(.0002)]
        args = (P * len(vals))(*(C.cast(C.byref(v), P) for v in vals))
        call(driver, 'cuLaunchKernel', [P, U,U,U,U,U,U,U,P,P,P], kernel, 1,1,1,32,1,1,0,
             P(torch.cuda.current_stream().cuda_stream), args, None)
    before = arena[:3].clone()
    for step in range(32):
        launch(2)
        arena[3:6, :3].copy_(candidate[:, :3])
        vx = candidate[0, :3].tolist()
        assert abs(sum(vx)) < 1e-6 and sum(v*v for v in vx) <= 2.000001
        assert abs(vx[0] - .75 ** (step+1)) < 1e-6, (step, vx)
    launch(2)
    assert status.item() == 0 and max(abs(v) for v in vx) < .0002
    assert torch.equal(arena[:3], before) and (candidate[:, 3:] == 99.).all().item()
    launch(1)
    assert status.item() == 1, 'reject a chain that violates the degree bound'
    call(driver, 'cuModuleUnload', [P], module)
    dll.close()
    if emit:
        (ROOT / 'kernels/contact_velocity_gather.generated.ptx').write_bytes(b'\n'.join(x.rstrip() for x in ptx.value.splitlines()).rstrip() + b'\n')
    print('PASS: CUDA chain gather converges, bounds energy, conserves momentum, rejects degree overflow')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--emit-ptx', action='store_true')
    run(p.parse_args().emit_ptx)
