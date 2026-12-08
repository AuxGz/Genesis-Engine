"""Measure offline CUDA C++ -> PTX compilation, not Cargo build or runtime module load."""
import argparse
import ctypes as c
import hashlib
import json
import os
import pathlib
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('nvrtc', type=pathlib.Path)
    args = parser.parse_args()
    dll = args.nvrtc.resolve(strict=True)
    # NVRTC opens its builtins lazily during the first compile.
    dll_directory = os.add_dll_directory(str(dll.parent)) if os.name == 'nt' else None
    if dll_directory is not None:
        os.environ['PATH'] = str(dll.parent) + os.pathsep + os.environ.get('PATH', '')
    lib = c.CDLL(str(dll))
    ptr = c.c_void_p
    cint = c.c_int
    size = c.c_size_t

    def bind(name, *argtypes):
        fn = getattr(lib, name)
        fn.restype, fn.argtypes = cint, argtypes
        return fn

    def ok(code):
        if code != 0:
            raise RuntimeError(f'NVRTC returned {code}')

    version = bind('nvrtcVersion', c.POINTER(cint), c.POINTER(cint))
    major, minor = cint(), cint()
    ok(version(c.byref(major), c.byref(minor)))
    create = bind('nvrtcCreateProgram', c.POINTER(ptr), c.c_char_p, c.c_char_p,
                  cint, c.POINTER(c.c_char_p), c.POINTER(c.c_char_p))
    compile_program = bind('nvrtcCompileProgram', ptr, cint, c.POINTER(c.c_char_p))
    log_size = bind('nvrtcGetProgramLogSize', ptr, c.POINTER(size))
    get_log = bind('nvrtcGetProgramLog', ptr, c.c_char_p)
    ptx_size = bind('nvrtcGetPTXSize', ptr, c.POINTER(size))
    get_ptx = bind('nvrtcGetPTX', ptr, c.c_char_p)
    destroy = bind('nvrtcDestroyProgram', c.POINTER(ptr))
    flags = ['--gpu-architecture=compute_89', '--std=c++14']
    opts = (c.c_char_p * len(flags))(*(flag.encode() for flag in flags))
    for path in (ROOT/'kernels/contact_pair_offsets.cu', ROOT/'kernels/contact_pair_emit.cu'):
        expected = None
        source = path.read_bytes()
        for iteration in range(4):
            program = ptr()
            ok(create(c.byref(program), source, path.name.encode(), 0, None, None))
            try:
                start = time.perf_counter_ns()
                code = compile_program(program, len(flags), opts)
                ns = time.perf_counter_ns() - start
                if code:
                    n = size()
                    ok(log_size(program, c.byref(n)))
                    out = c.create_string_buffer(n.value)
                    ok(get_log(program, out))
                    raise RuntimeError(out.value.decode(errors='replace'))
                n = size()
                ok(ptx_size(program, c.byref(n)))
                out = c.create_string_buffer(n.value)
                ok(get_ptx(program, out))
                digest = hashlib.sha256(out.raw).hexdigest()
                if expected is None:
                    expected = digest
                assert digest == expected, 'NVRTC output varied across identical runs'
                print(json.dumps(dict(source=path.name, nvrtc=f'{major.value}.{minor.value}', flags=flags,
                    iteration=iteration, warmup=iteration==0, compile_ns=ns, ptx_bytes_including_nul=n.value,
                    source_sha256=hashlib.sha256(source).hexdigest(), ptx_sha256=digest)))
            finally:
                ok(destroy(c.byref(program)))


if __name__ == '__main__':
    main()
