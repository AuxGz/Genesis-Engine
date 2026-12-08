"""Project-local sccache A/B; run only after other benchmark builds finish."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess as sp
import time

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / '.genesis-local/tmp'
BASE = '24e574915af0b51ca27dfb7e7d8463e6af699e23'
TOOLCHAIN = '+stable-x86_64-pc-windows-gnullvm'


def run(args):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', args.run_id):
        raise ValueError('run ID must be a simple directory name')
    exe = args.sccache.resolve(strict=True)
    if exe.name.lower() != 'sccache.exe' or not exe.is_relative_to(TMP):
        raise ValueError('select the locally verified benchmark sccache.exe')
    dest = TMP/args.run_id
    dest.mkdir()
    lock = TMP/'cargo-job-matrix.lock'
    with lock.open('x', encoding='utf-8') as fp:
        fp.write(f'{os.getpid()} {args.run_id}\n')
    try:
        matrix(args, exe, dest)
    finally:
        lock.unlink()


def matrix(args, exe, dest):
    env = dict(os.environ)
    for key in list(env):
        if key.startswith(('SCCACHE_', 'CARGO_BUILD_', 'CARGO_TARGET_', 'CARGO_PROFILE_')) or key in {
            'RUSTC','RUSTC_WRAPPER','RUSTC_WORKSPACE_WRAPPER','RUSTFLAGS','CARGO_ENCODED_RUSTFLAGS','CARGO_INCREMENTAL'}:
            del env[key]
    env.update(TMP=str(TMP),TEMP=str(TMP),TMPDIR=str(TMP))
    git = env.get('GENESIS_BENCH_GIT',r'C:\Program Files\Git\cmd\git.exe')
    source_a, source_b = [ROOT/'.genesis-local/worktrees'/f'sccache-{BASE[:7]}-{letter}' for letter in ('a','b')]

    def run_cmd(cmd, cwd, env=env, timeout=40):
        return sp.check_output(cmd,cwd=cwd,env=env,text=True,encoding='utf-8',timeout=timeout).strip()

    def check_source(work):
        if run_cmd([git,'rev-parse','HEAD'],work) != BASE or run_cmd([git,'status','--porcelain'],work):
            raise RuntimeError(f'worktree is not clean at {BASE}: {work}')

    for work in (source_a,source_b):
        if not work.exists():
            sp.run([git,'worktree','add','--detach',str(work),BASE],cwd=ROOT,env=env,check=True)
        check_source(work)
    with socket.socket() as s:
        s.bind(('127.0.0.1',0))
        port=s.getsockname()[1]
    config=dest/'sccache.toml'
    config.write_text('# Intentionally empty; use the isolated local disk backend from the environment.\n',encoding='utf-8')
    server_env=dict(env, SCCACHE_CONF=str(config), SCCACHE_DIR=str(dest/'cache'), SCCACHE_CACHE_SIZE='2G',
        SCCACHE_SERVER_PORT=str(port), SCCACHE_ALLOW_INCREMENTAL='1',
        SCCACHE_BASEDIRS=os.pathsep.join(map(str,(source_a,source_b,dest/'targets'))),
        SCCACHE_BASEDIRS_VERBATIM_ENV_DEPS='CARGO_MANIFEST_DIR,CARGO_MANIFEST_PATH,OUT_DIR')
    cache_env=dict(server_env,RUSTC_WRAPPER=str(exe))
    with exe.open('rb') as f:
        binary_sha=hashlib.file_digest(f,'sha256').hexdigest()
    (dest/'config.json').write_text(json.dumps(dict(base=BASE, jobs=args.jobs, rustc=run_cmd(['rustc',TOOLCHAIN,'-Vv'],source_a),
        cargo=run_cmd(['cargo',TOOLCHAIN,'-V'],source_a), sccache=run_cmd([str(exe),'--version'],source_a),
        sccache_exe_sha256=binary_sha, worktrees=[str(source_a),str(source_b)], cache_size='2G',incremental='Cargo dev default',
        note='Incremental compiler invocations kept uncached; shared dependency artifacts may hit. No remote config.'),indent=2),encoding='utf-8')

    def cache(*args):
        return run_cmd([str(exe),*args],source_a,server_env)

    def sample(label, work, target_name, cached, edit=False):
        target=dest/'targets'/target_name
        if label.endswith(('-clean','-cold','-warm','-cross')) and target.exists():
            raise RuntimeError('fresh target required')
        cmd=['cargo',TOOLCHAIN,'build','--locked','--offline',f'-j{args.jobs}','--workspace','--target-dir',str(target),
             '--config','build.build-dir='+json.dumps(str(target/'intermediate')),'--timings']
        source=work/'crates/genesis-engine/src/session.rs'
        original=source.read_bytes() if edit else None
        if cached: cache('--zero-stats')
        try:
            if edit: source.write_bytes(original+b'\n// Identical sccache benchmark edit.\n')
            with (dest/f'{label}.log').open('wb') as log:
                t=time.perf_counter_ns()
                child=sp.Popen(cmd,cwd=work,env=cache_env if cached else env,stdout=log,stderr=sp.STDOUT)
                try:
                    status=child.wait(timeout=600)
                except sp.TimeoutExpired:
                    sp.run(['taskkill.exe','/pid',str(child.pid),'/t','/f'],timeout=20,check=True,stdout=log,stderr=sp.STDOUT)
                    child.wait(timeout=20)
                    status=124
                elapsed=time.perf_counter_ns()-t
        finally:
            if edit: source.write_bytes(original)
        mark=dict(case=label,wall_ns=elapsed,exit=status,argv=cmd,checkout=str(work),target=str(target),cached=cached)
        if cached:
            stats=cache('--show-stats','--stats-format','json')
            (dest/f'{label}-stats.json').write_text(stats,encoding='utf-8')
            mark['stats_file']=f'{label}-stats.json'
        with (dest/'results.jsonl').open('a',encoding='utf-8') as f:
            f.write(json.dumps(mark)+'\n')
        print(f'{label}: {elapsed/1e9:.3f}s exit={status}',flush=True)
        if status: raise RuntimeError(f'{label} did not complete; do not use it as a successful benchmark')

    cache('--start-server')
    try:
        sample('control-clean',source_a,'control',False)
        sample('sccache-cold',source_a,'seed',True)
        sample('sccache-warm',source_a,'same-worktree-fresh',True)
        sample('sccache-cross',source_b,'other-worktree-fresh',True)
        for trial in range(3):
            cohorts=[('control','control',False),('sccache','same-worktree-fresh',True)]
            for label,target,cached in (cohorts if trial%2==0 else reversed(cohorts)):
                sample(f'{label}-reset-{trial}',source_a,target,cached)
                sample(f'{label}-edit-{trial}',source_a,target,cached,edit=True)
        for work in (source_a,source_b): check_source(work)
        for label in ('control','same-worktree-fresh','other-worktree-fresh'):
            exe_path=dest/'targets'/label/'debug/genesis.exe'
            response=json.loads(run_cmd([str(exe_path),'doctor','--json'],source_a))
            assert response.get('smoke_passed') is True and not response['blockers']
            (dest/f'{label}-doctor.json').write_text(json.dumps(dict(smoke_passed=True,smoke_runs=response['smoke_runs'],
                rust_target=response['rust_target']),indent=2),encoding='utf-8')
    finally:
        (dest/'server-final.txt').write_text(cache('--stop-server'),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_id')
    p.add_argument('--sccache',type=Path,required=True)
    p.add_argument('--jobs',type=int,choices=(1,2,4,8),required=True)
    run(p.parse_args())
