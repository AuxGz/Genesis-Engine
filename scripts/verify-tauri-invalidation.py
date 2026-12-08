"""Probe desktop build-script invalidation using a completed jobs matrix target."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import time

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / '.genesis-local/tmp'


def run(args):
    matrix = args.matrix.resolve(strict=True)
    if not matrix.is_relative_to(TMP):
        raise ValueError('matrix must be a local benchmark run')
    mark = json.loads((matrix/'config.json').read_text(encoding='utf-8'))
    work = Path(mark['worktree']).resolve(strict=True)
    if not work.is_relative_to(ROOT/'.genesis-local/worktrees'):
        raise ValueError('refusing to modify sources outside benchmark worktrees')
    rows = [json.loads(line) for line in (matrix/'results.jsonl').read_text(encoding='utf-8').splitlines()]
    selected, = [r for r in rows if r['case']==f'desktop-j{args.jobs}-c0-clean-0' and not r['exit'] and not r['abort_reason']]
    command = selected['argv']
    target = Path(command[command.index('--target-dir')+1])
    dest = matrix/('invalidation-'+args.variant)
    dest.mkdir()
    lock = TMP/'cargo-job-matrix.lock'
    with lock.open('x',encoding='utf-8') as f:
        f.write(f'{os.getpid()} invalidation-{args.variant}\n')
    try:
        check(args, matrix, mark, work, command, target, dest)
    finally:
        lock.unlink()


def check(args, matrix, mark, work, command, target, dest):
    env = os.environ.copy()
    for k in list(env):
        if k.startswith(('CARGO_BUILD_', 'CARGO_TARGET_', 'CARGO_PROFILE_')) or k in {
            'TAURI_CONFIG','REMOVE_UNUSED_COMMANDS','RUSTFLAGS','CARGO_ENCODED_RUSTFLAGS','RUSTC','RUSTC_WRAPPER',
            'RUSTC_WORKSPACE_WRAPPER','CARGO_INCREMENTAL'}:
            del env[k]
    env.update(TMP=str(TMP),TEMP=str(TMP),TMPDIR=str(TMP),
               CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER=str(matrix/'link-timer.exe'),
               GENESIS_BENCH_CLANG=shutil.which('clang.exe'))
    git = env.get('GENESIS_BENCH_GIT',r'C:\Program Files\Git\cmd\git.exe')
    def git_read(*parts):
        return sp.check_output([git,*parts],cwd=work,env=env,text=True).strip()
    assert git_read('rev-parse','HEAD') == mark['base'] and not git_read('status','--porcelain')
    tauri = work/'desktop/app/src-tauri'
    script = tauri/'build.rs'
    body = script.read_bytes()
    if args.variant=='candidate':
        script.write_bytes((ROOT/'desktop/app/src-tauri/build.rs').read_bytes())
        assert script.read_bytes()!=body

    def sample(label, override=None):
        log=dest/f'{label}.txt'
        with log.open('wb') as out:
            start=time.perf_counter_ns()
            child=sp.Popen(command,cwd=work,env=dict(env,GENESIS_BENCH_LINK_LOG=str(dest/f'{label}.link.tsv'),**(override or {})),
                           stdout=out,stderr=sp.STDOUT)
            try:
                result=child.wait(timeout=180)
            except sp.TimeoutExpired:
                sp.run(['taskkill.exe','/pid',str(child.pid),'/t','/f'],timeout=20,check=True,stdout=out,stderr=sp.STDOUT)
                child.wait(timeout=20)
                result=124
            elapsed=time.perf_counter_ns()-start
        report=(target/'cargo-timings/cargo-timing.html').read_text(encoding='utf-8')
        units=json.JSONDecoder().raw_decode(report[re.search(r'const UNIT_DATA\s*=\s*',report).end():])[0]
        dirty=[line.strip() for line in log.read_text(errors='replace').splitlines()
               if 'Dirty genesis-desktop ' in line]
        event=dict(case=label,elapsed_ns=elapsed,exit=result,unit_count=len(units),
                   tauri_script_runs=sum(u['name']=='genesis-desktop' and u['mode']=='run-custom-build' for u in units),dirty=dirty)
        with (dest/'results.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
        if result: raise RuntimeError(f'build failed: {label}')
        return event

    try:
        sample('prime')
        assert sample('noop')['unit_count']==0
        for name,path,extra in (
            ('config',tauri/'tauri.conf.json',b'\n '),
            ('capabilities',tauri/'capabilities/README.md',b'\nTemporary test edit.\n'),
            ('icon',tauri/'icons/icon.ico',b'\x00'),
            ('dist',tauri.parent/'dist/index.html',b'\n<!-- Tauri build invalidation probe -->\n'),
        ):
            saved=path.read_bytes()
            try:
                path.write_bytes(saved+extra)
                record=sample(name)
                if args.variant=='candidate':
                    assert record['unit_count'] > 0
                    assert record['tauri_script_runs'] == (0 if name == 'dist' else 1)
            finally:
                path.write_bytes(saved)
            sample(f'{name}-restore')
        assert sample('tauri-config-env', {'TAURI_CONFIG':'{"productName":"GENESIS Audit"}'})['tauri_script_runs']==1
        sample('tauri-config-env-restore')
        assert sample('final-noop')['unit_count']==0
    finally:
        if args.variant=='candidate': script.write_bytes(body)
    assert not git_read('status','--porcelain')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('matrix',type=Path)
    p.add_argument('--jobs',choices=('1','2','4','8','auto'),required=True)
    p.add_argument('--variant',choices=('baseline','candidate'),required=True)
    run(p.parse_args())
