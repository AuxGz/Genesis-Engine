"""Serial Windows Cargo job sweep with isolated targets and sampled host metrics."""
import argparse
import ctypes as C
from ctypes import wintypes as W
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as SP
import time

ROOT = Path(__file__).resolve().parents[1]
TMP = ROOT / '.genesis-local/tmp'
BASE = '24e574915af0b51ca27dfb7e7d8463e6af699e23'
TOOLCHAIN = '+stable-x86_64-pc-windows-gnullvm'
MIB = 1024**2


class Memory(C.Structure):
    _fields_ = [('length', W.DWORD), ('load', W.DWORD), *[(key, C.c_ulonglong) for key in (
        'total_phys', 'avail_phys', 'total_page', 'avail_page', 'total_virtual', 'avail_virtual', 'ext_virtual')]]


class Perf(C.Structure):
    _fields_ = [('size', W.DWORD), *[(key, C.c_size_t) for key in (
        'commit_total', 'commit_limit', 'commit_peak', 'phys_total', 'phys_available', 'sys_cache',
        'kernel_total', 'kernel_paged', 'kernel_nonpaged', 'page_size')],
        ('handle_count', W.DWORD), ('process_count', W.DWORD), ('thread_count', W.DWORD)]


class WindowsHost:
    def __init__(self):
        kernel = C.WinDLL('kernel32', use_last_error=True)
        self.memory = kernel.GlobalMemoryStatusEx
        self.memory.argtypes = [C.POINTER(Memory)]
        self.memory.restype = W.BOOL
        self.cpu = kernel.GetSystemTimes
        self.cpu.argtypes = [C.POINTER(W.FILETIME)] * 3
        self.cpu.restype = W.BOOL
        self.perf = kernel.K32GetPerformanceInfo
        self.perf.argtypes = [C.POINTER(Perf), W.DWORD]
        self.perf.restype = W.BOOL

    def sample(self):
        m, perf = Memory(), Perf()
        m.length, perf.size = C.sizeof(m), C.sizeof(perf)
        idle, system, user = W.FILETIME(), W.FILETIME(), W.FILETIME()
        if not (self.memory(C.byref(m)) and self.cpu(C.byref(idle), C.byref(system), C.byref(user))
                and self.perf(C.byref(perf), perf.size)):
            raise C.WinError(C.get_last_error())
        def ticks(ft):
            return (ft.dwHighDateTime << 32) | ft.dwLowDateTime
        return dict(t_ns=time.perf_counter_ns(), physical_used_bytes=m.total_phys-m.avail_phys,
                    physical_available_bytes=m.avail_phys, commit_bytes=perf.commit_total*perf.page_size,
                    commit_headroom_bytes=(perf.commit_limit-perf.commit_total)*perf.page_size,
                    idle=ticks(idle), total_cpu=ticks(system)+ticks(user))


def sha256(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def run(args):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', args.run_id):
        raise ValueError('run ID must be a simple directory name')
    if len(args.jobs) != len(set(args.jobs)):
        raise ValueError('duplicate job counts')
    dest = TMP / args.run_id
    if args.resume:
        if not (dest/'config.json').is_file(): raise ValueError('missing original matrix config')
    else:
        dest.mkdir()
    # Serialize clean and incremental builds across this harness's invocations.
    lock = TMP / 'cargo-job-matrix.lock'
    with lock.open('x', encoding='utf-8') as entry:
        entry.write(f'{os.getpid()} {args.run_id}\n')
    try:
        matrix(args, dest)
    finally:
        lock.unlink()


def matrix(args, dest):
    host = WindowsHost()
    work = ROOT / '.genesis-local/worktrees' / f'cargo-jobs-{BASE[:7]}'
    env = os.environ.copy()
    clear = {'CARGO_TARGET_DIR','CARGO_BUILD_BUILD_DIR','CARGO_BUILD_TARGET','CARGO_BUILD_JOBS',
             'CARGO_INCREMENTAL','CARGO_ENCODED_RUSTFLAGS','RUSTFLAGS','RUSTDOCFLAGS', 'RUSTC',
             'RUSTC_WRAPPER','RUSTC_WORKSPACE_WRAPPER','CARGO_BUILD_RUSTFLAGS','CARGO_BUILD_RUSTC',
             'CARGO_BUILD_RUSTC_WRAPPER','CARGO_BUILD_RUSTC_WORKSPACE_WRAPPER'}
    for key in list(env):
        if key in clear or key.startswith('CARGO_PROFILE_'):
            del env[key]
    env.update(TMP=str(TMP),TEMP=str(TMP),TMPDIR=str(TMP))
    git = env.get('GENESIS_BENCH_GIT', r'C:\Program Files\Git\cmd\git.exe')
    def output(cmd, cwd=work):
        return SP.check_output(cmd, cwd=cwd, env=env, text=True, encoding='utf-8').strip()
    if not work.exists():
        SP.run([git,'worktree','add','--detach',str(work),BASE], cwd=ROOT, env=env, check=True)
    if output([git,'rev-parse','HEAD']) != BASE or output([git,'status','--porcelain']):
        raise RuntimeError('source worktree is not clean at pinned baseline')
    clang = shutil.which('clang.exe')
    assert clang
    wrapper = dest / 'link-timer.exe'
    SP.run(['rustc',TOOLCHAIN,'--edition','2024', str(ROOT/'scripts/compile-link-timer.rs'),'-o',str(wrapper)],
           check=True,cwd=work,env=env)
    env.update(CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER=str(wrapper), GENESIS_BENCH_CLANG=clang)
    lockfiles = ['Cargo.lock','desktop/app/src-tauri/Cargo.lock','desktop/app/package-lock.json']
    preflight = host.sample()
    config = dict(base=BASE, rustc=output(['rustc',TOOLCHAIN,'-Vv']), cargo=output(['cargo',TOOLCHAIN,'-V']),
        clang=output([clang,'--version']), cpu_count=os.cpu_count(),
        process_cpu_count=getattr(os, 'process_cpu_count', lambda: None)(),
        active=C.WinDLL('kernel32').GetActiveProcessorCount(0xffff), worktree=str(work),
        lock_sha256={name:sha256(work/name) for name in lockfiles},
        job_order=args.jobs, scope=args.scope, preflight=preflight,
        samples=dict(clean=args.clean_repeats, warm=args.warm_repeats, period_s=0.25),
        metric_scope='Whole Windows host: sampled physical used RAM and commit; GetSystemTimes across logical CPUs. No process attribution.',
        linker_scope='clang child wall time including linker backend; aggregate can overlap with compile units',
        os_cache='uncontrolled; clean means fresh Cargo target and intermediate directories')
    previous = set()
    attempted = set()
    if args.resume:
        old = json.loads((dest/'config.json').read_text(encoding='utf-8'))
        for k in ('base','rustc','cargo','clang','lock_sha256','job_order','scope','samples'):
            if old[k]!=config[k]: raise ValueError(f'cannot resume a different benchmark: {k}')
        results = dest/'results.jsonl'
        if results.is_file():
            for row in map(json.loads, results.read_text(encoding='utf-8').splitlines()):
                key = row['scope'],row['jobs'],row['clean_index']
                if row['stage']=='clean' and (row['exit'] or row['abort_reason']): attempted.add(key)
                if not row['exit'] and not row['abort_reason'] and row['stage']=='restore' and row['trial']==args.warm_repeats-1:
                    previous.add(key)
                if not row['exit'] and not row['abort_reason'] and row['stage']=='clean' and not args.warm_repeats:
                    previous.add(key)
        with (dest/'resumes.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(config)+'\n')
    else:
        (dest/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    if args.scope in ('all','desktop'):
        web = work/'desktop/app'
        dependency = ROOT/'desktop/app/node_modules'
        if not dependency.is_dir() or any(
            json.loads((web/name).read_bytes()) != json.loads((ROOT/'desktop/app'/name).read_bytes())
            for name in ('package-lock.json', 'package.json')
        ):
            raise RuntimeError('existing npm dependencies missing or frontend lock differs from baseline')
        modules = web/'node_modules'
        if not modules.exists():
            SP.run(['cmd.exe','/d','/c','mklink','/J',str(modules),str(dependency)],check=True,cwd=web,env=env)
        assert modules.samefile(dependency)
        npm = shutil.which('npm.cmd')
        assert npm
        with (dest/'frontend.txt').open('wb') as log:
            start = time.perf_counter_ns()
            SP.run([npm,'run','build'], cwd=web, env=env, stdout=log, stderr=SP.STDOUT, check=True,timeout=180)
        frontend = dict(wall_ns=time.perf_counter_ns()-start, index_sha256=sha256(web/'dist/index.html'))
        (dest/'frontend.json').write_text(json.dumps(frontend),encoding='utf-8')

    def sample(scope, jobs, stage, clean_index, trial, target, source=None):
        tag=f'{scope}-j{jobs}-c{clean_index}-{stage}-{trial}'
        folder=dest/tag
        if folder.exists():
            for counter in range(1,100):
                tag = f'{scope}-j{jobs}-c{clean_index}-{stage}-{trial}-retry{counter}'
                folder = dest/tag
                if not folder.exists(): break
        folder.mkdir()
        flags=['--workspace'] if scope=='headless' else ['--manifest-path','desktop/app/src-tauri/Cargo.toml']
        cmd=['cargo',TOOLCHAIN,'build','--locked','--offline','--target-dir',str(target),'--timings','-vv',
             '--config', 'build.build-dir='+json.dumps(str(target / 'intermediate')), *flags]
        if jobs!='auto': cmd.append(f'-j{jobs}')
        if stage=='clean' and target.exists():
            raise RuntimeError(f'clean target already exists: {target}')
        link = folder/'link.tsv'
        link_parts = folder/'links'
        link_parts.mkdir()
        source_path = work/source if source else None
        original = source_path.read_bytes() if source_path else None
        saved = target/'cargo-timings/cargo-timing.html'
        saved_stamp = saved.stat().st_mtime_ns if saved.is_file() else None
        with (folder/'samples.jsonl').open('w',encoding='utf-8') as csv, (folder/'cargo.log').open('wb') as log:
            observed=[]
            def observe():
                row=host.sample()
                observed.append(row)
                csv.write(json.dumps(row)+'\n')
                return row
            if source_path:
                source_path.write_bytes(original + b'\n// Identical benchmark edit.\n')
            start = time.perf_counter_ns()
            reason=None
            try:
                observe()
                proc=SP.Popen(cmd,cwd=work,env=dict(env,GENESIS_BENCH_LINK_DIR=str(link_parts)),stdout=log,stderr=SP.STDOUT)
                try:
                    while proc.poll() is None:
                        current=observe()
                        if current['commit_headroom_bytes'] < 256*MIB:
                            reason='host commit headroom fell below 256 MiB'
                            break
                        if current['t_ns']-start > args.timeout*10**9:
                            reason='timeout'
                            break
                        try:
                            proc.wait(timeout=.25)
                        except SP.TimeoutExpired:
                            pass
                finally:
                    if proc.poll() is None:
                        stopped=SP.run(['taskkill.exe','/pid',str(proc.pid),'/t','/f'],stdout=log,stderr=SP.STDOUT,timeout=20)
                        proc.wait(timeout=20)
                        if stopped.returncode!=0:
                            raise RuntimeError('could not verify compile subtree termination; refusing next benchmark')
                last=observe()
                elapsed=time.perf_counter_ns()-start
            finally:
                if source_path: source_path.write_bytes(original)
        first=observed[0]
        total=last['total_cpu']-first['total_cpu']
        idle=last['idle']-first['idle']
        units=None
        if saved.is_file() and saved.stat().st_mtime_ns != saved_stamp:
            html=folder/'cargo-timing.html'; shutil.copy2(saved,html)
            text=html.read_text(encoding='utf-8')
            m=re.search(r'const UNIT_DATA\s*=\s*',text)
            if m:
                units=len(json.JSONDecoder().raw_decode(text[m.end():])[0])
        parts = sorted(link_parts.glob('*.tsv'),key=lambda p:(p.stat().st_mtime_ns,p.name))
        raw_links = ''.join(p.read_text() for p in parts)
        link.write_text(raw_links,encoding='utf-8')
        calls=[line.split('\t') for line in raw_links.splitlines() if line]
        peak=max(row['physical_used_bytes'] for row in observed)
        info=dict(case=tag, scope=scope, jobs=jobs, stage=stage, clean_index=clean_index, trial=trial,
                  argv=cmd, source=source, wall_ns=elapsed, exit=proc.returncode, abort_reason=reason,
                  stable_input=source is None, cargo_units=units, resource_samples=len(observed),
                  initial_physical_used_bytes=first['physical_used_bytes'], peak_physical_used_bytes=peak,
                  peak_over_initial_bytes=peak-first['physical_used_bytes'],
                  min_commit_headroom_bytes=min(row['commit_headroom_bytes'] for row in observed),
                  peak_commit_bytes=max(row['commit_bytes'] for row in observed),
                  cpu_busy_pct=100*(total-idle)/total if total>0 else None,
                  clang_calls=len(calls), clang_total_ns=sum(int(r[0]) for r in calls),
                  final_exe_clang_ns=next((int(r[0]) for r in reversed(calls) if len(r)>3 and r[3] in ('genesis','genesis_desktop')),None))
        with (dest/'results.jsonl').open('a',encoding='utf-8') as out: out.write(json.dumps(info)+'\n')
        print(f'{tag}: {elapsed/1e9:.3f}s exit={proc.returncode} cargo_units={units} peak_host_MiB={peak/MIB:.0f} abort={reason}',flush=True)
        return not reason and proc.returncode==0

    scopes=('headless','desktop') if args.scope=='all' else (args.scope,)
    for scope in scopes:
        edit='crates/genesis-engine/src/session.rs' if scope=='headless' else 'desktop/app/src-tauri/src/lib.rs'
        for clean_index in range(args.clean_repeats):
            order=args.jobs if clean_index%2==0 else list(reversed(args.jobs))
            for jobs in order:
                if (scope,jobs,clean_index) in previous|attempted:
                    continue
                target=dest/'targets'/f'{scope}-j{jobs}-c{clean_index}'
                if target.exists():
                    for counter in range(1,100):
                        target=dest/'targets'/f'{scope}-j{jobs}-c{clean_index}-retry{counter}'
                        if not target.exists(): break
                if shutil.disk_usage(dest).free < 5*1024**3:
                    raise RuntimeError('less than 5 GiB build volume headroom; completed runs retained')
                if not sample(scope,jobs,'clean',clean_index,0,target):
                    continue
                for index in range(args.warm_repeats):
                    if not sample(scope,jobs,'noop',clean_index,index,target): break
                    if not sample(scope,jobs,'edit',clean_index,index,target,edit): break
                    if not sample(scope,jobs,'restore',clean_index,index,target): break
    if output([git,'status','--porcelain']):
        raise RuntimeError('benchmark did not restore the baseline worktree')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    parser.add_argument('--scope',choices=('all','headless','desktop'),default='all')
    parser.add_argument('--jobs',nargs='+',choices=('1','2','4','8','auto'),default=['1','2','4','8','auto'])
    parser.add_argument('--clean-repeats',type=int,choices=(1,2,3),default=1)
    parser.add_argument('--warm-repeats',type=int,choices=(0,1,2,3),default=3)
    parser.add_argument('--timeout',type=int,default=1350)
    parser.add_argument('--resume',action='store_true',help='keep completed cohorts; fresh target for interrupted cohorts')
    run(parser.parse_args())
