"""Serialize controlled Cargo compile trials; all outputs under the project."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
T = '+stable-x86_64-pc-windows-gnullvm'
TMP = ROOT / '.genesis-local/tmp'
STAMP = 'c578304'


def run(run_id, phase, base):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,79}', run_id):
        raise ValueError('run ID must be a simple directory name')
    if not re.fullmatch(r'[0-9a-f]{7}', base):
        raise ValueError('base must be a seven-character lowercase commit prefix')
    dest = TMP / run_id
    resume = phase in ('desktop-resume', 'desktop-capabilities')
    if resume:
        assert (dest/'genesis-link-timer.exe').is_file() and (dest/'desktop').is_dir()
    else:
        dest.mkdir()
    w = ROOT / '.genesis-local/worktrees' / f'compile-audit-{base}'
    env = os.environ.copy()
    for key in list(env):
        if key in {'CARGO_TARGET_DIR', 'CARGO_BUILD_BUILD_DIR', 'CARGO_BUILD_TARGET', 'RUSTFLAGS', 'CARGO_ENCODED_RUSTFLAGS', 'RUSTC_WRAPPER', 'RUSTC_WORKSPACE_WRAPPER', 'CARGO_INCREMENTAL'} or key.startswith('CARGO_PROFILE_'):
            env.pop(key)
    env.update(TMP=str(TMP), TEMP=str(TMP), TMPDIR=str(TMP))
    git = env.get("GENESIS_BENCH_GIT", "git")
    if not w.exists():
        subprocess.run([git, "worktree", "add", "--detach", str(w), base], cwd=ROOT, check=True, env=env)
    assert subprocess.check_output([git, "rev-parse", "--short=7", "HEAD"], cwd=w, text=True, env=env).strip() == base
    assert not subprocess.check_output([git, "status", "--porcelain"], cwd=w, env=env).strip()
    rust = subprocess.check_output(['rustc',T,'-Vv'],cwd=w,env=env,text=True)
    cargo = subprocess.check_output(['cargo',T,'-V'],cwd=w,env=env,text=True)
    clang = shutil.which('clang')
    assert clang, 'clang absent from PATH'
    clang_version = subprocess.check_output([clang,'--version'],text=True,cwd=w,env=env)
    wrapper = dest / 'genesis-link-timer.exe'
    if not resume:
        subprocess.run(['rustc',T,'--edition','2024',str(ROOT/'scripts/compile-link-timer.rs'),'-o',str(wrapper)],check=True,env=env,cwd=w)
    env.update(CARGO_TARGET_X86_64_PC_WINDOWS_GNULLVM_LINKER=str(wrapper), GENESIS_BENCH_CLANG=clang)
    with (dest/(f'{phase}-config.json' if resume else 'config.json')).open('w',encoding='utf-8') as config:
        json.dump(dict(sha=base, toolchain=rust, cargo=cargo, clang=clang_version, repository=str(w),
                       jobs=1, os_cache='warm or uncontrolled; clean means empty Cargo directories',
                       link_timer='clang child wall time, including linker driver overhead'),config,indent=2)

    def sample(label, verb, target, flags, touch=None, content=None):
        cmd = ['cargo',T,verb,'--locked','--offline','-j1','--target-dir',str(dest/target),'--timings','-vv',*flags]
        link = dest/f'{label}.link.tsv'
        sample_env = dict(env,GENESIS_BENCH_LINK_LOG=str(link))
        f = w/touch if touch else None
        original = f.read_bytes() if f else None
        with (dest/f'{label}.txt').open('wb') as log:
            try:
                if f: f.write_bytes(content if content is not None else original + b'\n// Compile-audit source invalidation.\n')
                start = time.perf_counter_ns()
                try:
                    timeout = 1350 if phase == 'desktop-long' else 950 if resume else 570
                    p = subprocess.run(cmd,cwd=w,env=sample_env,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
                    exit_code = p.returncode
                except subprocess.TimeoutExpired:
                    exit_code = 124
                end = time.perf_counter_ns()
            finally:
                if f: f.write_bytes(original)
        row = dict(case=label,wall_ns=end-start,exit=exit_code,command=cmd,touch=touch,link_log=link.name)
        html = dest/target/'cargo-timings'/'cargo-timing.html'
        if html.is_file(): shutil.copy2(html,dest/f'{label}.html')
        with (dest/'timings.jsonl').open('a',encoding='utf-8') as file:
            file.write(json.dumps(row)+'\n')
        print(f'{label}: {(end-start)/1e9:.3f} s exit={exit_code}',flush=True)
        return exit_code == 0

    if phase=='headless':
        full=['--workspace']
        if sample('headless-clean','build','headless',full):
            sample('headless-noop','build','headless',full)
            for crate,file in [('cli','crates/genesis-cli/src/daemon.rs'),('engine','crates/genesis-engine/src/session.rs'),('core','crates/genesis-core/src/command.rs'),('ptx','kernels/contact_counts.ptx')]:
                sample('reset-before-'+crate,'build','headless',full)
                sample('touch-'+crate,'build','headless',full,file)
            sample('targeted-core-check-clean','check','check-core',['-p','genesis-core'])
            sample('targeted-core-check-noop','check','check-core',['-p','genesis-core'])
            sample('headless-incremental','build','headless',full,'crates/genesis-engine/src/session.rs')
        sample('headless-check-clean','check','headless-check',full)
        sample('headless-check-noop','check','headless-check',full)
    elif phase in ('desktop','desktop-resume','desktop-long'):
        # Reuse only installed npm dependencies; build this checkout's assets.
        web = w/'desktop/app'
        dependencies = ROOT/'desktop/app/node_modules'
        assert dependencies.is_dir(), 'install pinned frontend dependencies before measuring'
        modules = web/'node_modules'
        if not modules.exists():
            subprocess.run(['cmd.exe', '/d', '/c', 'mklink', '/J', str(modules), str(dependencies)], cwd=web, env=env, check=True)
        assert modules.samefile(dependencies)
        npm = shutil.which('npm.cmd')
        assert npm, 'npm.cmd missing'
        for label, edit in ([] if resume else [('frontend-build', False), ('frontend-touch', True)]):
            cmd = [npm, 'run', 'build']
            source = web/'src/App.svelte'
            payload = source.read_bytes()
            if edit: source.write_bytes(payload+b'\n<!-- Compile-audit source invalidation. -->\n')
            try:
                with (dest/f'{label}.txt').open('wb') as log:
                    start = time.perf_counter_ns()
                    result = subprocess.run(cmd, cwd=web, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=90)
                    elapsed = time.perf_counter_ns()-start
            finally:
                if edit: source.write_bytes(payload)
            with (dest/'timings.jsonl').open('a',encoding='utf-8') as file:
                file.write(json.dumps(dict(case=label,command=cmd,wall_ns=elapsed,exit=result.returncode,touch='desktop/app/src/App.svelte' if edit else None))+'\n')
            print(f'{label}: {elapsed/1e9:.3f} s exit={result.returncode}',flush=True)
            result.check_returncode()
        flags=['--manifest-path','desktop/app/src-tauri/Cargo.toml']
        if sample('desktop-resume' if resume else 'desktop-clean','build','desktop',flags):
            sample('desktop-noop','build','desktop',flags)
            sample('desktop-touch-rust','build','desktop',flags,'desktop/app/src-tauri/src/session.rs' if (w/'desktop/app/src-tauri/src/session.rs').exists() else 'desktop/app/src-tauri/src/lib.rs')
            sample('desktop-reset','build','desktop',flags)
            sample('desktop-check-after-build','check','desktop',flags)
        nvrtc = Path(sys.executable).parent/'Lib/site-packages/torch/lib/nvrtc64_120_0.dll'
        if nvrtc.is_file():
            with (dest/'nvrtc.jsonl').open('wb') as raw:
                subprocess.run([sys.executable,'-B',str(ROOT/'scripts/measure-nvrtc.py'),str(nvrtc)],cwd=ROOT,env=env,stdout=raw,check=True,timeout=60)
        else:
            print('NVRTC not measured: selected Python has no expected DLL',flush=True)
    elif phase=='dev-debug':
        scenarios = [('dev-full-debug', []), ('dev-line-tables', ['--config','profile.dev.debug="line-tables-only"'])]
        for name, options in scenarios:
            flags = ['--workspace', *options]
            assert sample(f'{name}-clean','build',name,flags)
            for index in range(3):
                assert sample(f'{name}-reset-{index}','build',name,flags)
                assert sample(f'{name}-touch-{index}','build',name,flags,'crates/genesis-engine/src/session.rs')
            binary = dest/name/'debug/genesis.exe'
            doctor = subprocess.run([str(binary),'doctor','--json'],cwd=w,env=env,capture_output=True,check=True,timeout=30)
            checks = json.loads(doctor.stdout)
            assert checks['smoke_passed'] is True and checks['smoke_runs'] > 0 and not checks['blockers']
            (dest/f'{name}-validation.json').write_text(json.dumps(dict(exe_bytes=binary.stat().st_size,
                target=checks['rust_target'], smoke_runs=checks['smoke_runs'], smoke_passed=checks['smoke_passed']),indent=2),encoding='utf-8')
    elif phase=='desktop-capabilities':
        flags = ['--manifest-path','desktop/app/src-tauri/Cargo.toml']
        def acl_hashes():
            tree = dest/'desktop/debug/build/genesis-desktop'
            files = sorted(f for f in tree.glob('*/out/*.json') if f.name in ('capabilities.json','acl-manifests.json'))
            assert files, 'no generated Tauri ACL data'
            return {f.relative_to(tree).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
        assert sample('tauri-dir-absent-prime','build','desktop',flags)
        before = acl_hashes()
        for index in range(3):
            assert sample(f'tauri-dir-absent-noop-{index}','build','desktop',flags)
        directory = w/'desktop/app/src-tauri/capabilities'
        directory.mkdir()
        marker = directory/'README.md'
        try:
            marker.write_bytes((ROOT/'desktop/app/src-tauri/capabilities/README.md').read_bytes())
            assert sample('tauri-dir-present-prime','build','desktop',flags)
            for index in range(3):
                assert sample(f'tauri-dir-present-noop-{index}','build','desktop',flags)
            assert sample('tauri-dir-present-touch','build','desktop',flags,'desktop/app/src-tauri/src/lib.rs')
            after = acl_hashes()
            assert before == after, 'generated ACL changed'
            (dest/'tauri-acl-parity.json').write_text(json.dumps(dict(before=before,after=after),indent=2),encoding='utf-8')
        finally:
            marker.unlink(missing_ok=True)
            directory.rmdir()
    elif phase=='ab':
        f='crates/genesis-engine/build.rs'
        original=(w/f).read_bytes()
        narrow=original.replace(b'fn main() {',b'fn main() {\n    println!("cargo:rerun-if-changed=build.rs");',1)
        assert narrow!=original
        flags=['-p','genesis-cli']
        for variant,body in [('a-broad',original),('b-narrow',narrow)]:
            script = w/f
            try:
                script.write_bytes(body)
                assert sample(variant+'-prime','build',variant,flags)
                for index in range(3):
                    assert sample(f'{variant}-reset-{index}','build',variant,flags)
                    assert sample(f'{variant}-touch-{index}','build',variant,flags,'crates/genesis-engine/src/session.rs')
            finally:
                script.write_bytes(original)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('run_id')
    parser.add_argument('phase',choices=['headless','desktop','desktop-resume','desktop-long','desktop-capabilities','ab','dev-debug'])
    parser.add_argument('--base',default=STAMP)
    args=parser.parse_args()
    run(args.run_id,args.phase,args.base)
