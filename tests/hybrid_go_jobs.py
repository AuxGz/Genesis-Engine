#!/usr/bin/env python3
"""Verify Go CLI asynchronous jobs against Rust's CUDA owner using separate clients."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]


def verify(rust: Path, go: Path, scratch: Path) -> None:
    with tempfile.TemporaryDirectory(prefix='hybrid-go-jobs-', dir=scratch) as tmp:
        path = Path(tmp)
        profile = path / 'profile'
        profile.mkdir()
        env = dict(os.environ, LOCALAPPDATA=str(profile), TMP=tmp, TEMP=tmp, TMPDIR=tmp)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(('127.0.0.1', 0))
            endpoint = f'127.0.0.1:{sock.getsockname()[1]}'
        daemon = subprocess.Popen([rust, 'serve', '--listen', endpoint], env=env, cwd=path,
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        def invoke(args, *, error=None):
            result = subprocess.run(args, env=env, cwd=path, capture_output=True, timeout=12)
            if error is not None:
                assert result.returncode != 0 and not result.stdout and result.stderr.strip().decode() == error
                return None
            if result.returncode:
                raise RuntimeError(f'{Path(args[0]).name} exit {result.returncode}')
            return json.loads(result.stdout)

        def cli(*args):
            return invoke([rust, 'session', *args, '--connect', endpoint, '--json'])

        def client(*args, error=None):
            return invoke([go, '--connect', endpoint, *args], error=error)

        def poll(job_id, terminal):
            deadline = time.monotonic() + 20
            previous = 0
            while time.monotonic() < deadline:
                job = client('job-status', job_id)
                assert job['job_id'] == job_id
                ticks = int(job['confirmed_ticks'])
                assert previous <= ticks <= int(job['target_ticks'])
                if job['state'] == terminal:
                    return job
                assert job['state'] in ('RUNNING', 'CANCEL_REQUESTED')
                previous = ticks
                time.sleep(0.03)
            raise RuntimeError(f'Job did not reach {terminal} by deadline')

        try:
            deadline = time.monotonic() + 15
            while True:
                try:
                    cli('list')
                    break
                except RuntimeError:
                    if daemon.poll() is not None or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.1)
            cfg = str(ROOT / 'experiments/phase1-aquatic.json')
            created = cli('create', '--config', cfg)
            sid = created['session_id']
            other = cli('create', '--config', cfg)['session_id']
            before_other = cli('status', '--id', other)
            at1 = str(created['revision'])

            # Every call starts a fresh CLI child. The Start process exits before polling.
            started = client('job-start', sid, at1, '3')
            assert started['session_id'] == sid and started['confirmed_ticks'] == '0'
            complete = poll(started['job_id'], 'SUCCEEDED')
            assert complete['confirmed_ticks'] == complete['target_ticks'] == '3'
            current = cli('status', '--id', sid)
            assert current['tick'] == '3'
            client('job-start', sid, at1, '1', error='daemon error: CONFLICT')
            assert cli('status', '--id', sid)['revision'] == current['revision']

            started = client('job-start', sid, str(current['revision']), '10000')
            assert started['state'] == 'RUNNING' and started['confirmed_ticks'] == '0'
            job_id = started['job_id']
            client('job-start', sid, str(current['revision']), '1', error='daemon error: BUSY')
            requested = client('job-cancel', job_id)
            assert requested['state'] in ('CANCEL_REQUESTED', 'CANCELLED')
            stopped = poll(job_id, 'CANCELLED')
            count = int(stopped['confirmed_ticks'])
            assert 0 < count < 10000
            rust_job = cli('job-status', '--job-id', job_id)['data']
            assert rust_job['state'] == 'CANCELLED' and int(rust_job['confirmed_ticks']) == count
            after = cli('status', '--id', sid)
            time.sleep(.25)
            stable = cli('status', '--id', sid)
            assert after['tick'] == stable['tick'] == str(3 + count) and after['revision'] == stable['revision']
            after_other = cli('status', '--id', other)
            assert (before_other['tick'], before_other['revision']) == (after_other['tick'], after_other['revision'])
            print(f'PASS: Go CLI job completion, stale/busy rejection, cancel at {count}/10000; Rust parity and separate session preserved')
        finally:
            if daemon.poll() is None:
                daemon.terminate()
                try:
                    daemon.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    daemon.kill()
                    daemon.wait(timeout=5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('rust', 'go-cli', 'scratch'):
        parser.add_argument('--' + arg, required=True, type=Path)
    args = parser.parse_args()
    verify(*(v.resolve(strict=True) for v in (args.rust, args.go_cli, args.scratch)))
