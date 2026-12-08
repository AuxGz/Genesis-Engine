#!/usr/bin/env python3
"""Integration proof: Go observes an actual Rust/CUDA session without mutation."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]


def executable(value: str) -> Path:
    path = Path(value).resolve(strict=True)
    if path.suffix.lower() != '.exe' or not path.is_file():
        raise argparse.ArgumentTypeError('select the built Windows executable explicitly')
    return path


def run(rust: Path, client: Path, scratch: Path) -> None:
    config = (ROOT / 'experiments/phase1-aquatic.json').resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix='hybrid-p0-daemon-', dir=scratch) as tmp:
        fixture = Path(tmp)
        profile = fixture / 'profile'
        profile.mkdir()
        env = dict(os.environ, LOCALAPPDATA=str(profile), TMP=str(fixture), TEMP=str(fixture), TMPDIR=str(fixture))
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as port:
            port.bind(('127.0.0.1', 0))
            endpoint = '127.0.0.1:' + str(port.getsockname()[1])

        def call(argv: list, label: str, *, ok: bool = True) -> dict:
            result = subprocess.run(argv, cwd=fixture, env=env, capture_output=True, timeout=10)
            try:
                payload = json.loads(result.stdout)
            except (json.JSONDecodeError, UnicodeDecodeError):
                raise RuntimeError(f'{label}: no JSON response; exit={result.returncode}') from None
            if (result.returncode == 0) != ok or payload.get('ok') is not ok:
                raise RuntimeError(f'{label}: unexpected response; exit={result.returncode}')
            return payload

        def cli(*args: str, ok: bool = True) -> dict:
            return call([rust, 'session', *args, '--connect', endpoint, '--json'], 'Rust session '+args[0], ok=ok)

        def go(*args: str) -> dict:
            return call([client, '--connect', endpoint, *args], 'Go session '+args[0])

        def state(response: dict) -> tuple:
            return response['session_id'], response['tick'], response['revision'], response['data']['state']

        with (fixture / 'daemon.log').open('wb') as log:
            daemon = subprocess.Popen([rust, 'serve', '--listen', endpoint], cwd=fixture, env=env,
                                      stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 15
                while True:
                    try:
                        ready = cli('list')
                        break
                    except RuntimeError:
                        if daemon.poll() is not None or time.monotonic() >= deadline:
                            raise RuntimeError(f'Rust daemon did not authenticate; exit={daemon.poll()}') from None
                        time.sleep(0.1)
                assert ready['data']['sessions'] == go('list')['data']['sessions'] == []

                created = cli('create', '--config', str(config))
                session = created['session_id']
                assert isinstance(session, str) and session.startswith('s')
                before = cli('status', '--id', session)
                initial = state(go('status', session))
                assert initial == state(before) and initial[:3] == (session, '0', 1)
                assert go('list')['data']['sessions'] == cli('list')['data']['sessions']

                committed = cli('step', '--id', session, '--revision', '1', '--ticks', '3')
                assert (committed['tick'], committed['revision']) == ('3', 2)
                paused = cli('pause', '--id', session, '--revision', '2')
                assert (paused['tick'], paused['revision']) == ('3', 3)
                expected = state(cli('status', '--id', session))
                assert expected == (session, '3', 3, 'PAUSED')
                for _ in range(2):
                    assert state(go('status', session)) == expected
                stale = cli('step', '--id', session, '--revision', '1', '--ticks', '1', ok=False)
                assert stale['error']['code'] == 'CONFLICT'
                assert state(go('status', session)) == state(cli('status', '--id', session)) == expected
                assert go('list')['data']['sessions'] == cli('list')['data']['sessions']

                cli('close', '--id', session, '--revision', '3')
                assert cli('list')['data']['sessions'] == go('list')['data']['sessions'] == []
                print(f'PASS: Rust and Go observe session {session}; tick/revision 0/1 -> 3/3; '
                      'Go read-only, stale Step rejected, session removed on close')

                # The credential is scoped only to this daemon and isolated profile.
                # Stop accepting requests before changing permissions on its test file.
                daemon.terminate()
                daemon.wait(timeout=10)
                credential = profile / ('Genesis-Local-' + endpoint.rsplit(':', 1)[1]) / 'daemon.credential.dpapi'
                assert credential.is_file() and credential.resolve().is_relative_to(profile)

                def reject_credential(target: Path, launch_env: dict = env) -> None:
                    result = subprocess.run([client, '--connect', endpoint, 'list'], cwd=fixture,
                                            env=launch_env, capture_output=True, timeout=10)
                    assert result.returncode != 0 and not result.stdout
                    assert result.stderr.strip() == b'private Windows daemon credential unavailable', (
                        'credential should be refused before dialing the stopped daemon', target.name)

                # A valid credential can still be loaded with the daemon stopped;
                # it should fail at connection establishment, not on credential policy.
                closed = subprocess.run([client, '--connect', endpoint, 'list'], cwd=fixture,
                                        env=env, capture_output=True, timeout=10)
                assert closed.returncode != 0 and not closed.stdout
                assert b'127.0.0.1' in closed.stderr and b'credential unavailable' not in closed.stderr

                def icacls(target: Path, *permissions: str) -> None:
                    result = subprocess.run(['icacls.exe', str(target), *permissions], cwd=fixture,
                                            env=env, capture_output=True, timeout=10)
                    if result.returncode:
                        raise RuntimeError('icacls failed on the disposable fixture ACL')

                for target in (credential, credential.parent):
                    icacls(target, '/grant', '*S-1-1-0:(R)')
                    try:
                        reject_credential(target)
                    finally:
                        icacls(target, '/remove:g', '*S-1-1-0')
                print('PASS: Go refuses widened file and directory ACLs before dialing')

                directory = credential.parent
                relocated = directory.with_name('relocated-valid-credential')
                directory.rename(relocated)
                try:
                    # Both paths are generated inside the isolated test profile. A
                    # junction requires neither administrator nor symlink privileges.
                    junction = subprocess.run(['cmd.exe', '/d', '/c', 'mklink', '/J',
                                               directory.name, relocated.name], cwd=profile,
                                              env=env, capture_output=True, timeout=10)
                    if junction.returncode:
                        raise RuntimeError('could not create the disposable junction fixture')
                    assert (directory / credential.name).is_file()
                    reject_credential(directory)
                finally:
                    if directory.is_junction():
                        directory.rmdir()
                    relocated.rename(directory)
                print('PASS: Go refuses a junction to an otherwise valid credential directory')

                alias = fixture / 'profile-alias'
                junction = subprocess.run(['cmd.exe', '/d', '/c', 'mklink', '/J', alias.name, profile.name],
                                          cwd=fixture, env=env, capture_output=True, timeout=10)
                if junction.returncode:
                    raise RuntimeError('could not create the disposable ancestor junction fixture')
                try:
                    assert (alias / directory.name / credential.name).is_file()
                    reject_credential(alias, dict(env, LOCALAPPDATA=str(alias)))
                finally:
                    if alias.is_junction():
                        alias.rmdir()
                print('PASS: Go refuses a profile ancestor junction before dialing')
            finally:
                if daemon.poll() is None:
                    daemon.terminate()
                    try:
                        daemon.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        daemon.kill()
                        daemon.wait(timeout=10)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rust', type=executable, required=True)
    parser.add_argument('--go-client', type=executable, required=True)
    parser.add_argument('--scratch', type=Path, required=True)
    values = parser.parse_args()
    run(values.rust, values.go_client, values.scratch.resolve(strict=True))
