#!/usr/bin/env python3
"""Exercise Go MCP through Hermes' native registry in a disposable profile."""

import argparse
import json
import os
from pathlib import Path
import site
import socket
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parents[1]


def read_json(value):
    return json.loads(value) if isinstance(value, str) else value


def verify(rust: Path, mcp: Path, payload: Path, scratch: Path, verify_write: bool) -> None:
    required = payload / 'hermes-agent/tools/mcp_tool_discovery.py'
    if not (rust.is_file() and mcp.is_file() and required.is_file()):
        raise RuntimeError('select exact built binaries and the installed Hermes payload')

    with tempfile.TemporaryDirectory(prefix='hybrid-hermes-registry-', dir=scratch) as temporary:
        fixture = Path(temporary)
        profile = fixture / 'hermes'
        appdata = fixture / 'local'
        profile.mkdir()
        appdata.mkdir()
        # Set before loading any Hermes code. Do not copy settings, tokens, or credentials.
        os.environ['HERMES_HOME'] = str(profile)
        site.addsitedir(str(payload / 'venv/Lib/site-packages'))
        sys.path.insert(0, str(payload / 'hermes-agent'))
        from tools.mcp_tool_discovery import register_mcp_servers
        from tools.mcp_tool_lifecycle import shutdown_mcp_servers
        from tools.registry import registry

        env = dict(os.environ, LOCALAPPDATA=str(appdata), TMP=str(fixture), TEMP=str(fixture), TMPDIR=str(fixture))
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(('127.0.0.1', 0))
            endpoint = f'127.0.0.1:{sock.getsockname()[1]}'
        daemon = subprocess.Popen([rust, 'serve', '--listen', endpoint], cwd=fixture, env=env,
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        def call(*args):
            proc = subprocess.run([rust, 'session', *args, '--connect', endpoint, '--json'], cwd=fixture,
                                  env=env, capture_output=True, timeout=10)
            if proc.returncode:
                raise RuntimeError(f'Rust CLI {args[0]} exit {proc.returncode}')
            return json.loads(proc.stdout)

        try:
            deadline = time.monotonic() + 15
            while True:
                try:
                    call('list')
                    break
                except RuntimeError:
                    if daemon.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError('Rust daemon not ready') from None
                    time.sleep(0.1)
            sid = call('create', '--config', str(ROOT / 'experiments/phase1-aquatic.json'))['session_id']
            expected = call('step', '--id', sid, '--revision', '1', '--ticks', '2')
            assert (expected['tick'], expected['revision']) == ('2', 2)

            # Trusted mode applies only to this in-memory registration for the
            # disposable daemon, never to the user's active Hermes profile.
            server_args = ['--connect', endpoint]
            if verify_write:
                server_args.append('--allow-mutations')
            names = register_mcp_servers({'genesis_go_probe': {
                'command': str(mcp), 'args': server_args, 'trust': 'full' if verify_write else 'untrusted',
                'env': {'LOCALAPPDATA': str(appdata)}, 'connect_timeout': 15, 'timeout': 10,
            }})
            tools = {name.rsplit('_session_', 1)[-1]: name for name in names if 'genesis_go_probe' in name}
            assert set(tools) == ({'list', 'status', 'step', 'pause'} if verify_write else {'list', 'status'})

            def dispatch(tool, args):
                name = tools[tool]
                assert registry.get_entry(name) is not None
                wrapped = read_json(registry.dispatch(name, args))
                envelope = read_json(wrapped['result'])
                return read_json(envelope['result']) if set(envelope) == {'result'} else envelope

            def same_state(envelope, tick, revision, *, full=False):
                actual = call('status', '--id', sid)
                for key in ('ok', 'session_id', 'tick', 'revision'):
                    assert envelope[key] == actual[key], key
                assert envelope['data']['state'] == actual['data']['state']
                if full:
                    assert envelope['data'] == actual['data']
                assert (actual['tick'], actual['revision']) == (tick, revision)

            same_state(dispatch('status', {'session_id': sid}), '2', 2, full=True)
            print('PASS: isolated Hermes native registry invoked Go MCP session_status; Rust CUDA tick 2/revision 2')
            if verify_write:
                same_state(dispatch('step', {'session_id': sid, 'expected_revision': 2, 'ticks': 1}), '3', 3)
                paused = dispatch('pause', {'session_id': sid, 'expected_revision': 3})
                same_state(paused, '3', 4)
                assert paused['data']['state'] == 'PAUSED'
                print('PASS: isolated Hermes native registry invoked Go MCP Step/Pause; Rust CUDA tick 3/revision 4')
        finally:
            try:
                shutdown_mcp_servers()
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
    for name in ('rust', 'go-mcp', 'hermes-payload', 'scratch'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--verify-write', action='store_true')
    args = parser.parse_args()
    verify(*(path.resolve(strict=True) for path in (args.rust, args.go_mcp, args.hermes_payload, args.scratch)), args.verify_write)
