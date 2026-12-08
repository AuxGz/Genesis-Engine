"""Hermes Desktop Windows client smoke, without model inference or active-profile writes.

Run with the payload's tools/python-3.14*/python.exe and pass its agent-payload directory.
The ordinary Python executable or packaged venv redirector may not find bundled dependencies.
"""
import json
import os
from pathlib import Path
import site
import socket
import subprocess
import sys
import tempfile
import time

payload = Path(sys.argv[1]).resolve(strict=True)
site.addsitedir(str(payload / 'venv/Lib/site-packages'))
sys.path.insert(0, str(payload / 'hermes-agent'))
here = Path(__file__).resolve().parent
root = here.parents[1]
cli = root / 'target/debug/genesis.exe'
server = here / 'target/debug/genesis-mcp-rust.exe'
assert cli.is_file() and server.is_file(), 'build both native executables first'
with tempfile.TemporaryDirectory(prefix='genesis-hermes-smoke-') as home:
    private = str(Path(home) / 'profile')
    Path(private).mkdir()
    os.environ['HERMES_HOME'] = private
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        address = f'127.0.0.1:{sock.getsockname()[1]}'
    env = dict(os.environ, LOCALAPPDATA=home)
    daemon = subprocess.Popen([cli, 'serve', '--listen', address], env=env, stdout=subprocess.DEVNULL)
    try:
        from tools.mcp_tool_discovery import register_mcp_servers
        from tools.mcp_tool_lifecycle import shutdown_mcp_servers
        from tools.registry import registry

        def invoke_cli(*arguments):
            p = subprocess.run([cli, *arguments, '--connect', address, '--json'], env=env, cwd=root,
                               capture_output=True, timeout=10)
            assert p.returncode == 0, (arguments, p.returncode)
            return json.loads(p.stdout)

        for _ in range(60):
            try:
                invoke_cli('session', 'list')
                break
            except AssertionError:
                assert daemon.poll() is None
                time.sleep(.1)
        else:
            raise AssertionError('daemon not ready')
        created = invoke_cli('session', 'create', '--config', 'experiments/phase1-aquatic.json')
        sid = created['session_id']
        invoke_cli('session', 'step', '--id', sid, '--ticks', '2', '--revision', '1')
        try:
            names = register_mcp_servers({'genesis_smoke': {'command': str(server), 'args': [],
                'env': {'GENESIS_CLI_PATH': str(cli), 'GENESIS_CONNECT': address, 'LOCALAPPDATA': home},
                'trust': 'untrusted', 'tools': {'include': ['session_list']}, 'connect_timeout': 12}})
            matching = [name for name in names if 'genesis_smoke' in name and name.endswith('session_list')]
            assert len(matching) == 1, f'Hermes read-only discovery result: {names!r}'
            name = matching[0]
            assert registry.get_entry(name) is not None, 'Hermes did not register the read-only tool'
            response = registry.dispatch(name, {})
            response = json.loads(response) if isinstance(response, str) else response
            actual = json.loads(response['result'])
            assert actual['data'] == invoke_cli('session', 'list', '--limit', '16')['data']
            assert actual['data']['sessions'][0]['tick'] == '2'
            print('PASS: Hermes native registry dispatched session_list; live daemon tick 2 matches authenticated CLI')
        finally:
            shutdown_mcp_servers()
    finally:
        daemon.terminate()
        daemon.wait(timeout=10)
