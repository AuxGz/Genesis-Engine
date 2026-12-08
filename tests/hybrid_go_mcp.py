#!/usr/bin/env python3
"""Exercise Go MCP stdio against authenticated Rust/CUDA daemon; no job/Hermes claim."""
import argparse
import json
import os
from pathlib import Path
import queue
import socket
import subprocess
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = '2024-11-05'


def executable(value: str) -> Path:
    path = Path(value).resolve(strict=True)
    if path.suffix.lower() != '.exe' or not path.is_file():
        raise argparse.ArgumentTypeError('select the built Windows executable explicitly')
    return path


def content_json(result: dict):
    """Extract JSON while allowing MCP servers to use structuredContent."""
    if isinstance(result.get('structuredContent'), dict):
        payload = result['structuredContent']
        return payload['result'] if set(payload) == {'result'} else payload
    content = result.get('content')
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get('type') == 'text':
                try:
                    payload = json.loads(item['text'])
                    return payload['result'] if isinstance(payload, dict) and set(payload) == {'result'} else payload
                except (KeyError, TypeError, json.JSONDecodeError):
                    continue
    raise RuntimeError('MCP result has no JSON content')


def run(rust: Path, go_mcp: Path, scratch: Path, require_mutations: bool, go_cli: Path | None) -> None:
    config = (ROOT / 'experiments/phase1-aquatic.json').resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix='hybrid-go-mcp-', dir=scratch) as tmp:
        fixture = Path(tmp)
        profile = fixture / 'profile'
        profile.mkdir()
        env = dict(os.environ, LOCALAPPDATA=str(profile), TMP=str(fixture), TEMP=str(fixture), TMPDIR=str(fixture))
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            endpoint = f'127.0.0.1:{sock.getsockname()[1]}'
        log_path = fixture / 'daemon.log'

        def cli(*args: str, ok: bool = True) -> dict:
            proc = subprocess.run([rust, 'session', *args, '--connect', endpoint, '--json'], cwd=fixture,
                                  env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=15)
            try:
                payload = json.loads(proc.stdout)
            except (json.JSONDecodeError, UnicodeDecodeError):
                raise RuntimeError(f'Rust CLI {args[0]} returned no JSON; exit={proc.returncode}') from None
            if (proc.returncode == 0) != ok or payload.get('ok') is not ok:
                raise RuntimeError(f'Rust CLI {args[0]} unexpected result; exit={proc.returncode}')
            return payload

        def state(payload: dict) -> tuple:
            return payload['session_id'], payload['tick'], payload['revision'], payload['data']['state']

        def send(proc, message):
            proc.stdin.write((json.dumps(message, separators=(',', ':')) + '\n').encode('utf-8'))
            proc.stdin.flush()

        def read_reply(lines, method, ident):
            try:
                line = lines.get(timeout=12)
            except queue.Empty:
                raise RuntimeError(f'MCP {method} timed out') from None
            if line is None:
                raise RuntimeError('Go MCP stdio closed')
            try:
                reply = json.loads(line)
            except json.JSONDecodeError:
                raise RuntimeError(f'MCP {method} returned invalid JSON-RPC') from None
            if reply.get('id') != ident:
                raise RuntimeError(f'MCP {method} response ID mismatch')
            return reply

        def call_mcp(proc, lines, method, params, ident):
            send(proc, {'jsonrpc':'2.0', 'id':ident, 'method':method, 'params':params})
            return read_reply(lines, method, ident)

        with log_path.open('wb') as daemon_log:
            daemon = subprocess.Popen([rust, 'serve', '--listen', endpoint], cwd=fixture, env=env,
                                      stdin=subprocess.DEVNULL, stdout=daemon_log, stderr=subprocess.STDOUT)
            server = None
            try:
                deadline = time.monotonic() + 15
                while True:
                    try:
                        ready = cli('list')
                        break
                    except (RuntimeError, subprocess.TimeoutExpired):
                        if daemon.poll() is not None or time.monotonic() >= deadline:
                            raise RuntimeError(f'Rust daemon not ready; exit={daemon.poll()}') from None
                        time.sleep(.1)
                assert ready['data']['sessions'] == []
                created = cli('create', '--config', str(config))
                sid = created['session_id']
                before = cli('status', '--id', sid)

                # Go MCP contract: explicit executable, newline-delimited JSON-RPC over stdio.
                mcp_args = [go_mcp, '--connect', endpoint]
                if require_mutations:
                    mcp_args.append('--allow-mutations')
                server = subprocess.Popen(mcp_args, cwd=fixture, env=env,
                                          stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          stderr=subprocess.DEVNULL)
                lines = queue.Queue(maxsize=128)
                def pump():
                    try:
                        while raw := server.stdout.readline(2 * (1 << 20) + 1):
                            if len(raw) > 2 * (1 << 20) or not raw.endswith(b'\n'):
                                break
                            lines.put(raw.decode('utf-8', errors='strict'), timeout=1)
                    except (OSError, UnicodeDecodeError, queue.Full):
                        pass
                    finally:
                        try:
                            lines.put(None, timeout=1)
                        except queue.Full:
                            pass
                threading.Thread(target=pump, daemon=True).start()

                init = call_mcp(server, lines, 'initialize', {
                    'protocolVersion':PROTOCOL, 'capabilities':{},
                    'clientInfo':{'name':'hybrid-go-mcp-qa','version':'1'}}, 1)
                result = init.get('result', {})
                assert result.get('protocolVersion') == PROTOCOL
                info = result.get('serverInfo', {})
                assert info.get('name') == 'genesis-mcp'
                assert isinstance(info.get('version'), str) and info['version']
                send(server, {'jsonrpc':'2.0','method':'notifications/initialized'})
                discovered = call_mcp(server, lines, 'tools/list', {}, 2)
                tools = discovered.get('result', {}).get('tools')
                assert isinstance(tools, list)
                by_name = {tool.get('name'): tool for tool in tools}
                assert len(by_name) == len(tools)
                names = {'session_list', 'session_status'}
                if require_mutations:
                    names |= {'session_step', 'session_pause'}
                assert set(by_name) == names
                expected_schemas = {
                    'session_list': (set(), set()),
                    'session_status': ({'session_id'}, {'session_id'}),
                    'session_step': ({'session_id','expected_revision','ticks'}, {'session_id','expected_revision','ticks'}),
                    'session_pause': ({'session_id','expected_revision'}, {'session_id','expected_revision'}),
                }
                for name, (required, properties) in expected_schemas.items():
                    if name not in names:
                        continue
                    schema = by_name[name]['inputSchema']
                    assert schema.get('type') == 'object'
                    assert set(schema.get('required', [])) == required
                    assert set(schema.get('properties', {})) == properties
                    assert schema.get('additionalProperties') is False, name

                def mcp_tool(name, args, ident):
                    response = call_mcp(server, lines, 'tools/call', {'name':name,'arguments':args}, ident)
                    if 'error' in response:
                        raise RuntimeError(f'MCP {name} JSON-RPC error')
                    output = response.get('result', {})
                    if output.get('isError'):
                        raise RuntimeError(f'MCP {name} tool error')
                    return content_json(output)

                listed = mcp_tool('session_list', {}, 3)
                assert listed['data']['sessions'] == cli('list')['data']['sessions']
                status = mcp_tool('session_status', {'session_id':sid}, 4)
                assert state(status) == state(before)
                assert state(status)[:3] == (sid, '0', 1)
                print(f'PASS: initialize, tools/list schemas, List/Status parity for Rust session {sid}')

                if require_mutations:
                    # Send raw JSON because a Python dict discards duplicate keys.
                    duplicate = ('{"jsonrpc":"2.0","id":45,"method":"tools/call","params":{"name":"session_step",'
                                 '"arguments":{"session_id":' + json.dumps(sid) + ',"expected_revision":1,"ticks":1,"ticks":2}}}\n')
                    server.stdin.write(duplicate.encode())
                    server.stdin.flush()
                    rejected = read_reply(lines, 'duplicate ticks', 45)
                    assert rejected.get('result', {}).get('isError') or 'error' in rejected
                    assert state(cli('status', '--id', sid)) == state(before)
                    nested = call_mcp(server, lines, 'tools/call', {'name':'session_step', 'arguments':{
                        'session_id':sid,'expected_revision':1,'ticks':{'unexpected':2}}}, 46)
                    assert nested.get('result', {}).get('isError') or 'error' in nested
                    assert state(cli('status', '--id', sid)) == state(before)
                    committed = mcp_tool('session_step', {'session_id':sid,'expected_revision':1,'ticks':2}, 5)
                    readback = cli('status', '--id', sid)
                    assert state(committed) == state(readback)
                    assert readback['tick'] == '2' and readback['revision'] == 2
                    stale = call_mcp(server, lines, 'tools/call', {'name':'session_step','arguments':{
                        'session_id':sid,'expected_revision':1,'ticks':1}}, 6)
                    failure = stale.get('result', {})
                    assert failure.get('isError') is True
                    assert any(item.get('text') == 'daemon error: CONFLICT' for item in failure.get('content', []))
                    after_stale = cli('status', '--id', sid)
                    assert state(after_stale) == state(readback)
                    paused = mcp_tool('session_pause', {'session_id':sid,'expected_revision':2}, 7)
                    pause_readback = cli('status', '--id', sid)
                    assert state(paused) == state(pause_readback)
                    assert pause_readback['data']['state'] == 'PAUSED'
                    time.sleep(.25)
                    assert state(cli('status', '--id', sid)) == state(pause_readback)
                    print('PASS: committed step parity, stale revision unchanged, Pause prevents further ticks')
                    if go_cli:
                        def go_command(*args):
                            result = subprocess.run([go_cli, '--connect', endpoint, *args], cwd=fixture,
                                                    env=env, capture_output=True, timeout=12)
                            assert result.returncode == 0, args[0]
                            return json.loads(result.stdout)

                        revision = pause_readback['revision']
                        stepped = go_command('step', sid, str(revision), '1')
                        assert state(stepped) == state(cli('status', '--id', sid))
                        assert (stepped['tick'], stepped['revision']) == ('3', revision + 1)
                        paused = go_command('pause', sid, str(stepped['revision']))
                        assert state(paused) == state(cli('status', '--id', sid))
                        assert (paused['tick'], paused['revision']) == ('3', revision + 2)
                        print('PASS: Go CLI Step/Pause parity with Rust, tick 3/revision 5')
                else:
                    updated = cli('step', '--id', sid, '--revision', '1', '--ticks', '2')
                    observed = mcp_tool('session_status', {'session_id':sid}, 5)
                    assert state(observed) == state(cli('status', '--id', sid))
                    assert state(observed)[:3] == (sid, '2', updated['revision'])
                    print('PASS: Go MCP observes Rust-authored committed tick 2/revision 2')
            finally:
                if server is not None:
                    server.terminate()
                    try:
                        server.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        server.kill(); server.wait(timeout=5)
                if daemon.poll() is None:
                    daemon.terminate()
                    try:
                        daemon.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        daemon.kill(); daemon.wait(timeout=5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rust', type=executable, required=True)
    parser.add_argument('--go-mcp', type=executable, required=True)
    parser.add_argument('--go-cli', type=executable)
    parser.add_argument('--scratch', type=Path, required=True)
    parser.add_argument('--require-mutations', action='store_true')
    args = parser.parse_args()
    scratch = args.scratch.resolve(strict=True)
    if not scratch.is_dir():
        parser.error('--scratch must be an existing directory')
    if args.go_cli and not args.require_mutations:
        parser.error('--go-cli requires --require-mutations')
    run(args.rust, args.go_mcp, scratch, args.require_mutations, args.go_cli)
