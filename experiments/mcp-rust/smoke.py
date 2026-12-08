"""Exercise rmcp stdio against an authenticated native daemon (CUDA required)."""
import json
import os
from pathlib import Path
import queue
import socket
import subprocess
import tempfile
import threading
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CLI = ROOT / 'target/debug/genesis.exe'
SERVER = HERE / 'target/debug/genesis-mcp-rust.exe'

with tempfile.TemporaryDirectory() as home:
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        addr = f'127.0.0.1:{sock.getsockname()[1]}'
    env = dict(os.environ, LOCALAPPDATA=home, GENESIS_CONNECT=addr, GENESIS_CLI_PATH=str(CLI))
    daemon = subprocess.Popen([CLI, 'serve', '--listen', addr], env=env, stdout=subprocess.DEVNULL)
    try:
        def cli(*args):
            p = subprocess.run([CLI, *args, '--connect', addr, '--json'], env=env, cwd=ROOT,
                               capture_output=True, timeout=10)
            assert p.returncode == 0, (args, p.returncode)
            return json.loads(p.stdout)

        for _ in range(60):
            try:
                cli('session', 'list')
                break
            except AssertionError:
                assert daemon.poll() is None
                time.sleep(.1)
        else:
            raise AssertionError('daemon not ready')
        created = cli('session', 'create', '--config', 'experiments/phase1-aquatic.json')
        sid = created['session_id']
        cli('session', 'step', '--id', sid, '--revision', '1', '--ticks', '2')
        expected = cli('session', 'list', '--limit', '16')['data']
        with subprocess.Popen([SERVER], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, text=True, encoding='utf-8') as server:
            lines = queue.Queue()
            def pump():
                for line in server.stdout:
                    lines.put(line)
                lines.put(None)
            threading.Thread(target=pump, daemon=True).start()
            def send(method, params, ident=None):
                msg = dict(jsonrpc='2.0', method=method, params=params)
                if ident is not None:
                    msg['id'] = ident
                server.stdin.write(json.dumps(msg) + '\n')
                server.stdin.flush()
                if ident is not None:
                    line = lines.get(timeout=12)
                    assert line is not None, 'stdio server closed'
                    reply = json.loads(line)
                    assert reply['id'] == ident
                    return reply
            try:
                init = send('initialize', dict(protocolVersion='2024-11-05', capabilities={},
                                                clientInfo={'name':'genesis-smoke','version':'1'}), 1)
                assert init['result']['serverInfo']['name'] == 'genesis-mcp-rust'
                send('notifications/initialized', {})
                tools = send('tools/list', {}, 2)['result']['tools']
                assert [t['name'] for t in tools] == ['session_list', 'checkpoint_save', 'checkpoint_restore', 'session_status', 'session_step', 'session_close', 'job_start', 'job_status', 'job_cancel']
                assert [t['annotations']['readOnlyHint'] for t in tools] == [True, False, False, True, False, False, False, True, False]
                assert tools[-1]['annotations']['destructiveHint'] is True
                def session_call(tool, args, ident, error=False):
                    r = send('tools/call', dict(name=tool, arguments=args), ident)['result']
                    assert r.get('isError', False) is error, r
                    return r['content'][0]['text']
                session_call('session_status', dict(session_id=sid, revision='1'), 10, True)  # writes alone take revisions
                result = send('tools/call', dict(name='session_list', arguments={}), 3)['result']
                assert not result.get('isError', False)
                assert json.loads(result['content'][0]['text'])['data'] == expected
                assert expected['sessions'][0]['tick'] == '2'
                bad = send('tools/call', dict(name='session_list', arguments={'unexpected': 1}), 4)
                assert bad['result']['isError'] is True
                unknown = send('tools/call', dict(name='unknown', arguments={}), 5)
                assert 'error' in unknown or unknown['result']['isError'] is True
                assert cli('session', 'list', '--limit', '16')['data'] == expected
                def checkpoint(tool, args, ident, error=False):
                    r = send('tools/call', dict(name=tool, arguments=args), ident)['result']
                    assert r.get('isError', False) is error, r
                    return r['content'][0]['text']
                name = 'mcp-checkpoint'
                assert checkpoint('checkpoint_save', dict(session_id=sid, revision='1', name=name), 6, True) == 'CONFLICT'
                checkpoint('checkpoint_restore', dict(name='../outside'), 7, True)
                assert cli('session', 'list', '--limit', '16')['data'] == expected
                revision = str(expected['sessions'][0]['revision'])
                saved = json.loads(checkpoint('checkpoint_save', dict(session_id=sid, revision=revision, name=name), 8))
                assert saved['tick'] == '2' and saved['data']['artifact'] == name and len(saved['data']['sha256']) == 64
                manifest = saved['data']['manifest']
                assert manifest['tick'] == '2' and manifest['counts']['fields'] == 1
                cli_saved = cli('checkpoint', 'save', '--id', sid, '--revision', revision, '--name', 'cli-parity')
                for key in ('tick', 'config', 'seed', 'generator', 'numerical_profile'):
                    assert manifest[key] == cli_saved['data']['manifest'][key], key
                restored = json.loads(checkpoint('checkpoint_restore', dict(name=name), 9))
                assert restored['session_id'] != sid and restored['tick'] == '2'
                cli_restored = cli('session', 'status', '--id', restored['session_id'])
                assert cli_restored['tick'] == restored['tick'] and cli_restored['revision'] == restored['revision']
                current = cli('session', 'status', '--id', sid)
                revision = str(current['revision'])
                status = json.loads(session_call('session_status', dict(session_id=sid), 11))
                assert status['session_id'] == sid and status['revision'] == int(revision)
                session_call('session_step', dict(session_id=sid, revision='1', ticks=1), 12, True)
                stepped = json.loads(session_call('session_step', dict(session_id=sid, revision=revision, ticks=1), 13))
                readback = cli('session', 'status', '--id', sid)
                assert stepped['revision'] == readback['revision'] and stepped['tick'] == readback['tick']
                session_call('session_step', dict(session_id=sid, revision=str(readback['revision']), ticks=10001), 14, True)
                session_call('session_close', dict(session_id=sid, revision='1'), 15, True)
                session_call('session_close', dict(session_id=sid, revision=str(readback['revision'])), 16)
                rsid = restored['session_id']
                start = json.loads(session_call('job_start', dict(session_id=rsid, revision=str(restored['revision']), ticks=10000), 17))['data']
                job_id = start['job_id']
                assert start['confirmed_ticks'] == 0 and start['state'] == 'RUNNING'
                cancel = json.loads(session_call('job_cancel', dict(job_id=job_id), 18))['data']
                status = json.loads(session_call('job_status', dict(job_id=job_id), 19))['data']
                assert cancel == status and status['state'] == 'CANCELLED'
                assert status['job_id'] == job_id and 0 < status['confirmed_ticks'] < 10000
                final = cli('session', 'status', '--id', rsid)
                assert int(final['tick']) == int(restored['tick']) + status['confirmed_ticks']
                print(f"PASS: Rust MCP job cancel and authenticated readback at {status['confirmed_ticks']} committed job ticks")
                assert all(row['session_id'] != sid for row in cli('session', 'list', '--limit', '16')['data']['sessions'])
                print('PASS: Rust MCP discovery, session status/step/close, readback, stale revision and bounded arguments')

            finally:
                server.terminate()
    finally:
        daemon.terminate()
        daemon.wait(timeout=10)
