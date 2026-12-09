"""Read-only native render IPC test against the same daemon used by public CLI.

Only a frame stamp crosses the private child pipes. This test is not GPU sharing.
"""
import argparse
import json
import os
from pathlib import Path
import queue
import socket
import struct
import subprocess
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
HEADER = struct.Struct('>4sHHHI')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shared-rejection', action='store_true',
                        help='verify the opt-in shared-frame route rejects a stale request')
    options = parser.parse_args()
    CLI = Path(os.getenv('GENESIS_TEST_CLI_EXE', ROOT / 'target/debug/genesis.exe')).resolve(strict=True)
    scratch = Path(os.getenv('TMPDIR', ROOT / '.genesis-local/tmp')).resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as local:
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            endpoint = f'127.0.0.1:{listener.getsockname()[1]}'
        env = dict(os.environ, LOCALAPPDATA=local, GENESIS_RENDER_METADATA_STDIO='1')
        env.pop('GENESIS_RENDER_SHARED_STDIO', None)
        if options.shared_rejection:
            env['GENESIS_RENDER_SHARED_STDIO'] = '1'
        with subprocess.Popen([CLI, 'serve', '--listen', endpoint], stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, cwd=ROOT, env=env) as daemon:
            out = queue.Queue()

            def read_responses():
                try:
                    while raw := daemon.stdout.read(HEADER.size):
                        magic, version, kind, reserved, size = HEADER.unpack(raw)
                        assert (magic, version, reserved) == (b'GRP1', 1, 0) and size <= 4096
                        payload = daemon.stdout.read(size)
                        assert len(payload) == size
                        out.put((kind, payload))
                finally:
                    out.put(None)

            threading.Thread(target=read_responses, daemon=True).start()

            def cli(*args):
                proc = subprocess.run([CLI, *args, '--connect', endpoint, '--json'],
                                      capture_output=True, timeout=10, cwd=ROOT, env=env)
                if proc.returncode != 0:
                    raise RuntimeError('CLI request did not succeed')
                item = json.loads(proc.stdout)
                assert item['ok']
                return item

            def metadata(session, revision):
                body = struct.pack('>QQ', session, revision)
                daemon.stdin.write(HEADER.pack(b'GRP1', 1, 5, 0, len(body)) + body)
                daemon.stdin.flush()
                reply = out.get(timeout=8)
                assert reply is not None, 'daemon closed private render metadata pipe'
                return reply

            try:
                for _ in range(80):
                    try:
                        cli('session', 'list')
                        break
                    except RuntimeError:
                        if daemon.poll() is not None:
                            raise
                        time.sleep(.1)
                else:
                    raise AssertionError('daemon did not start')
                fixture = Path(local) / 'particle.json'
                fixture.write_text(json.dumps(dict(position_m=[0.0007, 0.0008, 0.0008],
                    velocity_m_s=[0, 0, 0], radius_m=5e-6, mass_kg=1e-12)))
                c = cli('session', 'create', '--config', 'experiments/phase1-aquatic.json')
                sid = c['session_id']
                ordinal = int(sid[1:])
                s = cli('particle', 'spawn', '--id', sid, '--revision', str(c['revision']), '--fixture', str(fixture))
                assert metadata(ordinal, s['revision']) == (6, struct.pack('>QQQ', 0, s['revision'], 1))
                t = cli('session', 'step', '--id', sid, '--revision', str(s['revision']), '--ticks', '2')
                assert metadata(ordinal, s['revision']) == (3, struct.pack('>H', 1))
                assert metadata(ordinal, t['revision']) == (6, struct.pack('>QQQ', 2, t['revision'], 1))
                if options.shared_rejection:
                    # No graphics handles are transferred. A stale revision must
                    # be rejected before any attempt to import a backing object.
                    body = struct.pack('>6Q16sB7x', ordinal, s['revision'], 4096, 16, 4, 8, bytes(16), 0)
                    daemon.stdin.write(HEADER.pack(b'GRP1', 1, 7, 0, len(body)) + body)
                    daemon.stdin.flush()
                    assert out.get(timeout=8) == (3, struct.pack('>H', 4)), 'shared route absent or stale frame not rejected'
                    assert metadata(ordinal, t['revision']) == (6, struct.pack('>QQQ', 2, t['revision'], 1))
                    print('PASS: opt-in daemon shared-frame request rejected before import; correct stamp still readable')
                # Invalid kind must close only the private route, never mutate the world.
                daemon.stdin.write(HEADER.pack(b'GRP1', 1, 65535, 0, 0))
                daemon.stdin.flush()
                assert out.get(timeout=8) == (3, struct.pack('>H', 2))
                live = cli('session', 'status', '--id', sid)
                assert (live['tick'], live['revision']) == ('2', t['revision'])
                print('PASS: private inherited pipes match authoritative CLI session metadata; stale and malformed requests rejected')
            finally:
                daemon.terminate()
                daemon.wait(timeout=10)


if __name__ == '__main__':
    main()
