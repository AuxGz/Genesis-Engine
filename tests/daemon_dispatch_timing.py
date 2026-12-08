"""Check daemon Step dispatch timing through authenticated CLI fixture."""
import json
import os
import pathlib
import socket
import subprocess
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXE = ROOT / "target/debug/genesis.exe"
CONFIG = ROOT / "experiments/phase1-aquatic.json"

with tempfile.TemporaryDirectory() as home:
    env = dict(os.environ, LOCALAPPDATA=home)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        addr = f"127.0.0.1:{sock.getsockname()[1]}"
    daemon = subprocess.Popen([EXE, "serve", "--listen", addr], env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    def call(*args, timeout=180):
        result = subprocess.run([EXE, *args, "--connect", addr], env=env,
                                capture_output=True, text=True, timeout=timeout)
        obj = json.loads(result.stdout)
        assert obj["ok"] and result.returncode == 0, (args, result.returncode, obj, result.stderr)
        return obj

    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                call("session", "list", "--json")
                break
            except (AssertionError, json.JSONDecodeError):
                if daemon.poll() is not None or time.monotonic() > deadline:
                    raise
                time.sleep(0.1)

        created = call("session", "create", "--config", str(CONFIG), "--seeded", "--json")
        stepped = call("session", "step", "--id", created["session_id"],
                       "--revision", str(created["revision"]), "--ticks", "1", "--json")
        data = stepped["data"]
        assert isinstance(data["daemon_dispatch_wall_ns"], str), stepped
        assert data["daemon_dispatch_wall_ns"].isascii() and data["daemon_dispatch_wall_ns"].isdecimal(), stepped
        assert int(data["daemon_dispatch_wall_ns"]) > 0, stepped
        assert "wall_seconds" in data and isinstance(data["wall_seconds"], (int, float)), stepped
        assert data["committed_ticks"] == "1", stepped
        print(json.dumps({"result": "PASS", "step": stepped}, sort_keys=True))
    finally:
        daemon.terminate()
        daemon.wait(timeout=10)
