"""Race authenticated CLI checkpoint save and step at one shared revision.

Run after building target/debug/genesis.exe. No GPU benchmark workload is used;
the fixture uses ordinary phase1 config and exercises daemon serialization.
"""
import json
import os
import pathlib
import socket
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

EXE = pathlib.Path("target/debug/genesis.exe").resolve()

with tempfile.TemporaryDirectory() as home:
    env = dict(os.environ, LOCALAPPDATA=home)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        addr = f"127.0.0.1:{sock.getsockname()[1]}"
    daemon = subprocess.Popen([EXE, "serve", "--listen", addr], env=env,
                              stdout=subprocess.DEVNULL)

    def call(*args, ok=True):
        result = subprocess.run([EXE, *args, "--connect", addr, "--json"], env=env,
                                capture_output=True, timeout=90)
        try:
            body = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise AssertionError(f"no JSON for {args}: {result.returncode}, {result.stdout!r}, {result.stderr!r}") from exc
        assert (result.returncode == 0) is body["ok"], (args, result.returncode, body)
        if ok is not None:
            assert body["ok"] is ok, (args, body)
        return body

    try:
        until = time.monotonic() + 30
        while True:
            try:
                call("session", "list")
                break
            except (AssertionError, OSError):
                if daemon.poll() is not None or time.monotonic() > until:
                    raise
                time.sleep(.1)

        outcomes = {"save_first": 0, "step_first": 0}
        for trial in range(12):
            created = call("session", "create", "--config", "experiments/phase1-aquatic.json")
            source_id, start_rev = created["session_id"], created["revision"]
            before = call("field", "summary", "--id", source_id, "--field", "tracer")
            name = f"race-{trial}"
            gate = threading.Barrier(3, timeout=10)

            def concurrent(*args):
                gate.wait()
                return call(*args, ok=None)

            with ThreadPoolExecutor(max_workers=2) as pool:
                save = pool.submit(concurrent, "checkpoint", "save", "--id", source_id,
                                   "--revision", str(start_rev), "--name", name)
                step = pool.submit(concurrent, "session", "step", "--id", source_id,
                                   "--revision", str(start_rev), "--ticks", "1")
                gate.wait()
                saved, stepped = save.result(), step.result()
            assert stepped["ok"] and stepped["tick"] == "1" and stepped["revision"] == start_rev + 1
            live = call("field", "summary", "--id", source_id, "--field", "tracer")
            assert live["data"]["max"] < before["data"]["max"], "fixture must distinguish pre/post Step"
            artifact_path = pathlib.Path(home) / f"Genesis-Local-{addr.rsplit(':', 1)[1]}" / "checkpoints" / name
            if saved["ok"]:
                outcomes["save_first"] += 1
                assert (saved["tick"], saved["revision"]) == ("0", start_rev)
                assert artifact_path.is_file()
                restored = call("checkpoint", "restore", "--checkpoint", name)
                assert restored["session_id"] != source_id
                assert (restored["tick"], restored["revision"]) == ("0", start_rev)
                recovered = call("field", "summary", "--id", restored["session_id"], "--field", "tracer")
                assert recovered["data"] == before["data"]
                call("session", "close", "--id", restored["session_id"], "--revision", str(start_rev))
            else:
                outcomes["step_first"] += 1
                assert saved["error"]["code"] == "CONFLICT" and not artifact_path.exists()
            call("session", "close", "--id", source_id, "--revision", str(start_rev + 1))
        assert all(outcomes.values()), outcomes
        print(f"PASS: concurrent save/Step serialized in both orders: {outcomes}")
    finally:
        daemon.terminate()
        daemon.wait(timeout=10)
