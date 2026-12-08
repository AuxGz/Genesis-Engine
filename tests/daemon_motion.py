"""Exercise diagnostic gravity through authenticated daemon and CLI processes."""
import json, os, pathlib, socket, subprocess, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXE = ROOT / "target/debug/genesis.exe"
CONFIG = ROOT / "experiments/phase1-aquatic.json"
with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as fixtures:
    env = dict(os.environ, LOCALAPPDATA=home)
    def fixture(payload):
        path = pathlib.Path(fixtures) / "fixture.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return str(path)
    sphere = {"position_m": [0.0008, 0.0008, 0.0008], "velocity_m_s": [0, 0, 0], "radius_m": 0.000005, "mass_kg": 1e-12}
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0)); addr = f"127.0.0.1:{sock.getsockname()[1]}"
    daemon = subprocess.Popen([EXE, "serve", "--listen", addr], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    def call(*args, ok=True):
        r = subprocess.run([EXE, *args, "--connect", addr], env=env, capture_output=True, text=True, timeout=30)
        obj = json.loads(r.stdout); assert obj["ok"] is ok, (args, r.returncode, obj, r.stderr)
        assert (r.returncode == 0) is ok
        return obj
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                call("session", "list", "--json"); break
            except (AssertionError, json.JSONDecodeError):
                if daemon.poll() is not None or time.monotonic() > deadline: raise
                time.sleep(.1)
        created = call("session", "create", "--config", str(CONFIG), "--json")
        sid = created["session_id"]
        spawned = call("particle", "spawn", "--id", sid, "--revision", "1", "--fixture", fixture(sphere), "--json")
        assert spawned["revision"] == 2
        ticked = call("session", "diagnostic-gravity-tick", "--id", sid, "--revision", "2", "--json")
        assert ticked["revision"] == 3 and ticked["tick"] == "1", ticked
        assert ticked["data"]["committed_ticks"] == "1", ticked
        stale = call("session", "diagnostic-gravity-tick", "--id", sid, "--revision", "2", "--json", ok=False)
        assert stale["error"]["code"] == "CONFLICT", stale
        metrics = call("session", "metrics", "--id", sid, "--json")
        assert metrics["tick"] == "1" and metrics["revision"] == 3, metrics
        print("PASS: authenticated create/spawn/diagnostic tick; tick=1 revision=3; stale revision rejected without mutation")
    finally:
        daemon.terminate(); daemon.wait(timeout=10)
