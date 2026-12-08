"""Exercise opt-in particle motion and field scheduling through daemon CLI."""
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
        created = call("session", "create", "--particle-motion", "gravity_reflection", "--config", str(CONFIG), "--json")
        sid = created["session_id"]
        spawned = call("particle", "spawn", "--id", sid, "--revision", "1", "--fixture", fixture(sphere), "--json")
        assert spawned["revision"] == 2
        stepped = call("session", "step", "--id", sid, "--revision", "2", "--ticks", "1", "--json")
        assert stepped["revision"] == 3 and stepped["tick"] == "1", stepped
        assert stepped["data"]["committed_ticks"] == "1", stepped
        assert stepped["data"]["field_due_count"] == 1 and stepped["data"]["field_due_this_call"] == 1, stepped
        assert stepped["data"]["field_kernel_executed"] is True, stepped
        stale = call("session", "step", "--id", sid, "--revision", "2", "--ticks", "1", "--json", ok=False)
        assert stale["error"]["code"] == "CONFLICT", stale
        metrics = call("session", "metrics", "--id", sid, "--json")
        assert metrics["tick"] == "1" and metrics["revision"] == 3, metrics
        assert metrics["data"]["field_due_count"] == 1, metrics
        print("PASS: opt-in create/spawn/ordinary step; field tick executed once; stale revision rejected without mutation")
        for speed in (0.001, 1.0):
            created = call("session", "create", "--particle-motion", "stokes_reflection", "--config", str(CONFIG), "--json")
            sid = created["session_id"]
            spawned = call("particle", "spawn", "--id", sid, "--revision", "1", "--fixture", fixture(dict(sphere, velocity_m_s=[speed, 0, 0])), "--json")
            assert spawned["revision"] == 2
            valid = speed < 0.1
            stepped = call("session", "step", "--id", sid, "--revision", "2", "--ticks", "1", "--json", ok=valid)
            if not valid:
                assert "Stokes candidate rejected" in stepped["error"]["message"], stepped
            metrics = call("session", "metrics", "--id", sid, "--json")
            assert metrics["tick"] == ("1" if valid else "0"), metrics
            assert metrics["data"]["field_due_count"] == int(valid), metrics
        print("PASS: normal Stokes+walls step commits tracer; high Reynolds commits neither clock nor tracer")
        created = call("session", "create", "--particle-motion", "stokes_position_contacts", "--config", str(CONFIG), "--json")
        sid = created["session_id"]
        bad = call("particle", "spawn", "--id", sid, "--revision", "1", "--fixture", fixture(dict(sphere, radius_m=6e-6)), "--json", ok=False)
        assert bad["error"]["code"] == "INVALID_ARGUMENT", bad
        for revision, x, speed in ((1, 0.0008, 0.004), (2, 0.00081004, -0.004)):
            call("particle", "spawn", "--id", sid, "--revision", str(revision), "--fixture", fixture(dict(sphere, position_m=[x, 0.0008, 0.0008], velocity_m_s=[speed, 0, 0])), "--json")
        stepped = call("session", "step", "--id", sid, "--revision", "3", "--ticks", "1", "--json")
        assert stepped["tick"] == "1" and stepped["revision"] == 4 and stepped["data"]["field_due_this_call"] == 1, stepped
        print("PASS: CLI position-contact mode commits one tick with two particles; above-limit radius rejected")
    finally:
        daemon.terminate(); daemon.wait(timeout=10)
