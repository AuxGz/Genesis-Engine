"""Exercise authenticated particle spawn through separate daemon/CLI processes."""
import json, os, pathlib, socket, subprocess, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXE = ROOT / "target/debug/genesis.exe"
CONFIG = ROOT / "experiments/phase1-aquatic.json"
TMP = ROOT / ".genesis-local/tmp"
TMP.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(dir=TMP) as home, tempfile.TemporaryDirectory(dir=TMP) as fixtures:
    env = dict(os.environ, LOCALAPPDATA=home)
    def fixture(payload):
        path = pathlib.Path(fixtures) / "fixture.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return str(path)
    good = {"position_m": [0.0008, 0.0008, 0.0008], "velocity_m_s": [0, 0, 0], "radius_m": 0.000005, "mass_kg": 1e-12}
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0)); addr = f"127.0.0.1:{sock.getsockname()[1]}"
    daemon = subprocess.Popen([EXE, "serve", "--listen", addr], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    def call(*args, ok=True):
        r = subprocess.run([EXE, *args, "--connect", addr], env=env, capture_output=True, text=True, timeout=20)
        obj = json.loads(r.stdout); assert obj["ok"] is ok, (args, r.returncode, obj, r.stderr)
        assert (r.returncode == 0) is ok
        return obj
    try:
        deadline = time.monotonic() + 20
        while True:
            try:
                call("session", "list", "--json"); break
            except (AssertionError, json.JSONDecodeError):
                if daemon.poll() is not None or time.monotonic() > deadline: raise
                time.sleep(.1)
        created = call("session", "create", "--config", str(CONFIG), "--json")
        sid = created["session_id"]
        spawned = call("particle", "spawn", "--id", sid, "--revision", "1", "--fixture", fixture(good), "--json")
        assert spawned["ok"] and spawned["revision"] == 2
        metrics = call("session", "metrics", "--id", sid, "--json")
        assert metrics["ok"]
        invalid = subprocess.run([EXE, "particle", "spawn", "--id", sid, "--revision", "2", "--fixture", fixture({**good, "unknown": 4}), "--json"], env=env, capture_output=True, text=True, timeout=10)
        assert invalid.returncode != 0 and json.loads(invalid.stdout)["ok"] is False
        cover = "covered_persistent_gpu_allocations"
        before = metrics["data"][cover]
        second = {**good, "position_m": [0.0009, 0.0008, 0.0008]}
        grown = call("particle", "spawn", "--id", sid, "--revision", str(spawned["revision"]), "--fixture", fixture(second), "--json")
        after = call("session", "metrics", "--id", sid, "--json")
        current = after["data"][cover]
        assert grown["revision"] == spawned["revision"] + 1 == after["revision"]
        assert after["data"]["active_particles"] == 2
        for key, increment in (("particle_data_bytes", 32), ("entity_metadata_bytes", 12)):
            assert current[key] == before[key] + increment, (key, before, current)
        for key in ("tracer_backing_bytes", "clock_bytes", "world_scratch_bytes"):
            assert current[key] == before[key]
        stale = call("particle", "spawn", "--id", sid, "--revision", str(spawned["revision"]), "--fixture", fixture(second), "--json", ok=False)
        assert stale["error"]["code"] == "CONFLICT", stale
        again = call("session", "metrics", "--id", sid, "--json")
        assert again["revision"] == after["revision"] and again["tick"] == after["tick"]
        assert again["data"][cover] == current and again["data"]["active_particles"] == 2
        print("PASS: arena growth added 32 B particle data and 12 B metadata; stale spawn changed nothing")
        print("PASS: daemon create → authenticated spawn revision=2 → metrics; malformed fixture rejected")
    finally:
        daemon.terminate(); daemon.wait(timeout=10)
