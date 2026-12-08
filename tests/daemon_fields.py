"""Exercise authenticated field reads and audited tracer transfer."""
import json, os, pathlib, socket, subprocess, tempfile, time

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXE = ROOT / "target/debug/genesis.exe"
CONFIG = ROOT / "experiments/phase1-aquatic.json"
with tempfile.TemporaryDirectory() as home:
    env = dict(os.environ, LOCALAPPDATA=home)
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
        def summary():
            return call("field", "summary", "--id", sid, "--field", "tracer", "--json")
        before = summary()
        # Fixture fields expose SI values through authenticated CLI samples.
        for field, expected in (("oxygen", 0.25), ("nutrient", 0.1), ("temperature", 293.15), ("light", 100.0)):
            position = "[[0.0005,0.0032,0.0005]]" if field == "light" else "[[0.0005,0.0005,0.0005]]"
            sampled = call("field", "sample", "--id", sid, "--field", field, "--positions-m", position, "--json")
            assert sampled["ok"] and sampled["data"]["count"] == 1, sampled
            assert abs(sampled["data"]["values"][0] - expected) < 1e-9, sampled
        # Bounded field sample uses explicit meter positions and same authenticated daemon.
        positions = "[[0,0,0],[0.001,0.001,0.001]]"
        for field in ("light", "tracer"):
            sampled = call("field", "sample", "--id", sid, "--field", field, "--positions-m", positions, "--json")
            assert sampled["ok"] and sampled["data"]["count"] == 2, sampled
            assert len(sampled["data"]["values"]) == 2, sampled
        for invalid in ("[]", json.dumps([[0, 0, 0]] * 101), "[[1,2]]", "not-json"):
            r = subprocess.run([EXE, "field", "sample", "--id", sid, "--field", "tracer", "--positions-m", invalid, "--json", "--connect", addr], env=env, capture_output=True, text=True, timeout=30)
            assert r.returncode != 0, (invalid, r.stdout, r.stderr)
            rejected = json.loads(r.stdout)
            assert not rejected["ok"] and rejected["error"]["code"] == "INVALID_ARGUMENT", rejected

        # Sample top/bottom light planes.
        for z in ("0", "0.002"):
            sampled = call("field", "sample", "--id", sid, "--field", "light", "--positions-m", f"[[0.0005,0.0005,{z}]]", "--json")
            assert sampled["ok"] and sampled["data"]["count"] == 1, sampled
        temperature = call("field", "set-temperature", "--id", sid, "--revision", "1", "--temperature-k", "300", "--reason", "daemon temperature test", "--json")
        assert temperature["ok"] and temperature["revision"] == 2 and int(temperature["tick"]) == 0, temperature
        light = call("field", "set-light", "--id", sid, "--revision", "2", "--surface-irradiance-w-m2", "250", "--attenuation-m-inv", "20", "--reason", "daemon light test", "--json")
        assert light["ok"] and light["revision"] == 3 and int(light["tick"]) == 0, light
        stale = call("field", "set-temperature", "--id", sid, "--revision", "2", "--temperature-k", "280", "--reason", "stale check", "--json", ok=False)
        assert stale["error"]["code"] == "CONFLICT"
        for field, expected in (("temperature", 300.0), ("light", 250.0)):
            position = "[[0.0005,0.0032,0.0005]]" if field == "light" else "[[0.0005,0.0005,0.0005]]"
            sampled = call("field", "sample", "--id", sid, "--field", field, "--positions-m", position, "--json")
            assert sampled["ok"] and abs(sampled["data"]["values"][0] - expected) < 1e-9, sampled
        stepped = call("session", "step", "--id", sid, "--revision", "3", "--ticks", "2", "--json")
        assert stepped["ok"] and int(stepped["tick"]) == 2
        transferred = call("field", "transfer", "--id", sid, "--revision", "4", "--field", "tracer", "--position-m", "0.0008,0.0008,0.0008", "--amount-mol", "1e-12", "--reason", "daemon integration test", "--json")
        assert transferred["ok"] and transferred["revision"] == 5
        after_transfer = summary()
        assert after_transfer["ok"]
        stale_transfer = call("field", "transfer", "--id", sid, "--revision", "4", "--field", "tracer", "--position-m", "0.0008,0.0008,0.0008", "--amount-mol", "1e-12", "--reason", "stale check", "--json", ok=False)
        assert stale_transfer["error"]["code"] == "CONFLICT"
        unchanged = summary()
        assert unchanged["revision"] == after_transfer["revision"]
        assert unchanged["data"] == after_transfer["data"]
        print("PASS: authenticated SI field samples, temperature/light updates, stale conflict, unchanged tick, step and tracer transfer")
    finally:
        daemon.terminate(); daemon.wait(timeout=10)
