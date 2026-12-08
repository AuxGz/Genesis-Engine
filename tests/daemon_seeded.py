"""Exercise explicit seeded creation through authenticated daemon CLI."""
import json, os, pathlib, socket, subprocess, tempfile, time

exe = pathlib.Path("target/debug/genesis.exe").resolve()
config = pathlib.Path("experiments/phase1-aquatic.json").resolve()
with tempfile.TemporaryDirectory() as home:
    env = dict(os.environ, LOCALAPPDATA=home)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0)); addr = f"127.0.0.1:{sock.getsockname()[1]}"
    daemon = subprocess.Popen([exe, "serve", "--listen", addr], env=env, stdout=subprocess.DEVNULL)
    def call(*args, ok=True):
        r = subprocess.run([exe, *args, "--connect", addr, "--json"], env=env, capture_output=True, timeout=30)
        obj = json.loads(r.stdout)
        assert obj["ok"] is ok and (r.returncode == 0) is ok, (args, obj, r.stderr)
        return obj
    try:
        until = time.monotonic() + 20
        while True:
            try:
                call("session", "list")
                break
            except (AssertionError, OSError):
                if daemon.poll() is not None or time.monotonic() > until:
                    raise
                time.sleep(.1)
        seeded = call("session", "create", "--seeded", "--config", str(config))
        seeded_id = seeded["session_id"]
        assert seeded["data"]["seed"] == "42", seeded
        assert seeded["data"]["generator_version"] == "seeded_centres_v1", seeded
        metrics = call("session", "metrics", "--id", seeded_id)
        assert metrics["data"]["active_particles"] == 1000, metrics
        populations = (1000, 10000, 100000) if os.getenv("GENESIS_TEST_100K") == "1" else (1000, 10000)
        for population in populations:
            payload = json.loads(config.read_text(encoding="utf-8"))
            payload["particles"]["count"] = population
            fixture = pathlib.Path(home) / f"motion-{population}.json"
            fixture.write_text(json.dumps(payload), encoding="utf-8")
            motion = call("session", "create", "--seeded", "--particle-motion", "stokes_position_contacts", "--config", str(fixture))
            motion_id = motion["session_id"]
            assert motion["data"]["active_particle_count"] == population, motion
            assert motion["data"]["generator_version"] == "seeded_centres_v1", motion
            stepped = call("session", "step", "--id", motion_id, "--revision", "1", "--ticks", "1")
            assert stepped["tick"] == "1" and stepped["revision"] == 2, stepped
            assert stepped["data"]["committed_ticks"] == "1", stepped
            assert stepped["data"]["field_due_this_call"] == 1 and stepped["data"]["field_kernel_executed"] is True, stepped
            motion_metrics = call("session", "metrics", "--id", motion_id)
            assert motion_metrics["data"]["active_particles"] == population, motion_metrics
            call("session", "close", "--id", motion_id, "--revision", "2")
            print(f"PASS: one seeded Stokes/position-contact and tracer tick with {population} active particles")
        default = call("session", "create", "--config", str(config))
        default_id = default["session_id"]
        assert "seed" not in default["data"] and "generator_version" not in default["data"], default
        default_metrics = call("session", "metrics", "--id", default_id)
        assert default_metrics["data"]["active_particles"] == 0, default_metrics
        for args in [("session", "create", "--seeded", "--seeded", "--config", str(config)),
                     ("session", "create", "--seeded", "--config", str(config), "--bogus")]:
            r = subprocess.run([exe, *args], env=env, capture_output=True, timeout=10)
            assert r.returncode != 0, (args, r.stdout, r.stderr)
        print("PASS: seeded session has 1000 active particles, seed/version; standard session remains empty")
    finally:
        daemon.terminate(); daemon.wait(timeout=10)
