"""Verify authenticated daemon metric scope and real particle arena accounting."""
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

with tempfile.TemporaryDirectory() as home, tempfile.TemporaryDirectory() as fixtures:
    env = dict(os.environ, LOCALAPPDATA=home)

    def fixture(payload):
        path = pathlib.Path(fixtures) / "particle.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return str(path)

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{sock.getsockname()[1]}"
    daemon = subprocess.Popen(
        [str(EXE), "serve", "--listen", address], env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )

    def call(*args):
        result = subprocess.run(
            [str(EXE), *args, "--connect", address], env=env,
            capture_output=True, text=True, timeout=30,
        )
        obj = json.loads(result.stdout)
        assert result.returncode == 0 and obj["ok"], (args, result.returncode, obj, result.stderr)
        return obj

    try:
        deadline = time.monotonic() + 20
        while True:
            try:
                call("session", "list", "--json")
                break
            except (AssertionError, json.JSONDecodeError):
                if daemon.poll() is not None or time.monotonic() > deadline:
                    raise
                time.sleep(0.1)

        created = call("session", "create", "--config", str(CONFIG), "--json")
        sid = created["session_id"]
        args = ("--id", sid)
        first = call("session", "metrics", *args, "--json")["data"]
        arena0 = first["particle_arena"]
        scope = first["measurement_scope"]
        assert scope["particle_arena"] == {
            "scope": "session_particle_arena", "includes_other_subsystems": False
        }, scope
        assert scope["driver_memory"]["source"] == "cudaMemGetInfo"
        assert scope["driver_memory"]["scope"] == "device"
        assert scope["engine_active_allocated_bytes"]["value"] is None
        assert scope["engine_active_allocated_bytes"]["classification"] == "unavailable"
        assert scope["physical_residency_bytes"]["value"] is None
        assert scope["physical_residency_bytes"]["classification"] == "unavailable"
        assert first["device_scratch"]["reserved_bytes"] > 0
        assert arena0["reserved_bytes"] > 0
        assert arena0["reserved_bytes"] != first["device_scratch"]["reserved_bytes"]

        # Read-only metric query must not change arena counters or counts.
        second = call("session", "metrics", *args, "--json")["data"]
        assert second["active_particles"] == first["active_particles"]
        for key in ("requested_bytes", "reserved_bytes", "used_bytes", "peak_bytes",
                    "h2d_bytes", "d2h_bytes", "d2d_bytes"):
            assert second["particle_arena"][key] == arena0[key], (key, arena0, second["particle_arena"])

        for i in range(4):
            particle = {
                "position_m": [0.0008 + i * 0.00002, 0.0008, 0.0008],
                "velocity_m_s": [0, 0, 0], "radius_m": 0.000005, "mass_kg": 1e-12,
            }
            spawned = call("particle", "spawn", *args, "--revision", str(i + 1),
                           "--fixture", fixture(particle), "--json")
            assert spawned["revision"] == i + 2, spawned
        after = call("session", "metrics", *args, "--json")["data"]
        assert after["active_particles"] == 4, after
        assert after["particle_arena"]["used_bytes"] > arena0["used_bytes"], (arena0, after)
        assert after["particle_arena"]["reserved_bytes"] >= after["particle_arena"]["used_bytes"]
        print("PASS: authenticated metrics scope, stable read-only counters, distinct device scratch, null untracked/residency; 4 spawned particles increase arena usage")
    finally:
        daemon.terminate()
        daemon.wait(timeout=10)
