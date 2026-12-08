"""RED acceptance contract for renderer-facing particle snapshots.

Run after building target/debug/genesis.exe on CUDA-capable Windows. This
exercises the public CLI and live daemon; it does not fabricate snapshot data.
The proposed route is `particle snapshot --id SESSION --limit 8`.
"""
import json
import math
import os
import pathlib
import socket
import subprocess
import tempfile
import time

exe = pathlib.Path("target/debug/genesis.exe").resolve()
with tempfile.TemporaryDirectory() as home:
    env = dict(os.environ, LOCALAPPDATA=home)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        addr = f"127.0.0.1:{sock.getsockname()[1]}"
    daemon = subprocess.Popen(
        [exe, "serve", "--listen", addr], env=env, stdout=subprocess.DEVNULL
    )

    def call(*args, ok=True):
        result = subprocess.run(
            [exe, *args, "--connect", addr, "--json"],
            env=env,
            capture_output=True,
            timeout=30,
        )
        try:
            response = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise AssertionError(
                f"public CLI returned no JSON for {args}; particle snapshot route may be unavailable; "
                f"exit={result.returncode}, stdout={result.stdout!r}, stderr={result.stderr!r}"
            ) from exc
        assert response["ok"] is ok, (args, response, result.stderr)
        assert (result.returncode == 0) is ok
        return response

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

        created = call("session", "create", "--config", "experiments/phase1-aquatic.json")
        session_id = created["session_id"]
        session_args = ["--id", session_id]
        fixture = {
            "position_m": [0.0007, 0.0008, 0.0008],
            "velocity_m_s": [0, 0, 0],
            "radius_m": 5e-6,
            "mass_kg": 1e-12,
        }
        fixture_path = pathlib.Path(home) / f"snapshot-particle-{os.getpid()}.json"
        fixture_path.write_text(json.dumps(fixture), encoding="utf-8")
        spawned = call(
            "particle", "spawn", *session_args,
            "--revision", str(created["revision"]), "--fixture", str(fixture_path)
        )
        entity_id = str(spawned["data"]["entity_id"])
        expected_revision = spawned["revision"]
        expected_tick = spawned["tick"]

        snapshot = call("particle", "snapshot", *session_args, "--limit", "8")
        assert snapshot["session_id"] == session_id, snapshot
        assert snapshot["revision"] == expected_revision, snapshot
        assert snapshot["tick"] == expected_tick, snapshot
        data = snapshot["data"]
        assert data["unit"] == "m", data
        assert data["count"] == 1, data
        assert data["selection_method"] == "all", data
        assert data["truncated"] is False, data
        particles = data["particles"]
        assert len(particles) == 1, data
        particle = particles[0]
        assert str(particle["entity_id"]) == entity_id, particle
        assert all(math.isclose(a, b, rel_tol=2e-7) for a, b in zip(particle["position_m"], fixture["position_m"], strict=True)), particle
        assert math.isclose(particle["radius_m"], fixture["radius_m"], rel_tol=2e-7), particle

        # Read back same committed state via authoritative entity inspection.
        inspected = call("particle", "inspect", *session_args, "--entity-id", entity_id)
        assert inspected["data"]["position_m"] == particle["position_m"], (snapshot, inspected)
        assert inspected["data"]["radius_m"] == particle["radius_m"], (snapshot, inspected)
        assert (inspected["tick"], inspected["revision"]) == (expected_tick, expected_revision)
        fixture["position_m"][0] += 0.0002
        fixture_path.write_text(json.dumps(fixture), encoding="utf-8")
        second = call("particle", "spawn", *session_args, "--revision", str(expected_revision), "--fixture", str(fixture_path))
        expected_revision = second["revision"]
        bounded = call("particle", "snapshot", *session_args, "--limit", "1")
        assert (bounded["tick"], bounded["revision"]) == (expected_tick, expected_revision)
        assert bounded["data"]["count"] == 1 and bounded["data"]["truncated"] is True, bounded
        assert bounded["data"]["particles"] == [particle], bounded
        call("particle", "snapshot", *session_args, "--limit", "101", ok=False)

        assert call("session", "close", *session_args, "--revision", str(expected_revision))["ok"]
        print("PASS: live snapshot matches spawned stable ID, SI geometry, tick, revision, and selection metadata")
    finally:
        daemon.terminate()
        daemon.wait(timeout=10)
