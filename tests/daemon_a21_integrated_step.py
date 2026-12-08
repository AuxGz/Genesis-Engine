"""A21 production-route regression: Stokes + spatial contacts + tracer.

Pass GENESIS_TEST_CLI_EXE to select the exact build on CUDA hardware.
The test intentionally has no CPU physics fallback.
"""
import json
import math
import os
import pathlib
import socket
import subprocess
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXE = pathlib.Path(os.getenv("GENESIS_TEST_CLI_EXE", ROOT / "target/debug/genesis.exe")).resolve(strict=True)
CONFIG = ROOT / "experiments" / "phase1-aquatic.json"

with tempfile.TemporaryDirectory(dir=os.getenv("TMPDIR")) as home, tempfile.TemporaryDirectory(dir=os.getenv("TMPDIR")) as fixtures:
    env = dict(os.environ, LOCALAPPDATA=home)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{sock.getsockname()[1]}"
    daemon = subprocess.Popen(
        [str(EXE), "serve", "--listen", address], cwd=ROOT, env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )

    def call(*args, ok=True):
        result = subprocess.run(
            [str(EXE), *map(str, args), "--connect", address, "--json"],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=30,
        )
        try:
            obj = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise AssertionError(f"CLI returned no JSON: {args!r}; exit={result.returncode}; "
                                 f"stdout={result.stdout!r}; stderr={result.stderr!r}") from exc
        assert obj.get("ok") is ok and (result.returncode == 0) is ok, (args, obj, result.stderr)
        return obj

    def write_fixture(name, x, vx):
        path = pathlib.Path(fixtures) / f"{name}.json"
        path.write_text(json.dumps({
            "position_m": [x, 0.0008, 0.0008],
            "velocity_m_s": [vx, 0.0, 0.0],
            "radius_m": 5e-6,
            "mass_kg": 1e-12,
        }), encoding="utf-8")
        return path

    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                call("session", "list")
                break
            except (AssertionError, OSError):
                if daemon.poll() is not None or time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)

        created = call("session", "create", "--particle-motion", "stokes_position_contacts",
                       "--config", CONFIG)
        sid = created["session_id"]
        # Establish known non-overlapping input before Step. Contact gap is 4e-8 m;
        # closing speed 1.6e-2 m/s initially; the control below measures actual
        # overlap after the strongly dissipative Stokes substep.
        first = call("particle", "spawn", "--id", sid, "--revision", created["revision"],
                     "--fixture", write_fixture("left", 0.0008, 0.008))
        second = call("particle", "spawn", "--id", sid, "--revision", first["revision"],
                      "--fixture", write_fixture("right", 0.00081004, -0.008))
        left_id = first["data"]["entity_id"]
        right_id = second["data"]["entity_id"]

        def inspect(entity_id, session=sid):
            return call("particle", "inspect", "--id", session, "--entity-id", entity_id)["data"]

        before_left, before_right = inspect(left_id), inspect(right_id)

        r0, r1 = before_left["radius_m"], before_right["radius_m"]
        assert math.dist(before_left["position_m"], before_right["position_m"]) > r0 + r1
        assert before_left["velocity_m_s"][0] > 0 and before_right["velocity_m_s"][0] < 0
        tracer_before = call("field", "summary", "--id", sid, "--field", "tracer")["data"]
        assert tracer_before["total_mol"] > 0, tracer_before

        stepped = call("session", "step", "--id", sid, "--revision", second["revision"],
                       "--ticks", "1")
        assert stepped["tick"] == "1" and stepped["data"]["committed_ticks"] == "1", stepped
        assert stepped["data"]["field_due_this_call"] == 1 and stepped["data"]["field_kernel_executed"] is True, stepped
        after_left, after_right = inspect(left_id), inspect(right_id)
        # Independent geometric nonpenetration oracle for chosen closing-contact case.
        distance = math.dist(after_left["position_m"], after_right["position_m"])
        penetration = max(0.0, r0 + r1 - distance)
        assert penetration <= 0.01 * min(r0, r1), {
            "distance_m": distance, "radii_m": [r0, r1], "penetration_m": penetration,
            "limit_m": 0.01 * min(r0, r1), "positions": [after_left, after_right],
        }
        tracer_after = call("field", "summary", "--id", sid, "--field", "tracer")["data"]
        # Fixture has closed boundaries; tracer transfer is zero, so inventory remains stable.
        assert math.isclose(tracer_after["total_mol"], tracer_before["total_mol"],
                            rel_tol=1e-5, abs_tol=1e-30), (tracer_before, tracer_after)

        # A control with identical inputs and the contact stage disabled must
        # actually penetrate after Stokes drag; otherwise the fixture is vacuous.
        control = call("session", "create", "--particle-motion", "stokes_reflection", "--config", CONFIG)
        cid = control["session_id"]
        c1 = call("particle", "spawn", "--id", cid, "--revision", control["revision"],
                  "--fixture", pathlib.Path(fixtures) / "left.json")
        c2 = call("particle", "spawn", "--id", cid, "--revision", c1["revision"],
                  "--fixture", pathlib.Path(fixtures) / "right.json")
        call("session", "step", "--id", cid, "--revision", c2["revision"], "--ticks", "1")
        a = inspect(c1["data"]["entity_id"], cid)["position_m"]
        b = inspect(c2["data"]["entity_id"], cid)["position_m"]
        control_penetration = max(0, r0 + r1 - math.dist(a, b))
        tolerance = 0.01 * min(r0, r1)
        assert control_penetration > 2 * tolerance, (control_penetration, tolerance)
        print(f"PASS: CUDA Step penetration={penetration:.9g} m, control={control_penetration:.9g} m, "
              f"tolerance={tolerance:.9g} m; closed tracer inventory conserved")
    finally:
        daemon.terminate()
        daemon.wait(timeout=10)
