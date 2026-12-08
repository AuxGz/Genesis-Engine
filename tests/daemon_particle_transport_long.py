"""Run 1000 committed CUDA ticks with a spawned particle and tracer audit."""
import json
import math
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
    sphere = {"position_m": [0.0008, 0.0008, 0.0008], "velocity_m_s": [0, 0, 0],
              "radius_m": 0.000005, "mass_kg": 1e-12}
    fixture_path = pathlib.Path(fixtures) / "particle.json"
    fixture_path.write_text(json.dumps(sphere), encoding="utf-8")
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

        created = call("session", "create", "--particle-motion", "gravity_reflection",
                       "--config", str(CONFIG), "--json")
        sid = created["session_id"]
        spawned = call("particle", "spawn", "--id", sid, "--revision", str(created["revision"]),
                       "--fixture", str(fixture_path), "--json")
        assert spawned["revision"] == created["revision"] + 1, spawned

        def summary():
            return call("field", "summary", "--id", sid, "--field", "tracer", "--json")

        before = summary()
        assert before["tick"] == "0" and before["data"]["total_mol"] > 0, before
        amount = 1e-12
        transfer = call("field", "transfer", "--id", sid, "--revision", str(spawned["revision"]),
                        "--field", "tracer", "--position-m", "0.0008,0.0008,0.0008",
                        "--amount-mol", str(amount), "--reason", "1000-tick particle transport audit", "--json")
        assert transfer["data"]["actual_mol"] == amount, transfer
        expected_total = summary()["data"]["total_mol"]
        assert math.isclose(expected_total - before["data"]["total_mol"], amount,
                            rel_tol=1e-12, abs_tol=1e-24), (before, transfer, expected_total)

        try:
            stepped = call("session", "step", "--id", sid, "--revision", str(transfer["revision"]),
                           "--ticks", "1000", "--json", timeout=600)
        except AssertionError as exc:
            evidence = str(exc)
            print(json.dumps({"result": "REJECTED_BEFORE_COMPLETION", "reason": evidence,
                              "created": created, "spawned": spawned, "transfer": transfer}, sort_keys=True))
            raise
        after = summary()
        metrics = call("session", "metrics", "--id", sid, "--json")
        data = after["data"]
        assert stepped["tick"] == after["tick"] == metrics["tick"] == "1000", (stepped, after, metrics)
        assert stepped["data"]["committed_ticks"] == "1000", stepped
        assert stepped["data"]["field_due_count"] == 1000, stepped
        assert stepped["data"]["field_due_this_call"] == 1000, stepped
        assert data["nonfinite_count"] == 0 and data["negative_count"] == 0, data
        assert math.isfinite(data["min"]) and math.isfinite(data["max"]), data
        # Existing long transport acceptance: rel_tol=1e-5, abs_tol=1e-24 mol.
        assert math.isclose(data["total_mol"], expected_total, rel_tol=1e-5, abs_tol=1e-24), (expected_total, data)
        print(json.dumps({"result": "PASS", "created": created, "spawned": spawned,
                          "step": stepped, "summary": after, "metrics": metrics,
                          "expected_total_mol": expected_total,
                          "mass_error_mol": data["total_mol"] - expected_total,
                          "mass_tolerance": {"rel_tol": 1e-5, "abs_tol_mol": 1e-24}}, sort_keys=True))
    finally:
        daemon.terminate()
        daemon.wait(timeout=10)
