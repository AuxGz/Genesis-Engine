"""Run 1000 committed CUDA ticks and verify closed tracer transport via CLI."""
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

with tempfile.TemporaryDirectory() as home:
    env = dict(os.environ, LOCALAPPDATA=home)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        addr = f"127.0.0.1:{sock.getsockname()[1]}"
    daemon = subprocess.Popen([EXE, "serve", "--listen", addr], env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    def call(*args, ok=True):
        result = subprocess.run([EXE, *args, "--connect", addr], env=env,
                                capture_output=True, text=True, timeout=180)
        obj = json.loads(result.stdout)
        assert obj["ok"] is ok, (args, result.returncode, obj, result.stderr)
        assert (result.returncode == 0) is ok, (args, result.returncode, obj)
        return obj

    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                if call("session", "list", "--json")["ok"]:
                    break
            except (AssertionError, json.JSONDecodeError):
                if daemon.poll() is not None or time.monotonic() > deadline:
                    raise
            time.sleep(0.1)

        created = call("session", "create", "--config", str(CONFIG), "--json")
        sid = created["session_id"]
        def summary():
            return call("field", "summary", "--id", sid, "--field", "tracer", "--json")

        before = summary()
        assert before["tick"] == "0", before
        assert before["data"]["total_mol"] > 0, before
        positions = "[[0.00165,0.00165,0.00165],[0.00175,0.00165,0.00165],[0.00155,0.00165,0.00165]]"
        def samples():
            return call("field", "sample", "--id", sid, "--field", "tracer",
                        "--positions-m", positions, "--json")
        sample_before = samples()
        initial_revision = created["revision"]

        # Transfer into closed tracer inventory; verify exact accepted amount and revision.
        amount = 1e-12
        transfer = call("field", "transfer", "--id", sid, "--revision", str(initial_revision),
                        "--field", "tracer", "--position-m", "0.0008,0.0008,0.0008",
                        "--amount-mol", str(amount), "--reason", "1000-tick transport audit", "--json")
        assert transfer["data"]["actual_mol"] == amount, transfer
        audited_revision = transfer["revision"]
        after_transfer = summary()
        assert math.isclose(after_transfer["data"]["total_mol"] - before["data"]["total_mol"],
                            transfer["data"]["actual_mol"], rel_tol=1e-12, abs_tol=1e-24), (before, transfer, after_transfer)
        audit_total = after_transfer["data"]["total_mol"]

        # Rejected stale write must preserve committed summary exactly.
        rejected = call("field", "transfer", "--id", sid, "--revision", str(initial_revision),
                        "--field", "tracer", "--position-m", "0.0008,0.0008,0.0008",
                        "--amount-mol", str(amount), "--reason", "stale preservation check", "--json", ok=False)
        assert rejected["error"]["code"] == "CONFLICT", rejected
        preserved = summary()
        assert preserved["revision"] == after_transfer["revision"] and preserved["data"] == after_transfer["data"], (preserved, after_transfer)

        stepped = call("session", "step", "--id", sid, "--revision", str(audited_revision), "--ticks", "1000", "--json")
        assert stepped["ok"] and stepped["tick"] == "1000", stepped
        after = summary()
        sample_after = samples()
        assert after["tick"] == "1000", after
        data = after["data"]
        assert data["nonfinite_count"] == 0 and data["negative_count"] == 0, data
        assert math.isfinite(data["min"]) and math.isfinite(data["max"]), data
        assert math.isclose(data["total_mol"], audit_total, rel_tol=1e-5, abs_tol=1e-24), (audit_total, data)
        assert sample_before["data"]["count"] == sample_after["data"]["count"] == 3
        values = sample_after["data"]["values"]
        assert max(values) > min(values), (positions, values)

        print(json.dumps({
            "result": "PASS", "committed_tick": after["tick"],
            "before_mol": before["data"]["total_mol"],
            "audited_transfer_mol": transfer["data"]["actual_mol"],
            "expected_after_transfer_mol": audit_total,
            "after_mol": data["total_mol"],
            "mass_error_mol": data["total_mol"] - audit_total,
            "concentration_min_mol_m3": data["min"], "concentration_max_mol_m3": data["max"],
            "negative_count": data["negative_count"], "nonfinite_count": data["nonfinite_count"],
            "bounded_sample_positions_m": json.loads(positions),
            "bounded_sample_values_mol_m3": values,
            "sample_spread_mol_m3": max(values) - min(values),
            "stale_write_error": rejected["error"]["code"],
            "stale_preserved_revision": preserved["revision"]
        }, sort_keys=True))
    finally:
        daemon.terminate()
        daemon.wait(timeout=10)
