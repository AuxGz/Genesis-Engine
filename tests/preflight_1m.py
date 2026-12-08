#!/usr/bin/env python3
"""Probe one-million seeded particles through authenticated local daemon CLI.

Run from repository root: python tests/preflight_1m.py [--binary PATH] [--ticks N]
Does not build or launch a standalone/offline simulation. Requires real CUDA runtime.
All temporary files, LOCALAPPDATA state and logs stay under .genesis-local/tmp.
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUESTED = 1_000_000
TMP_ROOT = (ROOT / ".genesis-local" / "tmp").resolve()


def run(binary, args, env, timeout=120):
    return subprocess.run([str(binary), *args, "--connect", env["GENESIS_PREFLIGHT_ADDR"], "--json"],
                          cwd=ROOT, env=env, text=True, capture_output=True, timeout=timeout)


def decode(result):
    try:
        return json.loads(result.stdout)
    except (json.JSONDecodeError, TypeError):
        return None


def response(result):
    return {"exit_code": result.returncode, "json": decode(result),
            "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}


def finish(report, code):
    print(json.dumps(report, indent=2))
    return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/genesis.exe")
    parser.add_argument("--config", type=Path, default=ROOT / "experiments/phase1-aquatic.json")
    parser.add_argument("--ticks", type=int, default=1)
    args = parser.parse_args()
    if args.ticks < 1:
        parser.error("--ticks must be >= 1")
    binary, config_path = args.binary.resolve(), args.config.resolve()
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    work = TMP_ROOT / f"preflight-1m-{uuid.uuid4().hex}"
    work.mkdir()
    local = work / "LOCALAPPDATA"
    local.mkdir()
    env = os.environ.copy()
    env.update({"LOCALAPPDATA": str(local), "TMP": str(work), "TEMP": str(work), "TMPDIR": str(work)})
    daemon = None
    report = {"requested_particles": REQUESTED, "status": "failure", "temporary_root": str(work)}
    try:
        if not binary.is_file():
            report.update(status="blocked", reason=f"binary not found: {binary}")
            return finish(report, 2)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["particles"]["count"] = REQUESTED
        workload = work / "one-million.json"
        workload.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            address = f"127.0.0.1:{sock.getsockname()[1]}"
        env["GENESIS_PREFLIGHT_ADDR"] = address
        daemon_log = (work / "daemon.log").open("w", encoding="utf-8")
        daemon = subprocess.Popen([str(binary), "serve", "--listen", address], cwd=ROOT,
                                  env=env, stdout=daemon_log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 30
        while True:
            if daemon.poll() is not None:
                report.update(reason="daemon exited before authenticated readiness", daemon_exit_code=daemon.returncode)
                return finish(report, 1)
            ready = run(binary, ["session", "list"], env, timeout=10)
            before = decode(ready)
            if ready.returncode == 0 and isinstance(before, dict) and before.get("ok") is True:
                break
            if time.monotonic() >= deadline:
                report.update(reason="daemon readiness timeout", readiness=response(ready))
                return finish(report, 1)
            time.sleep(.1)

        created = run(binary, ["session", "create", "--seeded", "--particle-motion",
                              "stokes_position_contacts", "--config", str(workload)], env)
        create_obj = decode(created)
        report["create"] = response(created)
        if not isinstance(create_obj, dict) or create_obj.get("ok") is not True:
            after_result = run(binary, ["session", "list"], env)
            after = decode(after_result)
            unchanged = (after_result.returncode == 0 and isinstance(after, dict)
                         and after.get("ok") is True and after.get("data") == before.get("data"))
            structured = isinstance(create_obj, dict) and create_obj.get("ok") is False
            report["rejection"] = {"classification": "structured_preflight_rejection" if structured else "unstructured_failure",
                                   "sessions_unchanged": unchanged,
                                   "session_list_before": before, "session_list_after": after}
            report["cap"] = create_obj.get("error") if isinstance(create_obj, dict) else None
            report["status"] = "rejected" if structured and unchanged else "failure"
            return finish(report, 0 if report["status"] == "rejected" else 1)

        data = create_obj.get("data") if isinstance(create_obj.get("data"), dict) else {}
        session_id = create_obj.get("session_id") or data.get("session_id")
        observed = data.get("active_particle_count", data.get("active_particles"))
        report.update(status="accepted", session_id=session_id, observed_particle_count=observed,
                      seeded_create=create_obj)
        if (created.returncode != 0 or not session_id or type(observed) is not int
                or create_obj.get("tick") != "0" or create_obj.get("revision") != 1
                or data.get("generator_version") != "seeded_centres_v1"):
            report.update(status="failure", reason="seeded create returned inconsistent initial state")
            return finish(report, 1)
        report["cap"] = {"requested": REQUESTED, "observed": observed,
                         "difference": REQUESTED - observed,
                         "interpretation": "observed count below request" if observed < REQUESTED else "requested count accepted"}
        stepped = run(binary, ["session", "step", "--id", str(session_id), "--revision", "1",
                               "--ticks", str(args.ticks)], env, timeout=1800)
        step_obj = decode(stepped)
        report["step"] = response(stepped)
        if (stepped.returncode != 0 or not isinstance(step_obj, dict) or step_obj.get("ok") is not True
                or step_obj.get("session_id") != session_id or step_obj.get("tick") != str(args.ticks)
                or step_obj.get("revision") != 2
                or step_obj.get("data", {}).get("committed_ticks") != str(args.ticks)):
            report.update(status="failure", reason="create accepted; same-session step failed")
            return finish(report, 1)
        metrics = run(binary, ["session", "metrics", "--id", str(session_id)], env)
        report["post_step_metrics"] = response(metrics)
        metrics_obj = decode(metrics)
        if (metrics.returncode != 0 or not isinstance(metrics_obj, dict)
                or metrics_obj.get("ok") is not True or metrics_obj.get("tick") != str(args.ticks)
                or metrics_obj.get("revision") != 2
                or metrics_obj.get("data", {}).get("active_particles") != observed
                or observed != REQUESTED):
            report.update(status="failure", reason="full requested population not verified after Step")
            return finish(report, 1)
        report.update(status="stepped", observed_step=step_obj)
        return finish(report, 0)
    except Exception as exc:
        report.update(status="failure", reason=f"{type(exc).__name__}: {exc}")
        return finish(report, 1)
    finally:
        if daemon is not None:
            daemon.terminate()
            try:
                daemon.wait(timeout=10)
            except subprocess.TimeoutExpired:
                daemon.kill()
                daemon.wait()


if __name__ == "__main__":
    sys.exit(main())
