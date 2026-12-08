"""Public daemon job contract. Requires a Windows build of genesis.exe."""
import json
import os
import pathlib
import socket
import subprocess
import time

EXE = pathlib.Path("target/debug/genesis.exe").resolve()
CONFIG = pathlib.Path("experiments/phase1-aquatic.json").resolve()
TMP = pathlib.Path(".genesis-local/tmp").resolve()


def main():
    if not EXE.is_file():
        raise RuntimeError(f"debug executable missing: {EXE}")
    TMP.mkdir(parents=True, exist_ok=True)
    home = TMP / "daemon-jobs-localappdata"
    home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, LOCALAPPDATA=str(home))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        addr = f"127.0.0.1:{sock.getsockname()[1]}"
    daemon = subprocess.Popen([str(EXE), "serve", "--listen", addr], env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def call(*args, ok=True, timeout=10):
        result = subprocess.run([str(EXE), *args, "--connect", addr, "--json"], env=env,
                                capture_output=True, text=True, timeout=timeout)
        response = json.loads(result.stdout)
        assert response["ok"] is ok, (args, response, result.stderr)
        assert (result.returncode == 0) is ok, (args, result.returncode, result.stderr)
        return response

    try:
        deadline = time.monotonic() + 20
        while True:
            try:
                call("session", "list")
                break
            except (AssertionError, OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
                if daemon.poll() is not None or time.monotonic() >= deadline:
                    raise
                time.sleep(.1)

        created = call("session", "create", "--config", str(CONFIG))
        sid, rev = created["session_id"], int(created["revision"])
        unrelated = call("session", "create", "--config", str(CONFIG))
        other_id = unrelated["session_id"]
        other_before = call("session", "status", "--id", other_id)

        stale = call("session", "job-start", "--id", sid, "--revision", str(rev - 1),
                     "--ticks", "3", ok=False)
        assert stale["ok"] is False, stale

        started = call("session", "job-start", "--id", sid, "--revision", str(rev), "--ticks", "3")
        job_id = started["data"]["job_id"]
        assert isinstance(job_id, str) and job_id.isdecimal(), started
        assert started["data"]["confirmed_ticks"] == 0, started
        status = call("session", "job-status", "--job-id", job_id)
        assert status["data"]["job_id"] == job_id, status
        assert status["data"]["state"] in ("RUNNING", "SUCCEEDED"), status
        assert 0 <= int(status["data"]["confirmed_ticks"]) <= 3, status

        deadline = time.monotonic() + 30
        while status["data"]["state"] == "RUNNING" and time.monotonic() < deadline:
            time.sleep(.05)
            status = call("session", "job-status", "--job-id", job_id)
        assert status["data"]["state"] == "SUCCEEDED", status
        assert int(status["data"]["confirmed_ticks"]) == 3, status
        completed_session = call("session", "status", "--id", sid)
        assert int(completed_session["tick"]) == 3, completed_session

        cancel_start = call("session", "job-start", "--id", sid,
                            "--revision", str(completed_session["revision"]), "--ticks", "10000")
        cancel_id = cancel_start["data"]["job_id"]
        assert cancel_start["data"]["confirmed_ticks"] == 0, cancel_start
        busy = call("session", "job-start", "--id", sid,
                    "--revision", str(completed_session["revision"]), "--ticks", "1", ok=False)
        assert busy["error"]["code"] == "BUSY", busy
        cancel_ack = call("session", "job-cancel", "--job-id", cancel_id)
        assert cancel_ack["ok"] is True, cancel_ack
        deadline = time.monotonic() + 30
        cancel_status = call("session", "job-status", "--job-id", cancel_id)
        while cancel_status["data"]["state"] in ("RUNNING", "CANCELLING", "CANCEL_REQUESTED") and time.monotonic() < deadline:
            time.sleep(.05)
            cancel_status = call("session", "job-status", "--job-id", cancel_id)
        assert cancel_status["data"]["state"] == "CANCELLED", cancel_status
        stopped_at = int(cancel_status["data"]["confirmed_ticks"])
        assert 0 < stopped_at < 10000, cancel_status
        first = call("session", "status", "--id", sid)
        time.sleep(.25)
        second = call("session", "status", "--id", sid)
        assert int(first["tick"]) == int(second["tick"]) == 3 + stopped_at, (first, second, cancel_status)
        other_after = call("session", "status", "--id", other_id)
        assert other_after["tick"] == other_before["tick"] and other_after["revision"] == other_before["revision"], (other_before, other_after)
        print(f"PASS: completed 3 ticks, stale and concurrent starts rejected, cancelled at {stopped_at}/10000 committed job ticks; unrelated session unchanged")
    finally:
        daemon.terminate()
        daemon.wait(timeout=10)


if __name__ == "__main__":
    main()
