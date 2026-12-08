"""Interrupt a live daemon run through a second authenticated CLI process.

Run from repository root after building target/debug/genesis.exe. Exit 0 on
verified pause, 1 on regression, 2 when run ended before pause could be tested.
"""
import json
import os
import pathlib
import socket
import subprocess
import tempfile
import time

EXE = pathlib.Path("target/debug/genesis.exe").resolve()
CONFIG = pathlib.Path("experiments/phase1-aquatic.json").resolve()
RUN_TICKS = 1_000_000
CALL_TIMEOUT = 10
ACTIVE_WINDOW = 15
STABILITY_WINDOW = 0.5


def main():
    if not EXE.is_file():
        raise RuntimeError(f"debug executable missing: {EXE}")
    with tempfile.TemporaryDirectory() as home:
        env = dict(os.environ, LOCALAPPDATA=home)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            address = f"127.0.0.1:{sock.getsockname()[1]}"

        daemon = subprocess.Popen(
            [str(EXE), "serve", "--listen", address], env=env,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        run = None
        try:
            def call(*args, timeout=CALL_TIMEOUT):
                result = subprocess.run(
                    [str(EXE), *args, "--connect", address, "--json"],
                    env=env, capture_output=True, text=True, timeout=timeout,
                )
                assert result.returncode == 0, (args, result.returncode, result.stdout, result.stderr)
                response = json.loads(result.stdout)
                assert response["ok"] is True, (args, response)
                return response

            # Initialize token/client path before starting timed operation.
            deadline = time.monotonic() + 15
            while True:
                try:
                    call("session", "list")
                    break
                except (AssertionError, OSError, subprocess.TimeoutExpired):
                    if daemon.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError("daemon did not become ready")
                    time.sleep(0.1)

            created = call("session", "create", "--config", str(CONFIG))
            session_id = created["session_id"]
            sid = ["--id", session_id]
            other_created = call("session", "create", "--config", str(CONFIG))
            other_sid = ["--id", other_created["session_id"]]
            other_before = call("session", "status", *other_sid)
            other_tick = int(other_before["tick"])
            other_revision = other_before["revision"]
            run = subprocess.Popen(
                [str(EXE), "session", "run", *sid, "--revision", "1",
                 "--ticks", str(RUN_TICKS), "--connect", address, "--json"],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )

            # Prelaunch pause CLI process only after run request has reached server
            # as far as process scheduling allows; concurrent request is the test.
            time.sleep(0.05)
            pause = subprocess.Popen(
                [str(EXE), "session", "pause", *sid, "--revision", "1", "--connect", address, "--json"],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            try:
                pause_out, pause_err = pause.communicate(timeout=ACTIVE_WINDOW)
            except subprocess.TimeoutExpired:
                raise AssertionError(
                    f"pause CLI did not complete within {ACTIVE_WINDOW}s while run active; "
                    "likely serialized behind uncancellable run"
                )

            assert pause.returncode == 0, (pause.returncode, pause_out, pause_err)
            paused = json.loads(pause_out)
            assert paused["ok"] is True, paused
            assert paused.get("data", {}).get("state") == "PAUSED", paused
            paused_tick = int(paused["tick"])

            try:
                run_out, run_err = run.communicate(timeout=ACTIVE_WINDOW)
            except subprocess.TimeoutExpired:
                raise AssertionError(f"run CLI did not return within {ACTIVE_WINDOW}s after pause")
            assert run.returncode == 0, (run.returncode, run_out, run_err)
            run_result = json.loads(run_out)
            assert run_result["ok"] is True, run_result
            assert run_result["data"]["stop_reason"] == "pause_requested" and 0 < paused_tick < RUN_TICKS, run_result
            assert int(run_result["tick"]) == paused_tick

            # Confirm no committed ticks after pause, including GPU clock view.
            first = call("session", "status", *sid)
            assert int(first["tick"]) == paused_tick, first
            time.sleep(STABILITY_WINDOW)
            second = call("session", "status", *sid)
            assert int(second["tick"]) == paused_tick, second
            validation = call("validate", *sid)
            assert validation["data"]["gpu_tick"] == str(paused_tick), validation

            # Read unrelated session independently after cancellation; pause must not leak.
            other_after = call("session", "status", *other_sid)
            assert int(other_after["tick"]) == other_tick, other_after
            assert other_after["revision"] == other_revision, other_after
            print(f"PASS: active run interrupted; paused tick remained {paused_tick}; second session untouched")
            return 0
        finally:
            if run is not None and run.poll() is None:
                run.kill()
                run.communicate()
            daemon.terminate()
            daemon.wait(timeout=10)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"RED: {type(exc).__name__}: {exc}")
        raise SystemExit(1)
