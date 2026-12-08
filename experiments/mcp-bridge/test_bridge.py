"""Regression: stdio protocol dispatch through a live authenticated CLI daemon."""
import json
import os
import pathlib
import socket
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]
EXE = ROOT / "target" / "debug" / "genesis.exe"
BRIDGE = pathlib.Path(__file__).with_name("bridge.py")


def request(proc, msg):
    proc.stdin.write(json.dumps(msg) + "\n")
    proc.stdin.flush()
    return json.loads(proc.stdout.readline())


def main():
    with tempfile.TemporaryDirectory() as home:
        env = dict(os.environ, LOCALAPPDATA=home, GENESIS_CLI=str(EXE))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            addr = f"127.0.0.1:{sock.getsockname()[1]}"
        env["GENESIS_CONNECT"] = addr
        daemon = subprocess.Popen([str(EXE), "serve", "--listen", addr], env=env,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            def cli(*args):
                return subprocess.run([str(EXE), *args, "--connect", addr, "--json"],
                                      env=env, capture_output=True, text=True, timeout=30)
            deadline = time.monotonic() + 20
            while True:
                r = cli("session", "list")
                if r.returncode == 0 and json.loads(r.stdout).get("ok"):
                    break
                if daemon.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("authenticated daemon did not become ready")
                time.sleep(.1)
            created = cli("session", "create", "--config", str(ROOT / "experiments" / "phase1-aquatic.json"))
            assert created.returncode == 0, created.stderr
            session_id = json.loads(created.stdout)["session_id"]
            bridge = subprocess.Popen([sys.executable, str(BRIDGE)], env=env, text=True,
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                init = request(bridge, {"jsonrpc":"2.0", "id":1, "method":"initialize", "params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"test","version":"1"}}})
                assert init["result"]["serverInfo"]["version"] == "0.1.0-experimental"
                tools = request(bridge, {"jsonrpc":"2.0", "id":2, "method":"tools/list"})["result"]["tools"]
                assert {t["name"] for t in tools} == {"session_list", "session_metrics", "session_step", "session_pause"}
                listed = request(bridge, {"jsonrpc":"2.0", "id":3, "method":"tools/call", "params":{"name":"session_list","arguments":{}}})
                assert not listed.get("error"), listed
                got = json.loads(listed["result"]["content"][0]["text"])
                assert session_id in json.dumps(got)
                metrics = request(bridge, {"jsonrpc":"2.0", "id":4, "method":"tools/call", "params":{"name":"session_metrics","arguments":{"id":session_id}}})
                assert not metrics.get("error"), metrics
                metric_data = json.loads(metrics["result"]["content"][0]["text"])
                assert metric_data.get("ok") is True
                # Same daemon/session parity: CLI and bridge mutations share revisions.
                stepped = request(bridge, {"jsonrpc":"2.0", "id":5, "method":"tools/call", "params":{"name":"session_step","arguments":{"id":session_id,"revision":1,"ticks":2}}})
                assert not stepped.get("error"), stepped
                step_data = json.loads(stepped["result"]["content"][0]["text"])
                assert step_data["revision"] == 2 and step_data["tick"] == "2", step_data
                stale = request(bridge, {"jsonrpc":"2.0", "id":6, "method":"tools/call", "params":{"name":"session_step","arguments":{"id":session_id,"revision":1,"ticks":1}}})
                assert stale.get("error") and "revision changed" in stale["error"]["message"], stale
                cli_status = cli("session", "status", "--id", session_id)
                status_data = json.loads(cli_status.stdout)
                assert status_data["revision"] == 2 and status_data["tick"] == "2", status_data
                paused = request(bridge, {"jsonrpc":"2.0", "id":7, "method":"tools/call", "params":{"name":"session_pause","arguments":{"id":session_id,"revision":2}}})
                assert not paused.get("error"), paused
                pause_data = json.loads(paused["result"]["content"][0]["text"])
                assert pause_data["revision"] == 3 and pause_data["tick"] == "2", pause_data
                stale_pause = request(bridge, {"jsonrpc":"2.0", "id":8, "method":"tools/call", "params":{"name":"session_pause","arguments":{"id":session_id,"revision":2}}})
                assert stale_pause.get("error") and "revision changed" in stale_pause["error"]["message"], stale_pause
                after = json.loads(cli("session", "status", "--id", session_id).stdout)
                assert after["revision"] == 3 and after["tick"] == "2", after
                bad_id = request(bridge, {"jsonrpc":"2.0", "id":9, "method":"tools/call", "params":{"name":"session_metrics","arguments":{"id":"../bad"}}})
                assert bad_id.get("error"), bad_id
                oversized = request(bridge, {"jsonrpc":"2.0", "id":10, "method":"tools/call", "params":{"name":"session_step","arguments":{"id":session_id,"revision":3,"ticks":1001}}})
                assert oversized.get("error"), oversized
                print("PASS: discovered fixed tools; live authenticated Step/Pause, CLI parity, stale refusal, bounds, ID validation")
            finally:
                bridge.terminate()
                bridge.wait(timeout=5)
        finally:
            daemon.terminate()
            daemon.wait(timeout=10)


if __name__ == "__main__":
    main()
