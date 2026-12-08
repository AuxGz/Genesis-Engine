"""Observe committed daemon snapshots in one native renderer window.

Requires existing built CLI and native renderer; interactive Windows GPU required.
"""
import json
import ctypes as C
from ctypes import wintypes as W
import math
import os
import pathlib
import queue
import socket
import subprocess
import tempfile
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
CLI = ROOT / "target/debug/genesis.exe"
RENDERER = ROOT / "desktop/renderer/target/debug/genesis-native-renderer.exe"
POLL_SECONDS = 20


def native_resize_and_select(pid, entity_id):
    """Resize only renderer-owned HWND without activation; verify client geometry."""
    user32 = C.WinDLL("user32", use_last_error=True)
    handles = []
    callback = C.WINFUNCTYPE(W.BOOL, W.HWND, W.LPARAM)
    @callback
    def find(hwnd, _):
        owner = W.DWORD()
        user32.GetWindowThreadProcessId(hwnd, C.byref(owner))
        title = C.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, title, len(title))
        if owner.value == pid and user32.IsWindowVisible(hwnd) and "bounded snapshot viewport" in title.value:
            handles.append(hwnd)
        return True
    assert user32.EnumWindows(find, 0) and len(handles) == 1, handles
    hwnd = W.HWND(handles[0])
    before = W.RECT()
    assert user32.GetClientRect(hwnd, C.byref(before))
    old_size = (before.right - before.left, before.bottom - before.top)
    # SetWindowPos on the exact PID-owned HWND; SWP_NOACTIVATE prevents focus theft.
    assert user32.SetWindowPos(hwnd, 0, 0, 0, max(320, old_size[0] - 137),
                               max(240, old_size[1] - 83), 0x0002 | 0x0004 | 0x0010)
    rect = W.RECT()
    until = time.monotonic() + 3
    while time.monotonic() < until:
        assert user32.GetClientRect(hwnd, C.byref(rect))
        size = (rect.right - rect.left, rect.bottom - rect.top)
        if size != old_size:
            break
        time.sleep(.05)
    assert size != old_size and min(size) >= 1, (old_size, size)
    print(f"PASS: resized native client {old_size}->{size} without activation")
    return hwnd, size


def verify_resized_selection(hwnd, size, entity_id):
    user32 = C.WinDLL("user32", use_last_error=True)
    center = ((size[1] // 2) << 16) | (size[0] // 2)
    for message, keys in ((0x200, 0), (0x204, 2), (0x205, 0)):
        assert user32.PostMessageW(hwnd, message, keys, center)
    title = C.create_unicode_buffer(256)
    until = time.monotonic() + 3
    while time.monotonic() < until:
        user32.GetWindowTextW(hwnd, title, len(title))
        if title.value == f"Genesis — particle {entity_id}":
            print(f"PASS: resized-window right-click selected entity {entity_id}")
            return
        time.sleep(.05)
    raise AssertionError(f"native selection not confirmed after resized presentation: {title.value!r}; size={size}")




def main():
    if not CLI.is_file() or not RENDERER.is_file():
        raise SystemExit(f"required binary missing: CLI={CLI.is_file()} renderer={RENDERER.is_file()}")
    with tempfile.TemporaryDirectory() as home:
        env = dict(os.environ, LOCALAPPDATA=home)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            addr = f"127.0.0.1:{sock.getsockname()[1]}"
        daemon = subprocess.Popen([str(CLI), "serve", "--listen", addr], env=env, stdout=subprocess.DEVNULL)

        def cli(*args):
            result = subprocess.run([str(CLI), *args, "--connect", addr, "--json"], env=env,
                                    capture_output=True, timeout=30)
            try:
                response = json.loads(result.stdout)
            except json.JSONDecodeError as exc:
                raise AssertionError(f"CLI returned non-JSON: {result.returncode} {result.stdout!r} {result.stderr!r}") from exc
            assert result.returncode == 0 and response.get("ok") is True, (args, result.returncode, response, result.stderr)
            return response

        renderer = None
        try:
            deadline = time.monotonic() + POLL_SECONDS
            while True:
                try:
                    cli("session", "list")
                    break
                except (AssertionError, OSError, subprocess.TimeoutExpired):
                    if daemon.poll() is not None or time.monotonic() >= deadline:
                        raise
                    time.sleep(.1)

            config = json.loads((ROOT / "experiments/phase1-aquatic.json").read_text(encoding="utf-8"))
            config["world"]["gravity_m_s2"] = [0, 0, 0]
            config_path = pathlib.Path(home) / "live-config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            created = cli("session", "create", "--particle-motion", "gravity_reflection", "--config", str(config_path))
            sid = created["session_id"]
            fixture = {"position_m": [0.0007, 0.0008, 0.0008], "velocity_m_s": [0.01, 0, 0],
                       "radius_m": 5e-6, "mass_kg": 1e-12}
            fixture_path = pathlib.Path(home) / "live-particle.json"
            fixture_path.write_text(json.dumps(fixture), encoding="utf-8")
            spawned = cli("particle", "spawn", "--id", sid, "--revision", str(created["revision"]), "--fixture", str(fixture_path))
            entity_id = str(spawned["data"]["entity_id"])

            def snapshot():
                envelope = cli("particle", "snapshot", "--id", sid, "--limit", "8")
                assert envelope["session_id"] == sid, envelope
                data = envelope["data"]
                assert data["unit"] == "m" and data["count"] == 1 and not data["truncated"], data
                particle = data["particles"][0]
                assert str(particle["entity_id"]) == entity_id, particle
                return {"tick": str(envelope["tick"]), "revision": envelope["revision"],
                        "selection": entity_id, "truncated": data["truncated"],
                        "particles": [{"id": entity_id, "position_m": particle["position_m"],
                                       "radius_m": particle["radius_m"]}]}

            initial = snapshot()
            assert initial["tick"] == "0", initial
            renderer = subprocess.Popen([str(RENDERER), "--stream-stdin"],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, cwd=ROOT, bufsize=0)
            markers = queue.Queue()
            reader = threading.Thread(target=read_markers, args=(renderer, markers), daemon=True)
            reader.start()
            write_frame(renderer, initial)
            wait_for_marker(renderer, markers, initial, deadline=time.monotonic() + POLL_SECONDS)
            resized_hwnd, resized_size = native_resize_and_select(renderer.pid, entity_id)

            # External authoritative mutation only after initial presentation and native resize.
            stepped = cli("session", "step", "--id", sid, "--revision", str(initial["revision"]), "--ticks", "1")
            committed = None
            deadline = time.monotonic() + POLL_SECONDS
            while time.monotonic() < deadline:
                candidate = snapshot()
                if candidate != initial and int(candidate["revision"]) > int(initial["revision"]):
                    committed = candidate
                    break
                time.sleep(.1)
            assert committed is not None, "bounded snapshot poll saw no changed committed state"
            assert committed["tick"] == stepped["tick"] == "1", (committed, stepped)
            assert committed["revision"] == stepped["revision"] > initial["revision"], (committed, stepped)
            p = committed["particles"][0]
            dt = int(config["clock"]["tick_duration_ns"]) * 1e-9
            expected_x = fixture["position_m"][0] + fixture["velocity_m_s"][0] * dt
            assert math.isclose(p["position_m"][0], expected_x, rel_tol=2e-7), p
            assert p["position_m"][0] > initial["particles"][0]["position_m"][0]
            write_frame(renderer, committed)
            wait_for_marker(renderer, markers, committed, deadline=time.monotonic() + POLL_SECONDS)
            verify_resized_selection(resized_hwnd, resized_size, entity_id)
            renderer.stdin.close()
            renderer.wait(timeout=POLL_SECONDS)
            reader.join(timeout=2)
            remaining = []
            while True:
                try:
                    remaining.append(markers.get_nowait())
                except queue.Empty:
                    break
            assert renderer.returncode == 0, (renderer.returncode, remaining)
            assert "presented_frames=2" in remaining, remaining
            assert cli("session", "metrics", "--id", sid)["tick"] == "1"
            print(f"PASS: live committed snapshots presented in one renderer window; entity={entity_id}; daemon remains active")
        finally:
            if renderer is not None and renderer.poll() is None:
                renderer.kill()
                renderer.wait(timeout=5)
            daemon.terminate()
            daemon.wait(timeout=10)


def write_frame(process, snapshot):
    payload = json.dumps(snapshot, separators=(",", ":")).encode()
    process.stdin.write(len(payload).to_bytes(4, "big") + payload)
    process.stdin.flush()


def read_markers(process, output):
    for line in iter(process.stdout.readline, b""):
        output.put(line.decode().strip())
    process.stdout.close()


def wait_for_marker(process, output, snapshot, deadline):
    expected = f"presented_snapshot tick={snapshot['tick']} revision={snapshot['revision']}"
    while time.monotonic() < deadline:
        if process.poll() is not None and output.empty():
            raise AssertionError(f"renderer exited before {expected}; stderr={process.stderr.read()!r}")
        try:
            line = output.get(timeout=min(.1, max(0, deadline - time.monotonic())))
        except queue.Empty:
            continue
        if line == expected:
            return
        if line.startswith("snapshot stream failed:"):
            raise AssertionError(line)
    raise AssertionError(f"timed out waiting for {expected}")


if __name__ == "__main__":
    main()
