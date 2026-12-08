"""Pipe live bounded daemon snapshot through native renderer frame smoke.

Requires built target/debug/genesis.exe and desktop/renderer/target/debug/genesis-native-renderer.exe.
GPU/window smoke is intended for interactive Windows with a graphics adapter.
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
CLI = ROOT / "target/debug/genesis.exe"
RENDERER = ROOT / "desktop/renderer/target/debug/genesis-native-renderer.exe"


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

        try:
            deadline = time.monotonic() + 20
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
            config_path = pathlib.Path(home) / "render-config.json"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            created = cli("session", "create", "--particle-motion", "gravity_reflection", "--config", str(config_path))
            sid = created["session_id"]
            fixture = {"position_m": [0.0007, 0.0008, 0.0008], "velocity_m_s": [0.01, 0, 0],
                       "radius_m": 5e-6, "mass_kg": 1e-12}
            fixture_path = pathlib.Path(home) / "render-smoke-particle.json"
            fixture_path.write_text(json.dumps(fixture), encoding="utf-8")
            spawned = cli("particle", "spawn", "--id", sid, "--revision", str(created["revision"]),
                          "--fixture", str(fixture_path))
            entity_id = str(spawned["data"]["entity_id"])
            envelope = cli("particle", "snapshot", "--id", sid, "--limit", "8")
            assert envelope["ok"] and envelope["session_id"] == sid, envelope
            data = envelope["data"]
            assert data["unit"] == "m" and data["count"] == 1 and not data["truncated"], data
            assert len(data["particles"]) == 1 and str(data["particles"][0]["entity_id"]) == entity_id, data

            # Explicit CLI-envelope -> renderer-contract adapter. Preserve actual IDs/positions;
            # renderer's `selection` is the selected entity ID, not a fabricated coordinate.
            renderer_input = {
                "tick": str(envelope["tick"]),
                "revision": envelope["revision"],
                "selection": entity_id,
                "truncated": data["truncated"],
                "particles": [{
                    "id": str(p["entity_id"]),
                    "position_m": p["position_m"],
                    "radius_m": p["radius_m"],
                } for p in data["particles"]],
            }
            proc = subprocess.run([str(RENDERER), "--stdin", "--frames", "1"], input=json.dumps(renderer_input),
                                  text=True, capture_output=True, timeout=60, cwd=ROOT)
            assert proc.returncode == 0, f"renderer failed closed: exit={proc.returncode}, stdout={proc.stdout!r}, stderr={proc.stderr!r}"
            expected = f"snapshot tick={renderer_input['tick']} revision={renderer_input['revision']} particles=1 truncated=false"
            assert expected in proc.stdout and "presented_frames=1" in proc.stdout, (expected, proc.stdout, proc.stderr)
            before = json.dumps(renderer_input).encode()
            stepped = cli("session", "step", "--id", sid, "--revision", str(envelope["revision"]), "--ticks", "1")
            later = cli("particle", "snapshot", "--id", sid, "--limit", "8")
            assert later["tick"] == stepped["tick"] == "1"
            assert later["revision"] == stepped["revision"] > envelope["revision"]
            moved = later["data"]["particles"][0]
            assert moved["entity_id"] == entity_id
            dt = int(config["clock"]["tick_duration_ns"]) * 1e-9
            expected_x = fixture["position_m"][0] + fixture["velocity_m_s"][0] * dt
            assert math.isclose(moved["position_m"][0], expected_x, rel_tol=2e-7), moved
            assert moved["position_m"][0] > renderer_input["particles"][0]["position_m"][0]
            renderer_input.update(tick=later["tick"], revision=later["revision"])
            renderer_input["particles"][0].update(position_m=moved["position_m"], radius_m=moved["radius_m"])
            proc = subprocess.run([str(RENDERER), "--stdin", "--frames", "1"], input=json.dumps(renderer_input),
                                  text=True, capture_output=True, timeout=60, cwd=ROOT)
            assert proc.returncode == 0 and "presented_frames=1" in proc.stdout, (proc.stdout, proc.stderr)
            assert f"snapshot tick=1 revision={later['revision']} particles=1 truncated=false" in proc.stdout
            after = json.dumps(renderer_input).encode()
            payload = b"".join(len(frame).to_bytes(4, "big") + frame for frame in (before, after))
            stream = subprocess.run([str(RENDERER), "--stream-stdin", "--frames", "2"], input=payload,
                                    capture_output=True, timeout=60, cwd=ROOT)
            assert stream.returncode == 0, (stream.stdout, stream.stderr)
            assert stream.stdout.decode().splitlines() == [
                f"presented_snapshot tick={envelope['tick']} revision={envelope['revision']}",
                f"presented_snapshot tick=1 revision={later['revision']}",
                "presented_frames=2",
            ], stream.stdout
            assert cli("session", "metrics", "--id", sid)["tick"] == "1"
            print(f"PASS: both CUDA snapshots presented in one native window; entity {entity_id}, final x={moved['position_m'][0]:.10g} m; daemon still active")
        finally:
            daemon.terminate()
            daemon.wait(timeout=10)


if __name__ == "__main__":
    main()
