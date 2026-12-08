"""Public daemon checkpoint regression for contact solver budget persistence.

Run after building target/debug/genesis.exe on CUDA-capable Windows, or set
GENESIS_TEST_CLI_EXE to pin a different build. Uses authenticated CLI routes.
Generated config/checkpoint data stays under TMPDIR or project-local scratch.
"""
import json
import os
import pathlib
import socket
import subprocess
import time
import uuid

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXE = pathlib.Path(os.getenv("GENESIS_TEST_CLI_EXE", ROOT / "target/debug/genesis.exe")).resolve(strict=True)
TMP = pathlib.Path(os.getenv("TMPDIR", ROOT / ".genesis-local/tmp")).resolve()
TMP.mkdir(parents=True, exist_ok=True)
RUN = TMP / f"contact-budget-{uuid.uuid4().hex}"
RUN.mkdir()


def main():
    env = dict(os.environ)
    env["LOCALAPPDATA"] = str(RUN / "localappdata")
    pathlib.Path(env["LOCALAPPDATA"]).mkdir()
    base = json.loads((ROOT / "experiments" / "phase1-aquatic.json").read_text(encoding="utf-8"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{sock.getsockname()[1]}"
    daemon = subprocess.Popen([str(EXE), "serve", "--listen", address], cwd=ROOT, env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def call(*args, ok=True):
        result = subprocess.run([str(EXE), *map(str, args), "--connect", address, "--json"],
                                cwd=ROOT, env=env, capture_output=True, timeout=30)
        try:
            response = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise AssertionError(f"CLI returned no JSON: args={args!r}, exit={result.returncode}, "
                                 f"stdout={result.stdout!r}, stderr={result.stderr!r}") from exc
        assert response.get("ok") is ok and (result.returncode == 0) is ok, (args, response, result.stderr)
        return response

    try:
        deadline = time.monotonic() + 20
        while True:
            try:
                call("session", "list")
                break
            except (AssertionError, OSError):
                if daemon.poll() is not None or time.monotonic() >= deadline:
                    raise
                time.sleep(0.1)

        def config_file(name, budget=None):
            config = json.loads(json.dumps(base))
            if budget is None:
                config.pop("contact_solver", None)
            else:
                config["contact_solver"] = {"velocity_iteration_budget": budget}
            path = RUN / f"{name}.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            return path

        explicit_config = config_file("explicit", 160)
        legacy_config = config_file("legacy")
        explicit = call("session", "create", "--config", explicit_config)
        legacy = call("session", "create", "--config", legacy_config)
        assert explicit["ok"] and legacy["ok"], (explicit, legacy)
        explicit_id, legacy_id = explicit["session_id"], legacy["session_id"]
        assert explicit_id != legacy_id

        saved = call("checkpoint", "save", "--id", explicit_id, "--revision", explicit["revision"],
                     "--name", "contact-budget-160")
        assert saved["ok"] and saved["tick"] == "0", saved
        artifact = saved["data"]["artifact"]
        restored = call("checkpoint", "restore", "--checkpoint", artifact)
        assert restored["ok"] and restored["session_id"] != explicit_id, restored
        assert restored["tick"] == "0", restored

        # Restore returns identity/lifecycle; re-save the restored world to observe its config.
        def recaptured_config(session, name):
            clone = call("checkpoint", "save", "--id", session["session_id"], "--revision",
                         session["revision"], "--name", name)
            return clone["data"]["manifest"]["config"]

        restored_config = recaptured_config(restored, "contact-budget-160-restored")
        assert restored_config == saved["data"]["manifest"]["config"]
        assert restored_config["contact_solver"]["velocity_iteration_budget"] == 160, restored

        # Legacy omission remains compatible and resolves to documented default 64.
        legacy_saved = call("checkpoint", "save", "--id", legacy_id, "--revision", legacy["revision"],
                            "--name", "contact-budget-legacy")
        legacy_restored = call("checkpoint", "restore", "--checkpoint", legacy_saved["data"]["artifact"])
        def metrics(session_id):
            data = call("session", "metrics", "--id", session_id)["data"]
            covered = data["covered_persistent_gpu_allocations"]
            assert covered["scope"] == "daemon_all_worlds_persistent_backing_subset", covered
            assert covered["classification"] == "logical_cuda_allocation_bytes_not_residency", covered
            names = ("particle_data_bytes", "entity_metadata_bytes", "tracer_backing_bytes",
                     "clock_bytes", "world_scratch_bytes")
            assert all(type(covered[name]) is int and covered[name] >= 0 for name in names), covered
            assert "engine_active_allocated_bytes" not in covered
            assert "total" not in covered
            assert data["measurement_scope"]["engine_active_allocated_bytes"]["value"] is None
            return covered

        def scratch_metrics():
            tracked = call("session", "metrics", "--id", explicit_id)["data"]["tracked_gpu_allocations"]
            assert tracked["scope"] == "daemon_world_persistent_scratch_only"
            return tracked

        assert scratch_metrics()["active_allocated_bytes"] == 256
        assert scratch_metrics()["allocation_count"] == 4
        all_four = metrics(explicit_id)
        for world in (legacy, restored, legacy_restored):
            assert metrics(world["session_id"]) == all_four
        assert all_four["world_scratch_bytes"] == 256
        legacy_config_data = recaptured_config(legacy_restored, "contact-budget-legacy-restored")
        assert legacy_config_data == legacy_saved["data"]["manifest"]["config"]
        assert "contact_solver" not in legacy_config_data
        solver = legacy_config_data.get("contact_solver", {})
        assert solver.get("velocity_iteration_budget", 64) == 64, legacy_restored

        # Invalid values rejected at create; neither may publish a daemon session.
        for invalid_budget in (0, 257):
            invalid_path = config_file(f"invalid-{invalid_budget}", invalid_budget)
            before = call("session", "list")["data"]["sessions"]
            result = subprocess.run([str(EXE), "session", "create", "--config", str(invalid_path),
                                     "--connect", address, "--json"], cwd=ROOT, env=env,
                                    capture_output=True, timeout=30)
            assert result.returncode != 0, (invalid_budget, result.stdout, result.stderr)
            after = call("session", "list")["data"]["sessions"]
            assert after == before, (invalid_budget, before, after)
        previous = all_four
        for session in (restored, legacy_restored, legacy):
            call("session", "close", "--id", session["session_id"], "--revision", session["revision"])
            current = metrics(explicit_id)
            for name, value in current.items():
                if type(value) is int:
                    assert 0 < value < previous[name], (name, value, previous[name])
            assert previous["world_scratch_bytes"] - current["world_scratch_bytes"] == 64
            assert previous["clock_bytes"] - current["clock_bytes"] == 8
            previous = current
        assert previous["world_scratch_bytes"] == 64 and previous["clock_bytes"] == 8
        print("PASS: daemon-wide persistent coverage agrees across sessions and decreases at every close")
        final = scratch_metrics()
        assert (final["active_allocated_bytes"], final["peak_allocated_bytes"], final["allocation_count"]) == (64, 256, 1), final
        print("PASS: daemon tracked scratch grew to 256 bytes across four worlds and fell to 64 after closing three")
        print("PASS: authenticated checkpoint preserved budget=160; legacy config restored with default=64; invalid budgets published no sessions")
    finally:
        daemon.terminate()
        daemon.wait(timeout=10)


if __name__ == "__main__":
    main()
