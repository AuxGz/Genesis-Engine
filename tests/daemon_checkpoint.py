"""RED acceptance contract for public checkpoint CLI; requires future checkpoint route.

Run after building target/debug/genesis.exe on CUDA-capable Windows. This test
intentionally targets the AGENT_API public CLI, not core codecs or daemon internals.

Proposed public DTOs (shared by CLI/MCP, schema_version=1):
- CheckpointSaveRequest { session_id: SessionId, name: CheckpointName }
- CheckpointSaveResponse { artifact: RelativeCheckpointPath, tick: u64,
  manifest: CheckpointManifestSummary, checksum: Sha256Hex }
- CheckpointRestoreRequest { checkpoint: RelativeCheckpointPath }
- CheckpointRestoreResponse { session_id: SessionId, revision: u64, tick: u64,
  config: ValidatedConfig, checksum: Sha256Hex }

`manifest` summary should expose format_version, schema_version, seed,
config_hash, generator_version, tick, and logical section names/counts. These
are proposal names pending public Rust DTO confirmation; checkpoint save uses
`--id/--name`, restore uses `--checkpoint`, both JSON CLI routes as documented
in docs/AGENT_API.md. Save/restore must return standard envelope and preserve
source; restore creates a distinct session. Invalid relative path must return
nonzero JSON error without publishing a session.
"""
import json, os, pathlib, socket, subprocess, tempfile, time

exe = pathlib.Path("target/debug/genesis.exe").resolve()
with tempfile.TemporaryDirectory() as home:
    env = dict(os.environ, LOCALAPPDATA=home)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        addr = f"127.0.0.1:{sock.getsockname()[1]}"
    daemon = subprocess.Popen([exe, "serve", "--listen", addr], env=env, stdout=subprocess.DEVNULL)

    def call(*args, ok=True):
        result = subprocess.run([exe, *args, "--connect", addr, "--json"], env=env,
                                capture_output=True, timeout=30)
        try:
            response = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise AssertionError(
                f"public CLI returned no JSON for {args}; checkpoint route may be unavailable; "
                f"exit={result.returncode}, stdout={result.stdout!r}, stderr={result.stderr!r}"
            ) from exc
        assert response["ok"] is ok, (args, response, result.stderr)
        assert (result.returncode == 0) is ok
        return response

    try:
        until = time.monotonic() + 20
        while True:
            try:
                call("session", "list")
                break
            except (AssertionError, OSError):
                if daemon.poll() is not None or time.monotonic() > until:
                    raise
                time.sleep(.1)

        created = call("session", "create", "--config", "experiments/phase1-aquatic.json")
        source_id = created["session_id"]
        source = ["--id", source_id]
        particle = {"position_m": [0.0007, 0.0008, 0.0008], "velocity_m_s": [0, 0, 0], "radius_m": 5e-6, "mass_kg": 1e-12}
        fixture_path = pathlib.Path(home) / f"checkpoint-particles-{os.getpid()}.json"
        fixture_path.write_text(json.dumps(particle), encoding="utf-8")
        spawned = call("particle", "spawn", *source, "--revision", str(created["revision"]), "--fixture", str(fixture_path))
        first_id = spawned["data"]["entity_id"]
        particle["position_m"] = [0.0009, 0.0008, 0.0008]
        fixture_path.write_text(json.dumps(particle), encoding="utf-8")
        spawned = call("particle", "spawn", *source, "--revision", str(spawned["revision"]), "--fixture", str(fixture_path))
        ids = [first_id, spawned["data"]["entity_id"]]
        assert len(set(ids)) == 2, spawned
        stepped = call("session", "step", *source, "--revision", str(spawned["revision"]), "--ticks", "2")
        assert stepped["tick"] == "2", stepped
        source_revision = stepped["revision"]
        source_tracer = call("field", "summary", *source, "--field", "tracer")

        # Route absence fails with an explicit assertion, never a raw JSONDecodeError.
        saved = call("checkpoint", "save", "--id", source_id, "--revision", str(source_revision),
                     "--name", "c04-public-oracle")
        assert saved["tick"] == "2", saved
        artifact = saved["data"]["artifact"]
        assert isinstance(artifact, str) and artifact and not pathlib.PurePath(artifact).is_absolute(), saved
        assert saved["data"]["manifest"]["tick"] == "2"

        # Existing checkpoint name must not replace previously published bytes.
        artifact_path = pathlib.Path(home) / f"Genesis-Local-{addr.rsplit(':', 1)[1]}" / "checkpoints" / artifact
        original_bytes = artifact_path.read_bytes()
        import hashlib
        assert saved["data"]["sha256"] == hashlib.sha256(original_bytes).hexdigest()
        collision = subprocess.run(
            [exe, "checkpoint", "save", "--id", source_id, "--revision", str(source_revision),
             "--name", "c04-public-oracle", "--connect", addr, "--json"],
            env=env, capture_output=True, timeout=30,
        )
        assert collision.returncode != 0, (collision.stdout, collision.stderr)
        assert json.loads(collision.stdout)["error"]["code"] == "CONFLICT"
        assert artifact_path.read_bytes() == original_bytes

        # Invalid names fail before transport; malformed paths must never publish a session.
        invalid_name = subprocess.run(
            [exe, "checkpoint", "save", "--id", source_id, "--revision", str(source_revision),
             "--name", "../escape", "--connect", addr, "--json"],
            env=env, capture_output=True, timeout=30,
        )
        assert invalid_name.returncode != 0, (invalid_name.stdout, invalid_name.stderr)
        sessions_before = call("session", "list")
        invalid_restore = subprocess.run(
            [exe, "checkpoint", "restore", "--checkpoint", "../escape", "--connect", addr, "--json"],
            env=env, capture_output=True, timeout=30,
        )
        assert invalid_restore.returncode != 0, (invalid_restore.stdout, invalid_restore.stderr)
        sessions_after = call("session", "list")
        assert sessions_after["data"] == sessions_before["data"], (sessions_before, sessions_after)

        # Corrupt checkpoint payload; restore must reject it without publishing a session.
        checkpoint_bytes = artifact_path.read_bytes()
        assert checkpoint_bytes, "checkpoint artifact unexpectedly empty"
        artifact_path.write_bytes(checkpoint_bytes[:-1] + bytes([checkpoint_bytes[-1] ^ 1]))
        sessions_before_corrupt_restore = call("session", "list")
        corrupt_restore = subprocess.run(
            [exe, "checkpoint", "restore", "--checkpoint", artifact, "--connect", addr, "--json"],
            env=env, capture_output=True, timeout=30,
        )
        assert corrupt_restore.returncode != 0, (corrupt_restore.stdout, corrupt_restore.stderr)
        assert json.loads(corrupt_restore.stdout)["error"]["code"] == "CHECKPOINT_ERROR"
        sessions_after_corrupt_restore = call("session", "list")
        assert sessions_after_corrupt_restore["data"] == sessions_before_corrupt_restore["data"], (
            sessions_before_corrupt_restore, sessions_after_corrupt_restore
        )
        artifact_path.write_bytes(checkpoint_bytes)

        restored = call("checkpoint", "restore", "--checkpoint", artifact)
        restored_id = restored["session_id"]
        assert restored_id != source_id and restored["tick"] == "2", restored
        restored_args = ["--id", restored_id]
        restored_tracer = call("field", "summary", *restored_args, "--field", "tracer")
        assert restored_tracer["data"] == source_tracer["data"], (source_tracer, restored_tracer)
        for entity_id in ids:
            before = call("particle", "inspect", *source, "--entity-id", str(entity_id))
            after = call("particle", "inspect", *restored_args, "--entity-id", str(entity_id))
            assert before["data"] == after["data"], (before, after)

        # Compare continuation against uninterrupted source, using each current revision.
        source_next = call("session", "step", *source, "--revision", str(source_revision), "--ticks", "2")
        restored_next = call("session", "step", *restored_args, "--revision", str(restored["revision"]), "--ticks", "2")
        assert source_next["tick"] == restored_next["tick"] == "4", (source_next, restored_next)
        assert source_next["revision"] == source_revision + 1, source_next
        assert restored_next["revision"] == restored["revision"] + 1, restored_next
        for entity_id in ids:
            source_particle = call("particle", "inspect", *source, "--entity-id", str(entity_id))
            restored_particle = call("particle", "inspect", *restored_args, "--entity-id", str(entity_id))
            assert source_particle["data"] == restored_particle["data"], (source_particle, restored_particle)
        assert call("session", "close", *source, "--revision", str(source_next["revision"]))["ok"]
        assert call("session", "close", *restored_args, "--revision", str(restored_next["revision"]))["ok"]
        daemon.terminate()
        daemon.wait(timeout=10)
        daemon = subprocess.Popen([exe, "serve", "--listen", addr], env=env, stdout=subprocess.DEVNULL)
        for _ in range(80):
            try:
                listed = call("session", "list")
                break
            except AssertionError:
                assert daemon.poll() is None, "restarted daemon exited"
                time.sleep(.1)
        else:
            raise AssertionError("restarted daemon did not answer")
        assert listed["data"]["sessions"] == []
        recovered = call("checkpoint", "restore", "--checkpoint", artifact)
        assert recovered["tick"] == "2" and recovered["revision"] == source_revision
        print("PASS: checkpoint collision/corruption, entity IDs, tracer, continuation, and restore after daemon restart")
    finally:
        daemon.terminate()
        daemon.wait(timeout=10)
