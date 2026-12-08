"""Opt-in sustained CLI timing harness; emits raw JSON Lines, not performance claims."""
import argparse
import hashlib
import json
import os
import pathlib
import socket
import subprocess
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--profile", choices=("debug", "release"), required=True)
parser.add_argument("--ticks", type=int, default=100)
parser.add_argument("--chunk-ticks", type=int, default=100, choices=range(1, 101), metavar="1..100")
parser.add_argument("--population", type=int, choices=(1000, 10000, 100000, 1000000), default=10000)
parser.add_argument("--output", type=pathlib.Path, required=True, help="raw JSONL output path")
parser.add_argument("--build-commit", required=True, help="Git revision used to build the CLI")
args = parser.parse_args()
if not 2 <= args.ticks <= 1000:
    parser.error("ticks must be 2..1000")
exe = ROOT / "target" / args.profile / "genesis.exe"
if not exe.is_file():
    parser.error(f"CLI binary not found: {exe}")
config = json.loads((ROOT / "experiments/phase1-aquatic.json").read_text(encoding="utf-8"))
config["particles"]["count"] = args.population
git = os.environ.get("GENESIS_BENCH_GIT", "git")
source_commit = subprocess.check_output([git, "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
if args.build_commit != source_commit:
    parser.error("--build-commit must match the full commit of the benchmark worktree")

def emit(stream, value):
    stream.write(json.dumps(value, sort_keys=True) + "\n")
    stream.flush()

args.output.parent.mkdir(parents=True, exist_ok=True)
temp_root = ROOT / ".genesis-local" / "tmp"
temp_root.mkdir(parents=True, exist_ok=True)
with args.output.open("x", encoding="utf-8") as out, tempfile.TemporaryDirectory(dir=temp_root) as home:
    env = dict(os.environ, LOCALAPPDATA=home, TMP=home, TEMP=home, TMPDIR=home)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        addr = f"127.0.0.1:{sock.getsockname()[1]}"
    daemon = subprocess.Popen([str(exe), "serve", "--listen", addr], env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    def call(*job):
        start = time.perf_counter_ns()
        result = subprocess.run([str(exe), *job, "--connect", addr, "--json"],
                                env=env, capture_output=True, timeout=180)
        cli_ns = time.perf_counter_ns() - start
        obj = json.loads(result.stdout)
        if result.returncode or not obj.get("ok"):
            raise RuntimeError((job, result.returncode, obj, result.stderr.decode(errors="replace")))
        return obj, cli_ns

    emit(out, {"kind": "method", "profile": args.profile, "binary": str(exe.relative_to(ROOT)),
               "build_commit": args.build_commit, "source_commit": source_commit,
               "binary_sha256": hashlib.sha256(exe.read_bytes()).hexdigest(),
               "config_sha256": hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
               "config": config, "population": args.population,
               "requested_ticks": args.ticks, "warmup_ticks": 1, "chunk_limit": args.chunk_ticks,
               "harness_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
               "chunking": "sequential session steps; each response verified; raw per-chunk times retained",
               "clocks": {"daemon_dispatch_wall_ns": "verified response field; daemon dispatch duration",
                          "cli_wall_ns": "time.perf_counter_ns around subprocess; launch through response"},
               "tracer": "recorded from field summary after measured batch",
               "unavailable": {"actual_contact_timing": None, "gpu_pipeline_timing": None},
               "classification": "measurement harness; no performance claims"})
    sid = revision = None
    try:
        deadline = time.monotonic() + 30
        while True:
            try:
                call("session", "list")
                break
            except (RuntimeError, json.JSONDecodeError):
                if daemon.poll() is not None or time.monotonic() > deadline:
                    raise
                time.sleep(0.1)
        with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", dir=home, delete=False) as cfg:
            json.dump(config, cfg)
            config_path = cfg.name
        try:
            created, create_ns = call("session", "create", "--seeded", "--particle-motion",
                                      "stokes_position_contacts", "--config", config_path)
        finally:
            pathlib.Path(config_path).unlink(missing_ok=True)
        sid, revision = created["session_id"], str(created["revision"])
        warm, _ = call("session", "step", "--id", sid, "--revision", revision, "--ticks", "1")
        revision = str(warm["revision"])
        if warm["tick"] != "1" or warm["data"]["committed_ticks"] != "1":
            raise AssertionError(warm)
        chunks = []
        remaining = args.ticks
        stepped = None
        while remaining:
            count = min(args.chunk_ticks, remaining)
            try:
                stepped, chunk_cli_ns = call("session", "step", "--id", sid, "--revision", revision,
                                             "--ticks", str(count))
            except (RuntimeError, json.JSONDecodeError, subprocess.TimeoutExpired) as error:
                emit(out, {"kind": "failure", "last_confirmed_tick": 1 + args.ticks - remaining,
                           "unconfirmed_chunk_ticks": count, "error": str(error), "status": "not_a_sample"})
                raise
            revision = str(stepped["revision"])
            data = stepped["data"]
            daemon_ns = data["daemon_dispatch_wall_ns"]
            if not isinstance(daemon_ns, str) or not daemon_ns.isascii() or not daemon_ns.isdecimal() or int(daemon_ns) <= 0:
                raise AssertionError({"invalid_daemon_dispatch_wall_ns": daemon_ns})
            if (data["committed_ticks"] != str(count) or data["field_due_this_call"] != count
                    or int(stepped["tick"]) != 1 + args.ticks - remaining + count
                    or int(daemon_ns) > chunk_cli_ns):
                raise AssertionError({"requested_chunk": count, "step": stepped})
            chunks.append({"requested_ticks": count, "committed_ticks": int(data["committed_ticks"]),
                           "tick_after": int(stepped["tick"]), "daemon_dispatch_wall_ns": int(daemon_ns),
                           "cli_wall_ns": chunk_cli_ns})
            remaining -= count
        if sum(c["committed_ticks"] for c in chunks) != args.ticks or int(stepped["tick"]) != 1 + args.ticks:
            raise AssertionError({"requested_ticks": args.ticks, "chunks": chunks, "final": stepped})
        cli_ns = sum(c["cli_wall_ns"] for c in chunks)
        daemon_ns = sum(c["daemon_dispatch_wall_ns"] for c in chunks)
        committed = str(args.ticks)
        metrics, _ = call("session", "metrics", "--id", sid)
        field, _ = call("field", "summary", "--field", "tracer", "--id", sid)
        tracer = field["data"]
        if metrics["data"]["active_particles"] != args.population:
            raise AssertionError(metrics)
        if tracer["negative_count"] or tracer["nonfinite_count"] or abs(tracer["total_mol"] - 1e-12) > 1e-17:
            raise AssertionError(tracer)
        emit(out, {"kind": "sample", "population": args.population, "requested_ticks": args.ticks,
                   "committed_ticks": int(committed), "tick_after": int(stepped["tick"]),
                   "daemon_dispatch_wall_ns": int(daemon_ns), "cli_wall_ns": cli_ns,
                   "tracer": {"total_mol": tracer["total_mol"], "negative_count": tracer["negative_count"],
                              "nonfinite_count": tracer["nonfinite_count"]},
                   "create_cli_wall_ns": create_ns, "chunks": chunks, "status": "verified"})
    finally:
        if sid is not None:
            try:
                call("session", "close", "--id", sid, "--revision", revision)
            except Exception as exc:
                emit(out, {"kind": "cleanup_failure", "error": str(exc)})
        daemon.terminate()
        daemon.wait(timeout=10)
