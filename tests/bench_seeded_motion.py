"""Sequential CLI wall-time pilot. Emits JSON Lines, including failures."""
import argparse
import json
import os
import pathlib
import socket
import statistics
import subprocess
import tempfile
import time

root = pathlib.Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--profile", choices=("debug", "release"), required=True)
parser.add_argument("--ticks", type=int, default=3)
args = parser.parse_args()
if not 2 <= args.ticks <= 10:
    parser.error("ticks must be 2..10 for this pilot")
exe = root / "target" / args.profile / "genesis.exe"
config = json.loads((root / "experiments/phase1-aquatic.json").read_text(encoding="utf-8"))

def emit(value):
    print(json.dumps(value, sort_keys=True), flush=True)

emit({"kind": "method", "source_commit": os.environ.get("GENESIS_BENCH_COMMIT"),
      "profile": args.profile, "binary": str(exe.relative_to(root)), "config": config,
      "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True).strip(),
      "metric": "cli_step_wall_seconds", "source": "time.perf_counter", "classification": "measured",
      "scope": "CLI process start to response, includes daemon work and IPC; excludes create and one warmup tick",
      "sample_count_per_population": 3, "ticks_per_sample": args.ticks,
      "unavailable": {"gpu_pipeline_seconds": None, "engine_total_allocated_bytes": None},
      "unavailable_reason": "No verified end-to-end GPU timing or complete engine allocation tracker in this pilot"})
with tempfile.TemporaryDirectory() as home:
    env = dict(os.environ, LOCALAPPDATA=home)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        addr = f"127.0.0.1:{sock.getsockname()[1]}"
    daemon = subprocess.Popen([exe, "serve", "--listen", addr], env=env, stdout=subprocess.DEVNULL)
    def call(*job):
        start = time.perf_counter()
        r = subprocess.run([exe,*job,"--connect",addr,"--json"], env=env, capture_output=True, timeout=30)
        seconds = time.perf_counter()-start
        obj = json.loads(r.stdout)
        if r.returncode or not obj["ok"]:
            raise RuntimeError(obj.get("error", {}).get("message", "command failed"))
        return obj, seconds
    try:
        deadline = time.monotonic()+25
        while True:
            try:
                call("session","list")
                break
            except (RuntimeError, json.JSONDecodeError):
                if daemon.poll() is not None or time.monotonic()>deadline:
                    raise
                time.sleep(0.1)
        failed = False
        for population in (1000,10000,100000):
            config["particles"]["count"] = population
            fixture = pathlib.Path(home)/f"population-{population}.json"
            fixture.write_text(json.dumps(config), encoding="utf-8")
            samples=[]
            for rep in range(1,4):
                sid, revision, stage = None, None, "create"
                try:
                    created, create_seconds = call("session","create","--seeded","--particle-motion","stokes_position_contacts","--config",str(fixture))
                    sid, revision = created["session_id"], str(created["revision"])
                    stage = "warmup"
                    warm, _ = call("session","step","--id",sid,"--revision",revision,"--ticks","1")
                    revision = str(warm["revision"])
                    assert warm["tick"] == "1"
                    stage = "measured_step"
                    stepped, seconds = call("session","step","--id",sid,"--revision",revision,"--ticks",str(args.ticks))
                    revision = str(stepped["revision"])
                    assert stepped["tick"] == str(1+args.ticks)
                    assert stepped["data"]["committed_ticks"] == str(args.ticks)
                    assert stepped["data"]["field_due_this_call"] == args.ticks
                    stage = "validate"
                    metrics, _ = call("session","metrics","--id",sid)
                    field, _ = call("field","summary","--field","tracer","--id",sid)
                    tracer = field["data"]
                    assert metrics["data"]["active_particles"] == population
                    assert tracer["negative_count"] == tracer["nonfinite_count"] == 0
                    assert abs(tracer["total_mol"]-1e-12) <= 1e-17
                    samples.append(seconds)
                    emit({"kind":"sample","active_particles":population,"sample":rep,"wall_seconds":seconds,
                          "create_wall_seconds":create_seconds,"completed_ticks":args.ticks,"tracer_mol":tracer["total_mol"],
                          "arena_only":metrics["data"]["particle_arena"],"device_memory":{"free_bytes":metrics["data"]["driver_free_bytes"],"total_bytes":metrics["data"]["driver_total_bytes"]}})
                except (RuntimeError, subprocess.TimeoutExpired, AssertionError, json.JSONDecodeError) as ex:
                    emit({"kind":"failure","active_particles":population,"sample":rep,"stage":stage,"error":str(ex) or type(ex).__name__})
                    failed=True
                finally:
                    if sid is not None:
                        try:
                            call("session","close","--id",sid,"--revision",revision)
                        except (RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError) as ex:
                            emit({"kind":"failure","active_particles":population,"sample":rep,"stage":"close","error":str(ex)})
                            raise
            if len(samples)==3:
                emit({"kind":"summary","active_particles":population,"minimum_seconds":min(samples),"median_seconds":statistics.median(samples),"maximum_seconds":max(samples),"median_completed_ticks_per_second":args.ticks/statistics.median(samples)})
        if failed:
            raise SystemExit(1)
    finally:
        daemon.terminate()
        daemon.wait(timeout=10)
