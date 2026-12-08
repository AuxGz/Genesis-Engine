"""Run serialized interleaved A/B using existing release worktree binaries."""
import argparse
import hashlib
import json
import pathlib
import subprocess
import sys
import os
import statistics

ROOT = pathlib.Path(__file__).resolve().parents[1]
REVISIONS = ("7229c76", "74e2de4")
HARNESS = ROOT / "tests" / "bench_sustained.py"
CONFIG = ROOT / "experiments" / "phase1-aquatic.json"

def canonical_config(path):
    return json.dumps(json.loads(path.read_text(encoding="utf-8")), sort_keys=True, separators=(",", ":")).encode()

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--binary-a", type=pathlib.Path, required=True, help="existing release genesis.exe for 7229c76")
parser.add_argument("--binary-b", type=pathlib.Path, required=True, help="existing release genesis.exe for 74e2de4")
parser.add_argument("--repeats", type=int, default=4, help="fresh paired repeats; build order alternates in manifest")
parser.add_argument("--output-dir", type=pathlib.Path, required=True)
args = parser.parse_args()
if args.repeats < 2:
    parser.error("--repeats must be at least 2")
bins = [p.resolve(strict=True) for p in (args.binary_a, args.binary_b)]
for path in bins:
    if not path.is_file():
        parser.error(f"not a binary file: {path}")
git_exe = os.environ.get("GENESIS_BENCH_GIT", "git")
git = [git_exe, "-C", str(ROOT)]
full = [subprocess.check_output(git + ["rev-parse", f"{rev}^{{commit}}"], text=True).strip() for rev in REVISIONS]
roots = [p.parents[2] for p in bins]
for root, rev in zip(roots, full, strict=True):
    assert subprocess.check_output([git_exe, "-C", str(root), "rev-parse", "HEAD"], text=True).strip() == rev
    assert (root / "tests/bench_sustained.py").read_bytes() == HARNESS.read_bytes()
    assert canonical_config(root / "experiments/phase1-aquatic.json") == canonical_config(CONFIG)
directory = args.output_dir.resolve()
directory.mkdir(parents=True, exist_ok=False)
manifest = {"kind": "interleaved_ab", "revisions": full,
            "order": "ABBA, then BAAB alternating per fresh repeat", "ticks": 100,
            "population": 100000, "profile": "release", "runs": [],
            "binaries": [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in bins],
            "harness_sha256": hashlib.sha256(HARNESS.read_bytes()).hexdigest(),
            "canonical_source_config_sha256": hashlib.sha256(canonical_config(CONFIG)).hexdigest(),
            "executed": False}
samples = [[], []]
for repeat in range(args.repeats):
    sequence = [0, 1, 1, 0] if repeat % 2 == 0 else [1, 0, 0, 1]
    for slot, idx in enumerate(sequence):
        path = directory / f"repeat-{repeat+1:02d}-slot-{slot+1}-{REVISIONS[idx]}.jsonl"
        subprocess.run([sys.executable, "-B", str(roots[idx] / "tests/bench_sustained.py"),
                        "--profile", "release", "--population", "100000", "--ticks", "100",
                        "--build-commit", full[idx], "--output", str(path)], cwd=roots[idx], check=True, timeout=90)
        method, sample = map(json.loads, path.read_text().splitlines())
        assert method["binary_sha256"] == manifest["binaries"][idx]["sha256"] and method["build_commit"] == full[idx]
        assert sample["kind"] == "sample" and sample["committed_ticks"] == 100 and sample["status"] == "verified"
        samples[idx].append(sample)
        manifest["runs"].append({"repeat": repeat + 1, "slot": slot + 1,
                                 "revision": full[idx], "binary": str(bins[idx]),
                                 "output": path.name,
                                 "build_order": "AB" if repeat % 2 == 0 else "BA"})
assert all(len(rows) == 2 * args.repeats for rows in samples)
manifest["executed"] = True
manifest["median_ns"] = [{key: statistics.median(x[key] for x in rows)
                          for key in ("daemon_dispatch_wall_ns", "cli_wall_ns")} for rows in samples]
out = directory / "summary.json"
with out.open("x", encoding="utf-8") as stream:
    json.dump(manifest, stream, indent=2, sort_keys=True)
    stream.write("\n")
print(manifest["median_ns"])