#!/usr/bin/env python3
"""Run the existing Rust/CUDA packed pilot without changing its workload.

The example has fixed workload and seed: 8,388,609 deterministic nibble values,
2 warmups and 7 CUDA-event samples per variant in alternating order. This
wrapper deliberately takes no count/seed overrides; changing either workload
would invalidate comparison with the archived pilot. Timing covers GPU kernel
execution only, not allocation, transfers, compilation or simulation ticks.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "crates" / "genesis-engine" / "examples" / "packed_pilot.rs"
ARCHIVE = ROOT / "benchmarks" / "packed-pilot-ada.json"
EXPECTED_ELEMENTS = 8 * 1024 * 1024 + 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-run", action="store_true", help="print exact Cargo command")
    parser.add_argument("--toolchain", help="rustup selector, e.g. stable-x86_64-pc-windows-gnullvm")
    args = parser.parse_args()
    if not EXAMPLE.is_file():
        parser.error(f"existing packed pilot missing: {EXAMPLE}")
    command = ["cargo"]
    if args.toolchain:
        command.append("+" + args.toolchain)
    command += ["run", "--locked", "--offline", "-j1", "--release", "-p", "genesis-engine", "--example", "packed_pilot"]
    env = os.environ.copy()
    temp = ROOT / ".genesis-local" / "tmp"
    temp.mkdir(parents=True, exist_ok=True)
    env["TMPDIR"] = str(temp)
    env["TEMP"] = str(temp)
    env["TMP"] = str(temp)
    if args.no_run:
        print(json.dumps({"command": command, "cwd": str(ROOT), "elements": EXPECTED_ELEMENTS,
                          "seed": "fixed deterministic formula in existing example; no seed parameter",
                          "timing_scope": "CUDA events around kernel only; excludes transfers, allocation, compilation and simulation ticks"}))
        return 0

    proc = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True)
    if proc.returncode:
        sys.stderr.write(proc.stdout)
        sys.stderr.write(proc.stderr)
        return proc.returncode
    records = []
    for line in proc.stdout.splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict) and "scenario" in item:
            records.append(item)
    if len(records) != 1:
        parser.error(f"expected one pilot JSON record, found {len(records)}; stdout follows:\n{proc.stdout}")
    result = records[0]
    if result.get("elements") != EXPECTED_ELEMENTS or result.get("exact_output") is not True:
        parser.error(f"pilot output failed workload/output acceptance: {result}")
    print(json.dumps({"pilot": result, "command": command, "archive": str(ARCHIVE.relative_to(ROOT)),
                      "timing_scope": "CUDA events around kernel only; excludes transfers, allocation, compilation and simulation ticks",
                      "comparison_note": "fixed workload/seed as source; archive values not asserted because GPU/model may differ"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
