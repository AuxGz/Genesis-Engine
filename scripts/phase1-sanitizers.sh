#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
command -v compute-sanitizer >/dev/null || { echo "ERROR: compute-sanitizer missing; install NVIDIA Compute Sanitizer on target host" >&2; exit 2; }

# Sanitizer tools need an executable CUDA test harness; pass its command as arguments.
# Example: scripts/phase1-sanitizers.sh ./target/release/cuda_fixture
if (($# == 0)); then
  echo "usage: $0 <CUDA-test-command> [args...]" >&2
  echo "Run separately: memcheck, initcheck, synccheck, racecheck (no benchmark under sanitizer)." >&2
  exit 2
fi
failed=0
for tool in memcheck initcheck synccheck racecheck; do
  echo "=== compute-sanitizer --tool $tool ==="
  compute-sanitizer --tool "$tool" --error-exitcode 1 "$@" || failed=1
done
exit "$failed"
