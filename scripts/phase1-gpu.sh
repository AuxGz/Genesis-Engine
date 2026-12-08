#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# This lane is opt-in and must run on a CUDA-capable target host. Never skip tests.
command -v nvidia-smi >/dev/null || { echo "ERROR: nvidia-smi missing; GPU lane requires target CUDA host" >&2; exit 2; }
nvidia-smi
cargo +stable-x86_64-pc-windows-gnullvm test --locked -j1 --workspace -- --include-ignored --test-threads=1

for test in \
  tests/contact_impulse_nvrtc.py \
  tests/contact_jacobi_nvrtc.py \
  tests/contact_partner_nvrtc.py \
  tests/contact_velocity_gather_nvrtc.py \
  tests/stokes_coefficients_nvrtc.py; do
  echo "=== $test ==="
  "${PHASE1_NVRTC_PYTHON:-python}" -B "$test"
done
