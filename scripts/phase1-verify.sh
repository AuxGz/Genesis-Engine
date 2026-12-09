#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

case "${1:-all}" in
  fmt) cargo fmt --all -- --check ;;
  clippy) cargo clippy --workspace --all-targets --locked -- -D warnings ;;
  cpu) cargo test --workspace --all-targets --locked ;;
  go)
    cd "$ROOT/control-plane"
    unformatted=$(gofmt -l .)
    if [[ -n "$unformatted" ]]; then
      printf 'Go files need gofmt:\n%s\n' "$unformatted" >&2
      exit 1
    fi
    go test ./...
    go test -race ./...
    go vet ./...
    ;;
  all)
    cargo fmt --all -- --check
    cargo clippy --workspace --all-targets --locked -- -D warnings
    cargo test --workspace --all-targets --locked
    python tests/phase1_kernel_stage_reference.py
    ;;
  *) echo "usage: $0 [fmt|clippy|cpu|all]" >&2; exit 2 ;;
esac
