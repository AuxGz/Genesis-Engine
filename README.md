# GENESIS — Phase 1 planning kit

**Public development snapshot (Phase 1, in progress).** Project code is licensed under GPL-3.0-only; see [LICENSE](LICENSE). Third-party dependencies retain their own licenses. Local experiment logs and screenshots are not part of this snapshot. It is not a production release.

**Define the laws. Let life emerge.**

This repository starts as an agent-first design handoff for a GPU-native artificial-life engine, not a working simulation. Phase 1 builds the physical substrate and headless control plane.

Windows build verified with the native `stable-x86_64-pc-windows-gnullvm` Rust host and LLVM-MinGW `clang` on PATH. Run `cargo +stable-x86_64-pc-windows-gnullvm build --locked`, then `target/debug/genesis.exe doctor --json`. Bundled PTX does not require nvcc. Run the explicit GPU test with `cargo +stable-x86_64-pc-windows-gnullvm test -p genesis-engine -- --ignored`.

Start with [AGENTS.md](AGENTS.md). Current scope: [PHASE_1.md](docs/PHASE_1.md). Current evidence and blockers: [STATUS.md](docs/STATUS.md). Architecture target and staged migration: [ARCHITECTURE.md](docs/ARCHITECTURE.md), [MIGRATION_PLAN.md](docs/MIGRATION_PLAN.md), [LANGUAGE_STRATEGY.md](docs/LANGUAGE_STRATEGY.md).

The [aquatic fixture](experiments/phase1-aquatic.json) is a proposed config, not a currently accepted executable schema. For its uniform tracer, D dt/h² = 0.0001, below the 3D explicit bound of 1/6; this does not validate the implementation or mechanics.

## Local daemon CLI

```text
genesis serve [--listen 127.0.0.1:8765]
genesis session create --config FILE [--connect 127.0.0.1:8765] --json
genesis session list [--limit N] [--cursor TOKEN] [--connect 127.0.0.1:8765] --json
genesis session step --id ID --revision N --ticks N [--max-wall-ms N] [--connect 127.0.0.1:8765] --json
genesis session run --id ID --revision N --ticks N [--max-wall-ms N] [--connect 127.0.0.1:8765] --json
genesis session pause|status|metrics|validate|close --id ID [--revision N] [--connect 127.0.0.1:8765] --json
```

Daemon commands reject unknown, duplicate, valueless, and command-incompatible options. Use positive integer revisions. `--run-root` is unsupported. Add `--json` for one JSON response on syntax errors.
