# GENESIS — Phase 1 planning kit

**Phase 1 development branch.** Project code is licensed under GPL-3.0-only; see [LICENSE](LICENSE). Third-party dependencies retain their own licenses. This is not a production release.

The Go CLI and MCP server use the Rust daemon as the only authority for simulation state. See the [control-plane command reference](control-plane/README.md) for supported operations. The desktop currently shows bounded snapshots; the offscreen interop test does not verify native rendering in the primary window. See [Phase 1 acceptance](docs/PHASE_1.md), [status](docs/STATUS.md), and the [hybrid acceptance matrix](docs/HYBRID_ACCEPTANCE.md) for remaining gates.

**Define the laws. Let life emerge.**

This repository starts as an agent-first design handoff for a GPU-native artificial-life engine, not a working simulation. Phase 1 builds the physical substrate and headless control plane.

On Windows, with LLVM-MinGW `clang` on `PATH`, run `cargo +stable-x86_64-pc-windows-gnullvm build --locked`, then `target/debug/genesis.exe doctor --json`. Bundled PTX does not require `nvcc`. See [STATUS.md](docs/STATUS.md) for the hardware and versions used in verification.

Start with [AGENTS.md](AGENTS.md). See [WORLD_LAWS.md](docs/WORLD_LAWS.md) for scientific constraints and [AGENT_API.md](docs/AGENT_API.md) for the public API. [ARCHITECTURE.md](docs/ARCHITECTURE.md) and [MIGRATION_PLAN.md](docs/MIGRATION_PLAN.md) describe component ownership and the migration order.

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
