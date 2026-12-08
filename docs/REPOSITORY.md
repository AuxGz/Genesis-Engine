# Repository layout and documentation policy

The ZIP contains the planning documents and example configs only. The following is the intended implementation layout, not a claim that these source directories or binaries already exist.

```text
genesis/
├── AGENTS.md                       # root agent rules, reading order
├── README.md                       # human/agent quick start, scope, commands
├── Cargo.toml                      # small Rust workspace
├── Cargo.lock                      # pinned resolved dependencies
├── .cargo/                         # only verified platform-specific flags
├── crates/
│   ├── genesis-core/               # IDs, config, units, DTOs, clock, errors
│   ├── genesis-engine/             # CUDA backend, arenas, scheduler, world, persistence
│   ├── genesis-cli/                # genesis binary: CLI, daemon, batch mode
│   └── genesis-mcp/                # thin MCP bridge/library; no simulation math
├── kernels/
│   ├── common/                     # ABI, RNG, packing, numerical helpers
│   ├── spatial/                    # sorting, spatial bins, neighbor queries
│   ├── physics/                    # gravity, buoyancy, drag, contacts
│   └── fields/                     # conservative scalar transport, reductions
├── experiments/
│   └── phase1-aquatic.json         # planned config fixture, versioned
├── tests/                          # CPU oracles, GPU integration, API and fixtures
├── benchmarks/                     # workload configs, runner and schemas
├── spikes/interop/                 # isolated CUDA–Vulkan proof of concept
├── docs/
│   ├── PROJECT.md                  # entire project context
│   ├── WORLD_LAWS.md               # scientific rules and future biology
│   ├── PHASE_1.md                  # current scope and acceptance gates
│   ├── AGENT_API.md                # CLI/MCP contracts
│   ├── REPOSITORY.md               # this document
│   ├── REFERENCES.md               # source links and their relevance
│   ├── STATUS.md                   # current work, blockers, evidence
│   └── adr/                        # numbered architecture decisions
├── renderer/                       # later: native wgpu/Vulkan
├── desktop/                        # later: Tauri, Svelte/TS, Tailwind
└── runs/                           # gitignored experiment outputs/checkpoints
```

Only create actual implementation modules as needed. Future chemistry, biology, genetics, development, neural and ecology modules live inside genesis-engine until a reason to split exists. No dozen empty crates. Keep Tauri out of the headless dependency graph. MCP adapters should be optional build features or separate crate; make a single convenient `genesis` executable entry point if practical.

## Agent roles and ownership
| Role | Owns | Initial responsibility |
|---|---|---|
| Integration lead | core contracts, Cargo workspace, ADRs | M0, API/units/IDs decisions and integration |
| GPU/runtime agent | CUDA, memory, RNG, scheduler | M0–M2 |
| Physics agent | spatial/physics kernels | M3 after layout contract |
| Field agent | transport/field kernels | M4 after field ABI |
| Agent tooling agent | CLI, daemon, MCP, schemas | M1/M5 after typed core contracts |
| Verification agent | tests, benchmarks, evidence | Independent mathematical oracles and M7 |
| Interop agent | spikes/interop | M6 isolated, does not block headless |

One agent can fill several roles; do not assume parallel compute is free. Use separate worktrees for independent code, integration lead merges; one agent at a time runs expensive GPU tests. Agree public API and data layouts first. Report contradictions in STATUS rather than silently changing a contract.

## What to record
- ADR: decision, alternatives, evidence, trade-offs, status and impact. First ADRs: backend/toolchain; unit scaling and ticks; daemon transport; GPU layout; precision policy; interop choice.
- STATUS: milestone, owner, state (NOT_STARTED/IN_PROGRESS/PASS/FAIL/BLOCKED), commit, commands and evidence, next action. Never equate a file's presence with a passing gate.
- Benchmark results: machine-readable JSON plus exact scenario/seed/version/commit, hardware, driver, power/display context, warmup, repeats, raw measurements, validation status.
- Run manifests: config hash, initial state, seed, tick range, intervention log, checksum, result and reason for stopping.
- CI: CPU format/lint/unit tests may run without CUDA; GPU acceptance needs actual target GPU. Keep skipped GPU tests visible. No cloud GPU prerequisite for local runtime.

## Storage and secrets
Gitignore `target/`, local CUDA caches, `runs/`, generated benchmarks unless deliberately curated, local credentials, `.env` and generated UI build output. Keep small test fixtures and reference data in Git. Checkpoint limits based on actual free disk; use atomic writes and retention policies that never delete user data without permission. No credentials in example configs, logs or model output. No external services required for local simulation.
