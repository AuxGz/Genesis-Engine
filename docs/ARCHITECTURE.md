# Hybrid architecture (evidence and target)

**Status:** architecture target and migration guide; not a declaration that every layer is production-ready. Baseline: `a96d0802e2e9464f44b771b6fc71e381b2d65c61`. See `STATUS.md` for milestone evidence. Public Actions run `48084648769` fails at `scalar_field.rs` formatting; CUDA is skipped. This documentation does not claim that failure fixed.

## Current facts versus target

Current facts: `genesis-cli` runs the authoritative Rust/CUDA daemon on Windows and uses the credential/checkpoint-I/O crates under `experiments/`. `tests/daemon_checkpoint.py` exercises a public file-backed checkpoint route; it requires independent continuation and failure evidence before closing A22. The desktop has same-session controls and a bounded copied snapshot viewport; the native child/swapchain probe is hidden and uses zero particle instances. `experiments/m6/src/live_arena_draw.rs` is a separate shared-buffer diagnostic, not the desktop path. The P0 Go client under `control-plane/` connects directly through [IPC_PROTOCOL.md](IPC_PROTOCOL.md). `STATUS.md` distinguishes freshly verified behavior from historical records.

Target: Rust owns authoritative simulation state, lifecycle, validation and typed commands. GPU-resident numerical state and CUDA kernels perform simulation work. Go is the target low-frequency agent control plane, not a second world owner. CUDA/Vulkan serve private 3D graphics from actual committed state. GUI/CLI/MCP are clients of one command/query authority. Phase 1 remains the nonliving physical substrate.

## Component inventory

| Component | Evidence/location | Decision | Boundary / migration note |
|---|---|---|---|
| Typed IDs, config, units, errors, commands | `crates/genesis-core` | Preserve; evolve compatibly | Shared contract; no CUDA, UI or Go types leak in. |
| Session/world owner, scheduler, CUDA allocations | `crates/genesis-engine` | Preserve; refactor internally | Rust remains authority; publish only validated committed state. |
| CUDA kernels and generated PTX | `kernels/`, engine build | Preserve/refactor selectively | GPU-hot work; maintain ABI and independent CPU oracle tests. No CPU simulation fallback. |
| CLI and daemon | `crates/genesis-cli` | Preserve; refactor adapters | Route through typed core/engine; daemon owns GPU context/worlds. |
| MCP bridge | `experiments/mcp-bridge`, `experiments/mcp-rust` | Migrate/replace prototype as needed | Thin adapter only; no duplicate simulation logic. |
| IPC/auth | `experiments/ipc-auth`, `crates/genesis-cli/src/transport.rs` | Preserve | Authenticated loopback and local credential policy defined in `IPC_PROTOCOL.md`. |
| Checkpoint format/storage | `tests/daemon_checkpoint.py`, `experiments/checkpoint-io`, ADR 0010 | Preserve and validate | Existing public save/restore and Windows storage under a trusted parent; independent gate review for full A22. |
| Go read-only client | `control-plane` | Expand behind typed allowlist | Direct local List/Status, no engine mutation or MCP in P0. |
| M6 graphics probe and shaders | `experiments/m6` | Preserve experiment, migrate proven pieces | Shared-buffer diagnostic is not native-window presentation. |
| Renderer / desktop | `desktop/renderer`, `desktop/app` | Migrate behind observation contract | Optional, world-first client; no duplicate state. |
| Biology, GRN, neural, ecology | `PROJECT.md`, `WORLD_LAWS.md` | Retire from Phase 1 scope; future only | No placeholder biology or implied support. |
| Obsolete parallel simulation path | Not established by evidence | Retire only if discovered | Do not remove absent code or alter scientific contracts. |

## Dependency graph

```text
CLI ───────────────┐
MCP adapter ────────┼──> daemon/typed command-query boundary ──> genesis-core contracts
Tauri via Rust CLI ─┘                 │                         │
                                     └─────────────────────────> genesis-engine (Rust authority)
                                                                      │
                                               CUDA context/allocators/kernels (GPU execution)
                                                                      │
                                       bounded observations/checkpoints
                                                                      │
                                  future CUDA↔Vulkan interop → private renderer → GUI

Go (optional low-frequency orchestration) ──> typed command/IPC boundary
```

Actual manifest edges: `genesis-cli` depends on core and engine; engine depends on core and `cudarc`; Windows engine depends on `experiments/checkpoint-io`; Windows CLI depends on `experiments/ipc-auth`. These Cargo edges do not make experiments production interfaces. Core depends on serde/serde_json/sha2. Headless core must not gain graphics dependencies.

## Risk register

| Risk | Evidence / impact | Guardrail / exit evidence |
|---|---|---|
| CI regression obscures readiness | Run `48084648769` fails formatting; CUDA skipped | Fix and rerun through integration owner; distinguish CI from GPU acceptance. |
| Claims outrun gates | Several milestones in progress; M6 README reports no actual shared draw evidence | Label proposal, experiment, component test and integrated acceptance distinctly. |
| Split-brain state | Multiple clients plus daemon | One Rust owner; tests verify same session/revision. |
| IPC/auth divergence | Two languages implementing the same boundary | Preserve `IPC_PROTOCOL.md`; test framing, auth, errors, bounds and compatibility. |
| Graphics coupling blocks headless | Interop remains a separate gate | Optional renderer; headless path independent. |
| ABI/numeric drift | Rust/CUDA boundary | Explicit ABI assertions, units, oracle tests and real-device gates. No duplicate Go hot loop. |
| Checkpoint overclaim | Prototype assumes trusted parent, path-based operations | Complete containment and restore/continuation acceptance before production label. |
| Go expands into second engine | Cross-language state duplication | Typed DTOs only; low-frequency orchestration; no mutable simulation ownership. |

## Non-goals

No replacement of Phase 1 acceptance or science contracts. No second simulation owner, Phase 2 modules, or production interop claim based on a probe.
