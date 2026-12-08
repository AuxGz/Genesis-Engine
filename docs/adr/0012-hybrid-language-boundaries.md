# ADR 0012: Rust authority with CUDA compute and optional client languages

- **Status:** Accepted as target architecture; migration remains staged and unverified where noted.
- **Date:** 2026-12-08
- **Scope:** language, authority and local transport selection; no wire or physics change.

## Context

Repository contains Rust workspace crates `genesis-core`, `genesis-engine`, `genesis-cli`, CUDA/PTX kernels, experiments for auth/checkpoint/MCP/graphics, and desktop sources. Cargo graph places CLI over core/engine and engine over core/`cudarc`. `STATUS.md` marks multiple milestones in progress and M8 not started. Experiment presence does not establish production integration. Requirements call for one command layer, GPU-resident high-volume state, no CPU simulation fallback, GUI isolation, and honest GPU evidence.

## Decision

Rust remains sole authority for simulation state, session lifecycle, typed commands/queries, validation, scheduling and commit/rollback. CUDA C++/PTX remains private GPU execution behind narrow checked ABI. Go is the target agent control plane via typed IPC; it must not own simulation state or numerical hot loops. TypeScript/Svelte remains UI client. CUDA/Vulkan and shaders remain private optional rendering/interop components. Python remains tooling/experiment code. No biological subsystem is introduced by this decision.

For P0/T1 use the existing authenticated IPv4 loopback TCP and JSON v1, with Windows DPAPI credential policy unchanged. Named pipes would change both implementations and require new Windows lifecycle testing. Protobuf/compact binary would add a second wire migration without a demonstrated throughput need. [IPC_PROTOCOL.md](../IPC_PROTOCOL.md) specifies compatibility and when to revisit this decision.

## Alternatives considered

- **Go as engine authority:** rejected; creates second state owner and duplicates CUDA/numeric semantics without demonstrated need.
- **Go service with a replicated mutable world:** rejected; risks split-brain sessions, revisions and physics. Independent Go orchestration is allowed without that world copy.
- **CPU simulation fallback:** rejected; conflicts with GPU-first requirements and can silently change semantics/performance.
- **Graphics in core:** rejected; renderer failure/dependencies must not block headless execution.
- **Premature service/crate proliferation:** rejected; use smallest working boundaries until evidence requires split.

## Consequences

Rust/CUDA boundary requires ABI, unit, oracle and real-device tests. Go adds protocol compatibility and security obligations. Renderer needs stable bounded observations or proven direct interop; no per-frame CPU copy in any zero-copy claim. Migration must be incremental with single-write authority and rollback: leave Rust CLI and MCP prototypes intact and stop using Go if parity fails. `IPC_PROTOCOL.md` describes the wire; `AGENT_API.md` describes the public tool contract.

## Evidence and limitations

Source evidence: root `Cargo.toml`, `crates/genesis-{core,engine,cli}/Cargo.toml`, `docs/AGENT_API.md`, `docs/PHASE_1.md`, `docs/STATUS.md`, `docs/REPOSITORY.md`, `experiments/{checkpoint-io,m6}/README.md`. Public baseline Actions run `48084648769` fails `scalar_field.rs` formatting; CUDA is skipped. No claim all tests fixed, any build/GPU result, completed graphics interop, or production Go code. Revisit only with concrete measured need or integration evidence.
