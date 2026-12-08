# Migration plan: hybrid Rust/CUDA authority

**Status:** staged implementation plan. Evidence belongs in `STATUS.md`; no stage passes just because code or documentation exists. T0–T7 are migration stages, distinct from Phase 1 M0–M8 and A01–A23.

## Principles

- Rust stays sole authority for simulation state, lifecycle, typed commands, validation and transactions.
- GPU-hot state and compute stay in CUDA. No CPU fallback claiming equivalent simulation.
- Go is the target for low-frequency control and orchestration over the existing typed boundary; it does not own a world or run simulation math. Rust CLI and experimental MCP stay available during migration.
- CUDA/Vulkan and 3D rendering stay private behind optional renderer boundary; headless remains independent.
- Preserve contracts and scientific laws. Migrate incrementally with evidence and rollback.

## Stages and gates

| Stage | Work | Exit gate |
|---|---|---|
| T0 — reconciliation | Inventory source/acceptance, repair CI, freeze initial control wire and authority | Baseline is reproducible; issues and dated evidence are separated from proposals. |
| T1 — Go control plane | P0: direct authenticated List/Status. P1: MCP discovery/calls, bounded mutations, jobs, and CLI parity | Real Go/Rust session parity; committed tick/revision are visible from both; stale/cancel/failure behavior verified. |
| T2 — Rust engine boundary | Split responsibilities incrementally; keep one command and commit authority | Existing daemon/CLI tests pass; multi-client isolation, failure atomicity and observation bounds verified. |
| T3 — CUDA and numerics | Map allocations, validate ABI/PTX, solver, stream order and error propagation | CPU oracles plus named real-device tests, allocation accounting and release, no partial commits. |
| T4 — Vulkan and desktop | Versioned committed observation, same-adapter sharing, ownership handoff and native 3D presentation | Real nonzero draw/present; transfer/teardown/resize evidence; bounded staged observations are labeled separately. |
| T5 — hybrid integration | Prove Go/MCP and desktop use the same Rust daemon, checkpoint/restore and cancellation | Same-session end-to-end and restart/desktop-close/failure recovery; no fallback or duplicate state. |
| T6 — Phase 1 closeout | Recheck original M0–M8 and A01–A23 | Named commands and artifacts for all mandatory gates or only explicitly allowed documented blockers. |
| T7 — biology readiness | Deferred until Phase 1 and the hybrid foundation are stable; design only | Separate review of scientific contracts and oracles; no placeholder biology. |

Order is dependency-driven: IPC contract before adapter migration; observation contract before renderer; validated persistence before restore claims. M6 is isolated and must not block unrelated headless work.

## Cutover and rollback

Keep old adapter/prototype during migration where practical. Test new path first and compare structured results against Rust authority; move one client at a time. Never dual-write mutations. On parity/security/numeric failure, route back without changing world authority. Do not operate two GPU owners over one session. Remove legacy only after use/dependency search and acceptance evidence.

## Reporting

Record commit, files, commands, exit status, OS/toolchain/driver/device as applicable, skipped/blocked tests and limitations. Distinguish design, CPU test, transport integration, real CUDA, actual graphics draw and benchmark. See `STATUS.md` for the public baseline failure and the local P0 validation.
