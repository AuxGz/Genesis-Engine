# Hybrid checkpoint: Phase 1 acceptance evidence

Checkpoint reviewed: `ab03a99d13b7f71aa59b2d89caaeadae41ec6c31` (`hybrid/p1`), based on the public Phase 1 snapshot `a96d080`. That earlier snapshot does not contain `control-plane/`. This matrix reconciles evidence against `docs/PHASE_1.md`; it does not change the requirements. Rust remains authoritative for session state. At the reviewed checkpoint, Go lifecycle operations were verified through the library on Windows, not through the Go CLI or MCP. The separate daemon-backed offscreen test at `19d5083` is not an ancestor of the reviewed checkout and does not establish A23.

## Fresh evidence at this checkpoint

- Native Windows RTX 4050 Laptop, Ada SM 8.9. `<rust.exe> doctor --json` on the P0 Rust executable reported two successful GPU known-answer launches. No inference from device discovery alone.
- Rust daemon CLI fresh run via `tests/daemon_cli.py`: Step 10, stale revision handling, Pause, validation, Close exercised. Parent reports successful execution.
- Go daemon CLI validates the credential owner and single protected owner-rights ACE structurally and opens each filesystem component relative to a checked handle. Native fixture rejects widened ACL, final junction and ancestor junction; a same-profile trusted drive-letter mapping and a second independent review remain assumptions/gates. Rust credential storage was not changed by this work.
- Go MCP direct path and actual Hermes native registry in temporary profile: initialize/discovery, Status, Step and Pause; authoritative Rust state reached tick 3/revision 4 via Hermes. No active-profile registration, global MCP install, or model inference.
- Fresh public checkpoint harness on exact P0 Rust executable: collision/corruption, entity ID/tracer equality, continuation, and restore after restart passed. Not power-loss durability or full A22.
- Go CLI async jobs: `tests/hybrid_go_jobs.py` verified successful completion, stale/busy rejection, cancellation with partial committed work, stable subsequent ticks, Rust CLI parity and isolation from a second session.
- `tests/daemon_a21_integrated_step.py` verified one ordinary committed Step in opt-in Stokes/contact mode. Compared with an otherwise identical Stokes control without contacts, penetration was `8.30092288e-20 m` versus `1.29699707e-07 m` (tolerance `5e-08 m`), with closed tracer inventory conserved. A weaker closing-speed fixture did not distinguish the paths at this tolerance; its result was rejected before revising the input, not the tolerance.
- Fresh **M6 offscreen shared draw** passed on the same RTX 4050 Laptop adapter: `cargo +stable-x86_64-pc-windows-gnullvm run --locked --offline -j1 --manifest-path experiments/m6/Cargo.toml --target x86_64-pc-windows-gnullvm --target-dir <hybrid-m6-target> -- --draw-arena`, exit `0`. The probe imported a single `4096 B` Vulkan allocation into CUDA, packed one resident particle from a real Rust session owner, synchronized ready/release, and rendered two offscreen frames at tick/revision `0/2` and `1/3`. The two sampled RGBA pixels exchanged foreground/background. Each frame reported `8 B` diagnostic pixel payload and a separate `16 B` readback allocation. Source shows the Vulkan draw reads the shared buffer, not a CPU position upload; no independent GPU profiler trace was collected. This is not swapchain presentation, a connected desktop, or a throughput test.
- Earlier staged desktop evidence: a built Tauri desktop connected to the authoritative daemon, showed particle `0:1` at matching SI coordinates read through Rust CLI, and passed listed controls. It is a 2D staged view of 3D committed data; the hidden Vulkan probe presented zero particle instances. This does not close A23.
- No benchmark run in this checkpoint. Do not infer current acceptance from old milestone labels or historical passes alone.
- Separate branch evidence (not included in this checkpoint): `19d5083` exercised one daemon-owned offscreen Vulkan frame from a committed resident particle. It is a one-frame experiment, not a reusable producer/consumer path, viewport presentation, or A23 acceptance. `git merge-base --is-ancestor 19d5083 ab03a99` fails; branch is not merged into this checkout.
- Public snapshot boundary: `a96d080` predates the Go control plane. The Go library, CLI and MCP evidence below applies to later commits descended from that snapshot.

## Current milestone reconciliation

| Milestone | Current disposition | Reason / remaining proof |
|---|---|---|
| M0 | Pass, target-scoped | Doctor completed two real GPU launches. Does not imply every GPU gate or full Phase 1. |
| M1 | Partial; fresh daemon CLI evidence | Bounded Step/Pause/Close and revision behavior exercised. Full argument/cancellation/audit coverage is not established by this checkpoint. |
| M2 | Component evidence; integrated gate not re-audited here | Historical CUDA allocator, RNG, layout, and retention tests are evidence for their tested fixtures only. A19 memory attribution remains open. |
| M3 | Partial; not accepted as complete | Historical staged motion/contact/grid tests exist. Do not equate component tests with all required physics tolerances, scalability, or full integrated acceptance. |
| M4 | Component/long-run tracer evidence exists; integrated gate open | Historical closed tracer run and interventions do not prove full M4 + M3 integrated acceptance at this checkpoint. |
| M5 | Partial; checkpoint harness plus Go/MCP paths | Fresh checkpoint harness covers stated cases only. Full-session logical coverage, failures, MCP parity/isolation, and Hermes conditions in A22 remain open. |
| M6 | Offscreen feasibility verified | Native CUDA import, ready/release, shared Vulkan draw of resident particle state, and exact pixel checks at two committed ticks. No production window, restart/resize, or 100K draw claim. |
| M7 | Open | No fresh complete acceptance run, sanitizer result, or benchmark. Historical measured pilot is not a current full benchmark suite. |
| M8 | Partial; real staged client controls and observation | Same-session controls and staged particle selection verified. Visible native 3D particle draw, camera modes and native data handoff remain open. |

## Gate matrix (A01–A23)

Status labels: **PASS** means direct evidence in this checkpoint; **PARTIAL** means named behavior exercised but acceptance breadth remains; **OPEN** means not proven here. Historical component evidence is called out separately and is not silently promoted.

| Gate | Current evidence / disposition |
|---|---|
| A01 GPU smoke | **PASS, scoped**: doctor verified two known-answer CUDA launches. |
| A02 Clock | **PARTIAL**: fresh bounded CLI Step 10, Pause and Close; not exhaustive cancellation/partial-run matrix. |
| A03 Handles | **Historical component evidence only**: arena stale-handle/swap-remove tests; no fresh complete gate audit. |
| A04 RNG | **Historical component evidence only**: Philox answer vectors and identity/reordering tests; no fresh complete gate audit. |
| A05 Neighbors | **Historical component evidence only**: bounded grid/contact candidates compared with brute force; no fresh full acceptance audit. |
| A06 Gravity | **Historical component evidence only**: CUDA analytic/convergence fixtures and staged motion; no fresh full tolerance audit. |
| A07 Buoyancy | **Historical component evidence only**: neutral-buoyancy/Stokes fixtures; no fresh unequal-density acceptance matrix. |
| A08 Drag | **Historical component evidence only**: Stokes analytic fixtures; no fresh full kinetic-energy/tolerance audit. |
| A09 Contacts | **Historical component evidence only**: position-only Jacobi fixtures and integrated mode; complete settling/energy criteria not established. |
| A10 Diffusion | **Historical component evidence only**: 1000-tick tracer conservation and positivity; fresh integrated acceptance not run. |
| A11 Interventions | **Historical component evidence only**: audited tracer transfer and static-field updates; not freshly retested across all failure cases. |
| A12 Checkpoint | **PARTIAL**: fresh collision/corruption, identity/tracer equality, continuation and restart restoration passed. Not full compatibility matrix, power-loss durability, or all-session state. |
| A13 Allocation | **Historical component evidence only**: injected allocation failures and state-preservation tests reported; no fresh full gate run. |
| A14 CLI/MCP | **PARTIAL**: fresh Rust CLI, Go CLI read, direct Go MCP, and Hermes registry calls exercise shared Rust authority. Not complete parity/schema/session-isolation/stale-write matrix for all adapters. |
| A15 Tool safety | **PARTIAL**: fresh credential ACL/junction refusals and bounded Go path, with separate structural owner/DACL fixtures. Independent follow-up review and full authorization/race matrix remain open. |
| A16 Sanitizer | **BLOCKED on this host**: both NVIDIA releases reached the sanitizer runner, but memcheck, initcheck, synccheck and racecheck terminated before the first instrumented API call. Unsanitized CUDA tests passed separately. Root cause unconfirmed; see `STATUS.md`. |
| A17 Benchmark | **OPEN**: no benchmark run for this checkpoint. Historical pilot timings are not a complete required workload report. |
| A18 Interop | **Verified for isolated offscreen feasibility**: shared CUDA→Vulkan draw with two committed stamps and diagnostic image readback. No hardware trace or production presentation verified; A23 remains open. |
| A19 Memory attribution | **PARTIAL**: controlled owned scratch versus unrelated CUDA allocation, drop/high-water proof and authenticated multi-world teardown passed. Coverage is a logical subset; full allocation classes, shared deduplication and residency remain unverified. |
| A20 Timing/provenance | **OPEN**: no fresh ordered-event/wall-time/profiling comparison or complete three-repeat standard benchmark provenance. |
| A21 Integrated physical step | **PARTIAL**: fresh two-sphere differential contact/tracer proof via ordinary Step. Multi-contact convergence, repeated stability, solver failure rollback coverage and no dropped pairs at scale still need evidence. |
| A22 Full checkpoint and MCP | **PARTIAL**: public Rust checkpoint and Go-library create/save/restore/continuation/close passed. Direct/Hermes MCP calls passed separate named paths. Go MCP does not expose lifecycle methods; the complete state and failure matrix remains open. |
| A23 Native desktop/shared state | **PARTIAL**: same-session GUI/CLI control and staged observation verified. A23 still requires native particle presentation and the remaining desktop interaction gates; the isolated M6 draw is not M8 evidence. |

## Reproducible next proofs and limitations

Run from repository root, with native Windows target and disposable project-local scratch/profile. Use exact Rust P0 binary for tests explicitly marked P0; do not substitute a rebuilt binary without recording provenance.

```text
<rust.exe> doctor --json
python -B tests/daemon_cli.py
python -B tests/hybrid_go_daemon.py --rust <rust.exe> --go-client <genesis-go.exe> --scratch <scratch>
python -B tests/hybrid_go_mcp.py --rust <rust.exe> --go-mcp <genesis-mcp.exe> --scratch <scratch>
python -B tests/hybrid_go_mcp.py --rust <rust.exe> --go-mcp <genesis-mcp.exe> --scratch <scratch> --require-mutations --go-cli <go.exe>
<bundled-desktop-python> -B tests/hybrid_go_hermes.py --rust <rust.exe> --go-mcp <mcp.exe> --hermes-payload <payload> --scratch <scratch> --verify-write
python -B tests/hybrid_go_jobs.py --rust <rust.exe> --go-cli <go.exe> --scratch <scratch>
GENESIS_TEST_CLI_EXE=<rust.exe> python -B tests/daemon_a21_integrated_step.py
cargo +stable-x86_64-pc-windows-gnullvm run --locked --offline -j1 --manifest-path experiments/m6/Cargo.toml --target x86_64-pc-windows-gnullvm --target-dir <hybrid-m6-target> -- --draw-arena
python -B tests/daemon_checkpoint.py
```

Commands above are executable harness entry points; binary/interpreter paths and temporary scratch must be supplied for the local machine. Hermes test requires its bundled Desktop Python/native registry and isolated temporary profile; it does not authorize registration in active/global profile. Re-run secure credential adversarial tests only in disposable directories. Do not use a real user profile or remote service.

Remaining evidence includes the full A02–A15 matrix, A16 Compute Sanitizer, repeated benchmark/attribution workloads for A17/A19/A20, and multi-contact stability and transaction rollback for A21. A22 still needs full logical-state and failure coverage across the adapters. A23 requires the actual native desktop rendering and shared-session user workflow; the offscreen M6 result does not satisfy it. Source presence and capability enumeration cannot close those gates.
