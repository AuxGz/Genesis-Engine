# GENESIS — Agent instructions

Status: planning handoff, not a working engine. Implement Phase 1 only unless the owner explicitly expands scope.

## Context loading and authority
At startup read this file, `docs/PROJECT.md`, `docs/PHASE_1.md`, and `docs/STATUS.md`. For implementation, load the relevant sections of `docs/WORLD_LAWS.md` (sections 1–3 and 7 for Phase 1), `docs/AGENT_API.md` (when working on public contracts), and `docs/REPOSITORY.md` (layout and ownership). Consult `docs/REFERENCES.md` as needed. Sections 4–6 of WORLD_LAWS define future biology, not current deliverables. The integration lead should review all cross-module contracts before freezing interfaces. Do not repeatedly load every document for every task.

PHASE_1.md owns current scope and acceptance; WORLD_LAWS.md owns scientific constraints; AGENT_API.md owns public protocol; PROJECT.md owns long-term decisions; REPOSITORY.md owns layout and handoff conventions. STATUS.md records evidence, not new requirements. If documents conflict, record the conflict and resolve with the integration lead without silently weakening a requirement.

## Non-negotiable engineering rules
- Rust host; CUDA-native runtime targeting NVIDIA Ada SM 8.9 first. No complete CPU simulation fallback. Tiny CPU mathematical oracles are encouraged for correctness tests.
- All high-volume active state stays on GPU. Explicit, bounded readbacks for telemetry, selected entities, tests and checkpoints are allowed. No per-frame CPU round trip for rendering.
- Headless and machine-readable operation are first-class. GUI, CLI and MCP share one typed command layer; never implement separate physics in a UI or agent adapter.
- Preserve matter/energy accounting and causal local information. Never fake simulation with animations or hidden resource generation. No automatic fitness score, fixed anatomy, fixed lifespan or universal brain allocation.
- Use SoA, capability-specific arenas, stable generational handles, sparse data, shared genomes, multirate scheduling and aggressive per-field quantization where justified by measured error and throughput. Never claim that reduced storage bits automatically accelerate arithmetic. Keep sensitive accumulation and physics in adequate precision.
- No arbitrary 1 GB VRAM cap; use measured available memory, reserves for display/driver/interop, and explicit backpressure. Never silently cull organisms to fit memory.
- Prefer the smallest working design. Pin compatible dependencies, commit Cargo.lock, avoid unrelated rewrites and do not change scientific contracts just to pass tests.
- Keep GUI dependencies out of the headless binary and core. M8 adds a separate, world-first desktop client backed by the shared API. Renderer interop must not block unrelated headless work.
- Preserve measurement integrity in every phase. Report device-wide GPU memory separately from engine allocations, reserves, live payload and physical residency. Count only committed work. Use ordered CUDA events for device timings and distinguish them from wall time. Report source, method, scope, classification, coverage and limitations. Emit `null` with a reason for unavailable metrics. Keep raw results and document the exact workload. Keep detailed engineering metrics in CLI, MCP and developer tooling, not the default desktop HUD.
- No cloud API, LLM, network service or pretrained model needed inside the simulation. External agents operate experiments only.
- Never expose arbitrary shell execution, raw GPU pointers, unrestricted filesystem paths or live kernel compilation through MCP. Mutations require validated commands and audit records.
- No invented benchmarks, mock successes, suppressed test failures or silently skipped GPU tests. Mark unsupported/blocked tests explicitly. Report actual hardware, versions, commands, outputs and limitations.

## Work cycle
1. Inspect repository and toolchain. Run the doctor command once it exists; otherwise capture `nvidia-smi`, Rust/Cargo, CUDA and OS versions. Do not assume all dependencies are installed.
2. Open `docs/PHASE_1.md`, select the next dependency-ready milestone and record owner, scope and acceptance tests in `docs/STATUS.md`.
3. Implement one vertical slice through core, CUDA and the public command layer. Add tests before claiming completion.
4. Run format/lint, CPU unit tests, GPU tests on real hardware, and applicable sanitizer/benchmark commands. On machines without CUDA, report GPU validation as blocked, not passed.
5. Record evidence, commit a small cohesive change, update status and hand off unresolved issues. Agent must not claim Phase 1 done until all required gates pass.

## Multi-agent coordination
One integration owner controls public API, dependency versions and merges. Assign ownership by module; independent agents may use separate worktrees. Do not run two heavy GPU benchmarks concurrently or mutate the same active simulation from two agents. Use separate session IDs for independent experiments. Test authors should not simply copy implementation equations without checking expected results independently.

## Completion report format
- Milestone and commit hash
- Files changed and architectural decisions
- Actual commands executed and pass/fail/blocked results
- Hardware/toolchain and measured throughput/memory (if measured)
- Scientific/technical limitations and remaining blockers
- Next dependency-ready task

If the existing repository contradicts this plan, do not overwrite it blindly. Document the conflict and prefer a small migration compatible with accepted contracts.

## Hybrid architecture documentation

For architecture or language-boundary work, consult `docs/ARCHITECTURE.md`, `docs/MIGRATION_PLAN.md`, `docs/LANGUAGE_STRATEGY.md`, and relevant numbered ADRs. These describe target boundaries and staged work; they do not override `PHASE_1.md`, scientific authority in `WORLD_LAWS.md`, API authority in `AGENT_API.md`, or evidence in `STATUS.md`. Do not claim a stage passed from document presence. `IPC_PROTOCOL.md` is separately owned by the integration parent.
