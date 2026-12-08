# Phase 1 — GPU foundation and physical substrate

## Scope and outcome
This is the first implementation milestone. It combines the earlier Phase 0 engine foundation and Phase 1 physical substrate. By the end, Hermes can create a seeded nonliving 3D aquatic world, spawn inert test particles, advance a bounded number of ticks headlessly on CUDA, inspect fields/particles, test mechanics and diffusion, save/restore, collect benchmark evidence, and operate the same live session through CLI or MCP. There is no biological cell lifecycle yet. M6 remains an isolated interop feasibility gate. M8 requires a functional, world-first desktop client of the same engine; headless execution remains independently supported.

### In scope
Rust workspace, CUDA context and kernel loader, memory manager and layouts, stable entities, seeded RNG, integer clock, deterministic command order, finite 3D world, spatial neighbors, sphere contacts, gravity/buoyancy/drag, conservative scalar diffusion, seeded initial fields, command layer, CLI, local daemon, MCP adapter, snapshots, telemetry, tests and benchmarks.

### Out of scope
Actual metabolism, food consumption, reproduction, GRN, aging, neural graphs, evolutionary outcomes, complete XPBD tissue, full fluids/climate, production renderer or Tauri frontend. Do not add dummy implementation that implies these exist. The world laws document defines future integration contracts.

## Delivery order and gates

### M0 — Environment and architecture baseline
- Inspect current repo and local OS. Record `rustc -Vv`, `cargo -V`, `nvidia-smi`, `nvcc --version` if present, NVRTC/library discovery, device name/UUID/SM/free and total memory; record available disk and actual target OS. Hermes may run in WSL or remote: check CUDA access from that exact execution environment. No assumption that a Linux process can share Windows native graphics resources.
- Rust host with small Cargo workspace: core, CUDA/engine, CLI/daemon and MCP adapter (combine where sensible). No GUI dependencies in core. Pin versions after a compile smoke check. Verify MSVC/LLD compatibility on Windows before imposing linker flags.
- Define versioned config, error codes, units and ID/tick types. Check invalid config, integer overflow, non-finite numeric input. Define deterministic ordering and logging before writing many kernels.
- Implement `genesis doctor --json` early; show actionable blockers rather than silently enabling CPU mode.
- GPU smoke: allocate N floats, launch CUDA kernel to produce known values, check small bounded readback, free and repeat. Report actual GPU results.
Gate: build and doctor succeed on target or GPU gate is explicitly blocked; known-answer kernel passes on real GPU before phase completion.

### M1 — Headless runtime and command spine
- Typed command/query layer is the single authoritative entry point. One owner engine thread/context per daemon process; adapters send validated commands to a serial queue. Queries observe committed tick boundaries. No direct CUDA access from MCP or CLI client.
- Implement `session.create`, `status`, `step`, `run`, `pause`, `close`, `list`, basic `validate` and metrics. Establish the minimal local daemon and CLI command path in M1; full MCP, persistence and advanced inspection follow in M5. CLI offline batch mode can own a private engine; interactive CLI and later stdio MCP connect to the same daemon. Never unintentionally allocate a new GPU world on each tool call.
- Use bounded calls; run with ticks/time limits and return progress at safe boundaries. Cancellation is cooperative between batches. Serialize mutations and enforce expected revision for writes. Reject incompatible schema versions. stdout machine-readable; logs stderr or run files.
- Add integer clock, due-system schedule, stable event ordering, lifecycle states READY/RUNNING/PAUSED/FAILED/CLOSED. Initial fixed base tick; choose substeps by numerical stability. Tests: pause doesn't advance ticks, `step(10)` advances exactly ten committed ticks, invalid config leaves session unchanged.
Gate: a real CUDA-backed headless session responds through CLI without graphics. No hidden CPU simulation.

### M2 — GPU memory and numeric infrastructure
- GPU owner allocator backed by reusable pools/arenas (CUDA stream-ordered pools when practical). Stable entity handles: slot + generation, separate dense index mapping; stale IDs rejected. Device arrays are SoA: x/y/z, vx/vy/vz, radius/mass or inverse mass, flags and IDs; store only necessary fields. Avoid padding guesses; assert CUDA/Rust ABI sizes, offsets, alignment and strides. Unit conversions explicit.
- Preflight memory before growth, maintain driver/renderer/checkpoint headroom, reserve scratch, handle allocation failures at safe tick boundary. Do not claim successful checkpoint on device failure; preserve last valid snapshot.
- Philox keyed by seed, entity handle, subsystem/event domain and tick/counter. Avoid using dense array indices as identity after compaction. Use known-answer tests. Document deterministic mode: stable order/sort, fixed reductions where required; not guaranteed bitwise across GPUs/drivers.
- Implement packed read-mostly particle flags or synthetic inert test metadata (4/8-bit) against baseline, benchmark actual bandwidth and throughput. No biological trait subsystem is required for this pilot. Keep position/velocity integration FP32 in scaled units initially. No broad FP4 migration before stable physical baseline.
- Telemetry: requested/reserved/used bytes, high-water mark, scratch, active entities, kernel time with CUDA events, data-transfer bytes and errors. Distinguish free VRAM reported by driver from allocator usage.
Gate: repeated insert/delete/compact, stale ID tests, overflow/OOM injection, no leaks beyond documented pool retention, known-answer RNG and layout checks.

### M3 — World and spatial mechanics
- Finite 3D aquatic box with SI config and y-up. Flat substrate or seeded simple heightfield; procedural terrain seed, parameters and generator version recorded. Seeded fields, bounds and particle spawning; reject invalid/overlapping fixture placements or define initial overlap repair. Closed boundary mandatory. Periodic/open advertised only when fully implemented.
- Use uniform spatial hash/grid with signed or offset cell coordinates, stable sort keys, ranges and exact neighbor query. Enumerate all relevant bins for variable radii and interaction radius; compare against O(N²) CPU oracle for small cases. Avoid missed pairs, duplicate pair effects and wrap errors. Resolve coincident centers deterministically.
- Sphere particles: mass/radius, gravity, buoyancy, prescribed fluid drag, contacts/boundaries. Use low-Re Stokes regime for initial micro fixture; analytic/implicit linear drag integration; report other regimes unsupported or implement validated alternative. No full fluid simulation. Force exchange and dissipative losses documented. For simultaneous contact, choose race-free Jacobi gather/apply, coloring or equivalent. Fixed iterations and stability limits documented. Do not add uncontrolled energy injection.
- Basic collision/constraint residual metric. Optional one XPBD distance constraint fixture and API contract for later tissue; not hierarchical tissue solver.
Gate: free-fall/no-drag analytic case, neutral buoyancy, Stokes terminal velocity/decay, isolated contact pair and boundary collision, small random neighbor oracle, finite state and penetration within configured tolerance.

### M4 — Fields and conservative transport
- Implement dense Cartesian scalar grid for small fixture; field registry with units, dimensions and memory layout. Required passive tracer, static temperature, O2 and nutrient initial fields; simple Beer-Lambert light query. No biological reaction.
- Conservative finite-volume or equivalent paired flux stencil. Use ping-pong data as needed; explicit CFL/diffusion bound and substeps. Closed boundary no flux; preserve positivity without hidden clamp. Include grid volume and initial inventory in reductions. For GPU FP32, record tolerance and use accurate accumulation/reference reduction. If adding open boundaries, track inflow/outflow explicitly.
- Commands for sampling point/region, injecting/removing material with audited ledger, modifying temperature/light at tick boundary and field summaries. No arbitrary buffer writes.
Gate: uniform field remains uniform; impulse spreads and variance grows; analytic/simple reference case; mass conserved across long closed run; no negative concentrations; unstable dt rejected/substepped; intervention accounting correct.

### M5 — Persistence, experiments and agent integration
- Atomic checkpoint written at committed boundary: version, seed, config, generator version, tick, entities/stable ID mappings, field state, required RNG/event counters, intervention history and numerical profile. Serialize only logical live data (not raw pointers or unused capacity); binary payload + manifest/checksum. Restore validates version and integrity before allocation. Use temp file and atomic replacement where platform permits; sandbox paths under run directory. Readback is intentional here, not per tick.
- Extend the M1 `genesis serve` local daemon and implement the `genesis mcp --connect ...` bridge (rmcp stdio). CLI/MCP share typed DTOs. Tools for create/status/run/step/inspect/field edits/validate/checkpoint/restore/benchmark, capabilities discovery, bounded result sizes, clear typed errors, session isolation. Document command examples and tool schemas.
- Agent script: create fixture, capture baseline mass, run 1000 ticks, inspect summary, validate, checkpoint, restore, compare. Test CLI/MCP parity and write revision conflict. Agent never needs GUI or a screenshot for this test.
Gate: real end-to-end headless experiment, snapshots round-trip, invalid snapshot rejected, replay exact in supported deterministic mode or explicit tolerance documented; MCP handshake/discovery and actual calls verified with client or protocol test, plus Hermes smoke when installed. If Hermes unavailable, report Hermes integration validation as blocked; no claim it was tested.

### M6 — Graphics interop spike (parallel once M0 passes)
- Separate experimental crate/binary. Choose same physical CUDA and Vulkan adapter by UUID/LUID. Allocate exportable Vulkan memory, import in CUDA, write particle positions, signal semaphore, graphics waits and draws, returns ownership/signal. Manage resource lifetimes and Win32/FD handle semantics. Check extension/feature support and validation layers. wgpu-hal may require backend-specific unsafe code; use direct ash/Vulkan if needed for feasibility. No CPU position staging in claimed zero-copy test. Small bounded debug readback permitted for verifying pattern, not feeding renderer.
- Demonstrate shared allocation and synchronization, not just visual animation. Record GPU trace/transfer counters or equivalent proof. If unavailable, document precise blocker, keep headless runtime working; renderer decision remains unresolved. Do not silently switch to CPU copying and call it zero-copy.
Gate: evidence of working interop OR a documented reproducible blocker with a viable next experiment; production renderer remains later.

### M7 — Acceptance and benchmarks
- `cargo fmt --check`; lint and tests using documented feature flags; release build. CUDA tests run on actual GPU; report skipped tests distinctly. Compute Sanitizer memcheck, initcheck, synccheck and relevant shared-memory racecheck; these tools do not prove absence of all global races. No benchmark under sanitizer.
- Benchmark workloads: empty world, field-only 32³ and 64³, 1k/10k/100k inert particles, optionally 1M only if safe. Warm up; record at least 3 repeats, median/p95 or raw samples, simulated seconds/wall second, ticks/s, kernel times, pair counts, grid voxels, memory peak, transfer bytes, config, seed, driver, build commit/profile and display/power context. Do not guarantee FPS or high population from estimates. Separate performance from correctness.
- Run `reference` and `packed` pilot against same input and compare defined tolerances. Reject optimization if it worsens relevant throughput or causes unacceptable drift. Document packing metadata, not just theoretical bit counts.
Gate: complete required tests below with evidence; all required core gates must pass. Interop can be an explicitly documented blocker, not a claim of working feature.

### M8 — Immersive desktop application
- Ship a separate Tauri desktop client with Svelte, TypeScript, Vite and Tailwind. Render the aquatic volume and actual inert particles in a native wgpu/Vulkan viewport. Prefer one window; a coordinated native window is acceptable if embedding is blocked and the limitation is documented.
- Make the world the default view. Provide orbit and free-fly, zoom/pan/rotate, reset, sensitivity, particle selection/focus, contextual physical inspection, HUD toggle and cinematic mode. Do not invent biological state. Keep engineering telemetry outside the default HUD.
- Use the same authoritative session for CLI, MCP and GUI. Implement real world creation/recreation/configuration, play/pause, single-step, speed controls, supported field visualization, and checkpoint save/load. Separate render frequency from simulation scheduling; closing the GUI must leave the daemon available.

### Additional acceptance gates

| Gate | Requirement | Evidence |
|---|---|---|
| A19 | Memory attribution | Controlled allocate/free, reserve/suballocation, peak and scratch checks; unrelated allocation does not affect engine counters; repeat session teardown and injected failure tests; deduplicate shared allocation if supported. Separate device totals, tracked allocations, live payload, reserves and residency. |
| A20 | Timing and metric provenance | Compare ordered CUDA events with wall time and independent profiling when available. Count committed ticks and real active entity/voxel updates. Include source, method, unit, scope, classification, workload, configuration, captured time, sample count, coverage and limits; return null with reason when unavailable. Preserve raw samples and run at least three standard benchmark repetitions. |
| A21 | Integrated physical step | Normal CUDA stepping exercises spatial mechanics and environmental transport together. Validate the M3/M4 references, closed-world conservation and stability over repeated committed ticks, and fail without silently dropping pairs. |
| A22 | Full checkpoint and MCP | Save and restore an entire session with identity, environment, scheduler and audit history; prove continuation, reject corrupt/incompatible input, and preserve old state on failure. Verify actual MCP discovery and calls, CLI parity, isolation, stale revisions, and Hermes end-to-end if available. |
| A23 | Native desktop and shared state | Build and launch the desktop client. Exercise native rendering, camera, selection, controls, field visualization, save/load, supported window sizes and cinematic mode. Verify that CLI/MCP changes show up in the same rendered session, failures preserve simulation state, GUI close leaves daemon running, headless mode still works, and the default HUD contains no engineering dashboard or fictional metrics. Record actual presentation evidence. |

## Acceptance matrix (proposed initial test tolerances; record calibrated values before execution)
| ID | Required behavior | Proposed acceptance |
|---|---|---|
| A01 | GPU smoke | Known values exactly for integer kernel; finite, bounded readback; no CPU fallback |
| A02 | Clock | 0 ticks while paused; exact requested ticks completed unless explicitly partial/cancelled |
| A03 | Handles | stale ID fails, unique live handles after reuse/compaction |
| A04 | RNG | known-answer vectors; same seed/ID/event yields same draw independent of compaction |
| A05 | Neighbors | exact set matches brute-force for small fixtures, no missed or duplicate pairs |
| A06 | Gravity | analytic no-contact trajectory within 1% of chosen characteristic scale at sufficiently small dt; convergence with dt/2 |
| A07 | Buoyancy | neutral buoyancy near zero acceleration; upward/downward directions correct for unequal density |
| A08 | Drag | analytic Stokes velocity within 1% of characteristic speed; decreasing relative kinetic energy in no-force fixture |
| A09 | Contacts | finite states; max penetration ≤1% of smallest test radius after solver settles; no spontaneous energy increase in isolated passive fixture beyond documented numerical tolerance |
| A10 | Diffusion | uniform field unchanged within 1e-6 scaled absolute error; nonnegative; closed mass relative drift ≤1e-5 over 1000 fixture ticks (near-zero inventory uses absolute tolerance) |
| A11 | Interventions | total change equals accepted source/sink within ledger tolerance; failed command no change |
| A12 | Checkpoint | corrupt/incompatible snapshot rejected; round trip logical state, tick and seed; continuation exact where deterministic mode promises it, otherwise field-wise tolerance |
| A13 | Allocation | forced allocation failure explicit; no half-committed tick, valid prior state or recoverable checkpoint; no silent entity deletion |
| A14 | CLI/MCP | real headless experiment succeeds via both adapters; same schema, same session and revision; bounded inspection payload |
| A15 | Tool safety | invalid units/ranges/paths/revisions rejected; no arbitrary shell/raw pointer; audit entry for mutation |
| A16 | Sanitizer | relevant test fixtures report zero detected errors; blocked tool/device stated explicitly |
| A17 | Benchmark | measured JSON report for mandatory feasible cases; no fabricated measurements |
| A18 | Interop | success evidence or documented blocker and next step; core not held hostage by renderer |

Do not relax tolerances retrospectively to hide a failure. If tolerance is mathematically inappropriate, document the analysis and update the test specification before rerun. Phase 1 completion is based on actual results, not this checklist existing.

## First vertical slice / time-box priority
M0 → M1 (GPU smoke + create/step/status) → basic M2 → minimal field/particle test → CLI/MCP read/write path → remaining gates. M6 can be separate agent spike. If available work time is short, ship an honest partial checkpoint with actual status; do not create broad empty modules or fake biological behavior. This is a milestone, not a promise of completion in a single night.
