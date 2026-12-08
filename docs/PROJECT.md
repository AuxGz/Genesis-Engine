# GENESIS — Project specification

Version: design v5.1 / Phase 1 handoff (eight-phase roadmap). Status: not implemented or benchmarked by this document.

## Mission
Build a GPU-native artificial-life research engine with a continuous procedural 3D world. Define the physical and biological substrate, then allow life to develop and evolve through local interactions and differential reproduction. Aim for functional realism and maximum useful throughput on consumer hardware rather than molecular simulation or scripted animals. Open-ended evolution is a research goal, not a guaranteed result.

## Accepted decisions
| Topic | Decision |
|---|---|
| Host | Rust stable; Windows x64 first, Linux supported when validated |
| Compute | CUDA C++ kernels via cudarc; NVRTC and cached PTX where compatible; optionally AOT compilation for CUB-heavy kernels |
| GPU target | RTX 4050 Laptop, Ada SM 8.9, nominal 6 GB dedicated VRAM; inspect actual adapter, driver and free memory |
| Runtime | GPU-first, persistent GPU state, independent of renderer |
| World | Continuous off-lattice 3D; procedural seeded terrain, aquatic test volume first |
| Units | SI at API boundaries, explicitly scaled internal units |
| Boundaries | Configurable closed/open; closed default; periodic useful for tests |
| Initial environment | Configurable dissolved oxygen, resource inventory and illumination |
| Initial life | In biology phase, viable primitive cells with genetic variation and finite logged biomass; zero neurons |
| Abiogenesis | Out of scope |
| Time | Integer simulation ticks, explicit rational/integertime base, independent of FPS |
| Randomness | Seeded counter-based RNG, Philox candidate; stable entity IDs and event counters |
| Numeric correctness | Conservation ledger, validation, reference tests |
| Memory exhaustion | Pause at safe boundary; checkpoint if feasible, report failure honestly; no arbitrary VRAM cap or silent killing |
| Interventions | Explicit experiment commands, audited source/sink or parameter change |
| UI | Tauri v2 + Svelte + TypeScript + Vite + Tailwind; shadcn-svelte/uPlot optional; native 3D renderer |
| Interop | CUDA–Vulkan external memory and semaphores; wgpu Vulkan renderer preferred if proven, direct Vulkan (ash) if needed |
| Agent access | CLI + structured local service + MCP (rmcp); GUI is another client |

## Layers and ownership
1. Core: typed IDs, time, error model, configuration, scheduler, public command/query contracts, validation.
2. CUDA backend: context/streams, kernels, allocation, layout descriptors, GPU RNG, reductions, profiling, transfer boundaries.
3. Physical world: space, fields, boundaries, terrain, spatial index, mechanics, conservative transport.
4. Chemistry: finite resource inventory, stoichiometric reaction registry, energy sources and sinks.
5. Biology: cell state and capabilities, resource uptake, metabolism, growth, damage, death, reproduction, decomposition.
6. Genetics and development: variable-length genome, recurrent gene regulatory network (GRN), signaling, polarity, division, adhesion, differentiation, regeneration.
7. Neural: sparse adaptive leaky integrate-and-fire neurons, local sensory input and motor effects, neurite development, plasticity, optional pruning.
8. Ecology and evolution: interaction, inheritance, mutation, lineage, group reproduction, selection, population statistics.
9. Application layer: experiment control, CLI, daemon/IPC, MCP, native renderer, TypeScript dashboard, persistence, diagnostics.

Core must not depend on Tauri, MCP, graphics or biology-specific presentation. Prefer a handful of crates with internal modules until dependency boundaries justify more.

## Life design
Cells are biological agents with a mandatory minimal physical/metabolic state plus optional capabilities. An organism is an evolving association of cells; mere contact does not prove common biological identity. Adhesion, communication, resource transport and group reproduction enable a multicellular transition. Support clonal development, aggregation, fragmentation and later sexual recombination. Genomes are immutable shared blocks when identical, with explicit mutations; cells within one organism can eventually diverge through somatic mutations.

No fixed morphology or hand-coded organ templates. A genome encodes developmental rules, not final mesh vertices. Cells grow/divide, adhere, migrate and express capabilities in response to local chemical, physical and internal state. Body shapes, tissue roles and optional neural systems are consequences. Organ-like structures may emerge only if substrate supports their function (e.g. transport needs channels or exchange; optics needs actual light geometry). Do not claim that true organs inevitably evolve.

Unicellular life has local chemical/GRN control and no neurons. Neural differentiation may produce adaptive LIF cells and dynamic connections. No initial 256-neuron allocation for every organism. Sensors are physical, local and cost material/energy; outputs act through actual capabilities. Neural connectivity can grow, integrate across compatible groups, and prune as a biological process. Engine deduplication is distinct from biological deletion; never silently erase a functional neuron just because its activity resembles another. Retain local cell regulation even with organism-wide neural coordination. Learned weights are generally lifetime state, not automatically inherited; genes specify developmental and learning rules.

## Performance policy
Eliminate unused state and computation before compression. Use structure of arrays, coalesced loads, stable handles, sparse capability arenas, immutable genome sharing, event queues, multirate integration, kernel fusion, cached intermediates when cheaper than recomputation, GPU reductions, compaction, and procedural regeneration of deterministic static data. Keep high-volume state on the GPU; restrict CPU readback to summaries, explicit inspection, checkpointing, testing.

Use per-field precision: bits for flags, 2–8 bit integers for discrete/bounded cold data, INT4/INT8 candidates for weights, FP8/FP16 or fixed-point for appropriate stored continuous values, FP32 for sensitive arithmetic and solvers, integer or wider ledgers for conservation. FP4/MXFP4 storage is possible through software packing but RTX 4050 has no native FP4 Tensor Core operation. Tensor Core support does not guarantee sparse SNN acceleration. Test range, quantization bias, threshold sensitivity, packed write contention and end-to-end throughput. Never set reduced precision by aesthetic preference alone.

No artificial population cap as biological law. Hardware capacity is an operational resource limit. Measure cells, edges, events, active grid voxels, TPS, wall-time, peak allocation and transfers. 50,000 heterogeneous organisms is a long-term stress scenario, not a minimum guarantee; 50,000 microbes and 50,000 large creatures differ enormously.

## Roadmap (not all Phase 1)
| Phase | Outcome |
|---|---|
| 1 | Headless GPU foundation + physical substrate + agent-facing contracts (combines earlier Phase 0 and Phase 1); no living cells yet |
| 2 | Virtual chemistry and conservative resource reaction ledger; first-life metabolism can follow |
| 3 | Primitive cell life: energy reserves, growth, division, damage, repair, death, inheritance, mutation |
| 4 | Multicellular integration, GRN, development, adhesion, differentiation, group reproduction |
| 5 | Sensor/actuator capability and dynamic neural development, learning, pruning |
| 6 | Complex ecosystem: predation, parasitism, symbiosis, disease, immunity, sexual reproduction, speciation, coevolution |
| 7 | Planetary dynamics: land, oceans, atmosphere, weather, seasons, climate, geology and environmental hazards |
| 8 | Research platform: expanded native renderer, TypeScript observation GUI, laboratory tools, scientific validation and advanced optimization |

Phase 1 includes an isolated CUDA–Vulkan interop spike and a functional world-first desktop client (M8). Phase 8 expands that foundation into research and observation tooling. Headless testing and experiment access begin in Phase 1. A debug renderer or frontend work may proceed after the API is stable without blocking engine milestones. Optimization is continuous from Phase 1; Phase 8 is advanced profiling and refinement, not its starting point.

## Research outcomes and limits
Test inheritance and differential reproduction, common-garden adaptation, mutation-disabled controls, resource closure, morphogenesis and neural causality. Use multiple seeds and compare statistical distributions after approximate optimizations. Reproducibility means documented seed/config/version, exact replay where supported and declared numerical/statistical tolerance otherwise. Never present an illustrative workload estimate as a measured benchmark.
