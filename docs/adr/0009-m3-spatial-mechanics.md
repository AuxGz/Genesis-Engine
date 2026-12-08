# ADR 0009: Bounded M3 spatial queries and gravity experiment

Status: Proposed integration contract; not an implementation or acceptance claim.

## Context

M3 requires exact neighbors for variable-radius spheres, stable pair enumeration, contacts, and closed boundaries. Current M3 evidence includes checked signed cell keys, bounded stable sorting, and gravity kernel experiment, but occupied ranges and exact query are not accepted/integrated. `docs/STATUS.md` is evidence authority and must remain unchanged by this ADR. `docs/WORLD_LAWS.md` and `docs/PHASE_1.md` own physical and milestone requirements.

## Decision

Use existing checked cell keys, sorted particle indices, and occupied-cell ranges as the smallest exact query path. Do not add a second grid, fixed-capacity per-cell list, or approximate neighbor truncation. Keep this bounded fixture path distinct from a scalable production path.

### Inputs and invariants

- Particle arrays remain SoA, indexed by dense slot: `x/y/z`, `radius`, stable particle ID, and active flag. Query consumes a committed position snapshot; no mutation or compaction during query.
- Cell coordinate is `floor((position - grid_origin) / cell_width)` componentwise, with signed coordinates or checked offset encoding. Reject nonfinite inputs, invalid/nonpositive width, coordinate/key overflow, and particles outside representable configured grid domain. Never wrap a key.
- Cell width `h` is positive. For a global query cutoff `Rmax` (maximum supported pair interaction distance), enumerate cell offsets through `q = ceil(Rmax / h)` on each axis. This cube is conservative; exact distance test removes false positives. A cutoff larger than configured bound is an explicit error, never silently clamped.
- Stable sort order is `(cell_key, stable_particle_id)`; cell key alone may be used for range boundaries. IDs are unique among active particles. Stable IDs, not dense slots, determine externally visible pair order.
- All range construction and query dimensions, products, output counts, and byte sizes use checked integer arithmetic. Tail lanes are inactive and cannot emit records.

### Buffers and layouts

Use explicit fixed-width device types; Rust/CUDA ABI offsets, sizes, alignment, and strides must be asserted at integration.

| Buffer | Element / layout | Meaning |
|---|---|---|
| `cell_key[N]` | `u64` | checked key for active dense slot; inactive sentinel forbidden as a valid key |
| `sorted_slot[N]` | `u32` | dense slot in stable `(key, stable ID)` order |
| `occupied_key[C]` | `u64` | strictly increasing occupied keys |
| `range_start[C]` | `u32` | inclusive index into `sorted_slot` |
| `range_end[C]` | `u32` | exclusive index; require `start < end <= active_count` |
| `query_radius[N]` | `f32` | optional per-particle radius; if omitted, read canonical radius plane |
| `pair_count[1]` | `u64` | required exact output pair count |
| `pairs[P]` | two `u32` dense slots | canonical pair `(slot_lo, slot_hi)`, ordered by stable ID, not slot number |
| `query_status[1]` | fixed status enum + required count | `OK` or explicit overflow/invalid-input status; no partial result presented as complete |

`C <= N`; empty input has `C=0` and zero ranges. Ranges are half-open and collectively cover every active sorted entry exactly once. `P` is caller-provided bounded capacity, preflighted against configured memory budget. No unbounded allocation inside a kernel.

### Query semantics and canonical pair order

For each active `i`, visit every representable neighboring cell in the `[-q,+q]^3` stencil. Resolve each key through occupied-key lookup (binary search or equivalent exact map); absent keys contribute no candidates. For each candidate `j`, retain only if `stable_id(i) < stable_id(j)` and squared distance satisfies the declared interaction predicate. For contact candidates, predicate is `|xj-xi|² <= (ri+rj)²`; any skin/cutoff is a separately declared `Rij` and must satisfy `Rij <= Rmax`. Use scaled FP32 arithmetic consistent with M2 scale contract, reject nonfinite intermediates, and document boundary equality policy. Radius must be finite and positive; pair cutoff uses both radii, not a fixed center-distance threshold.

Emit each unordered pair once because only the lower stable ID emits it; disjoint cell ranges and unique active IDs ensure no duplicate candidate identity. After emission, sort output by `(stable_id_lo, stable_id_hi)` before deterministic consumption. Consumers must not rely on CUDA scheduling, dense-slot order, hash traversal order, or atomic append order.

The query is exact only for the declared bounded cutoff and validated grid domain. Any key overflow, unsupported stencil extent, output-capacity overflow, or scratch-budget failure aborts query with explicit status and no usable partial list. Caller must grow output within budget and rerun, or fail the bounded fixture; never drop pairs, truncate, or reuse a partial result. Pre-counting pairs then exact allocation is preferred for fixture integration; bounded two-pass count/fill must verify fill count equals pre-count. If count differs, invalidate output and report failure.

### Bounded fixture and scalable follow-on

Initial integration is a deliberately small fixture with configured `Nmax`, `Rmax`, coordinate domain, and pair capacity. Before launch, checked host-side preflight bounds stencil visits, candidate work, pair storage, sort scratch, and all CUDA allocations against measured free-memory reserve. At dense worst case, pair capacity must cover `Nmax*(Nmax-1)/2` or reject fixture configuration; average occupancy is not a safety bound. This permits exact all-pairs equivalence tests without claiming large-world scalability.

Follow-on scale path, separate decision and benchmark: retain key sort/ranges, but use GPU radix sort and occupied-run construction for large N; count pairs per particle/cell, exclusive-scan counts, allocate exact output under arena budget, fill in canonical order, and split work for highly occupied cells. Add multi-pass tiling when a full pair list exceeds budget, with deterministic consumer reductions and no lost pairs. Do not adopt fixed neighbor caps or assume uniform occupancy. Benchmark candidate visits, pair count, scratch/peak bytes, and throughput across uniform and adversarial clustered fixtures before replacing bounded path.

### Gravity experiment and physical boundary

The first experiment is only constant-acceleration kinematics on GPU: `v(t+dt)=v(t)+g*dt`; `x(t+dt)=x(t)+v(t)*dt + 0.5*g*dt*dt` (or another explicitly selected integrator with matching oracle). Use y-up and `g` along negative y. Inputs and outputs use the documented scaled units; dt is finite, positive, tick-derived, and checked. Test analytic f64 reference at `dt` and `dt/2`, finite state, and untouched padded tail. This isolated kernel experiment validates arithmetic/ABI only; it is not contact, drag, buoyancy, a complete mechanics step, or evidence that world `Step` applies physical gravity.

Integrated mechanics must keep gravity behind an explicitly selected/advertised physics capability or experiment until scheduled with contact, boundaries, drag/buoyancy as configured, and validated substeps. Default `Step` must not be described as physical or silently imply gravity ran. Unsupported physics configuration must fail clearly; telemetry/experiment metadata must distinguish kernel experiment from committed world mechanics.

Closed-wall tests are required before claiming integrated gravity/particle mechanics: (1) single particle reaches each of six walls under gravity and nonzero velocity without escaping configured bounds or becoming nonfinite; (2) response direction and restitution/reflecting policy match explicit boundary law; (3) center remains at least radius from wall within declared tolerance; (4) particle-wall impulse/external exchange is reported consistently; (5) wall plus contact corner/edge cases remain bounded and deterministic; (6) repeated impacts at dt and dt/2 converge and do not create unexplained energy; (7) empty and padded tails remain untouched. Tests must cover y-up gravity and top/bottom walls specifically. Until these pass on real CUDA, no integrated closed-boundary gravity claim.

## Acceptance contract

1. Range construction covers active sorted entries once; keys strictly ordered; empty and padded inputs valid.
2. For small seeded/random/adversarial fixtures (including negative coordinates, cell faces, variable radii, coincident centers and one dense cell), exact canonical pair set equals independent O(N²) CPU f64 oracle; no missed or duplicate pairs.
3. Invalid radius/key/domain, arithmetic overflow, and insufficient pair capacity return explicit errors; no partial output is consumed and no committed simulation state changes.
4. Canonical output identical across repeated runs for supported deterministic mode, independent of slot compaction and launch ordering.
5. Gravity arithmetic experiment passes analytic and padded-tail tests; status remains experimental until the separate closed-wall and integrated mechanics tests pass.

## Non-goals and limitations

This ADR does not modify kernels, runtime scheduling, public API, `STATUS.md`, or scientific laws. It does not claim occupied ranges, exact neighbors, closed-wall gravity, or full M3 acceptance currently pass. Contact response, solver iteration policy, force/impulse accounting, numerical tolerances, and the exact scale conversion remain integration decisions constrained by `WORLD_LAWS.md` and `PHASE_1.md`.