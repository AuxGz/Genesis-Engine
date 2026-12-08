# ADR 0008: A13 bounded allocation failure injection and scratch reserve

Status: Proposed for integration review; no allocator interface frozen.

## Context

M2 requires A13: forced allocation failure must be explicit, leave the last committed state valid, and never silently delete entities. `ParticleArena::allocate` currently preflights `allocation_bytes(cap) + headroom` against `mem_get_info().free`, then calls CUDA `alloc_zeros`. Growth allocates a replacement while old storage remains live, copies live fields, synchronizes, and only then swaps `data` and `cap`. The preflight is advisory: another CUDA client can consume free memory after the query, and CUDA allocation can fail despite passing it. Current capacity/headroom refusal tests do not exercise allocator failure. Arena insertion writes eight individual values before committing host metadata; a transfer/sync error partway through those writes can leave an unused dense slot partially overwritten, but must not publish a handle.

## Decision proposal

### Fault injection seam

Keep production API and `arena.rs` ownership with the arena owner. Add an internal allocator adapter at the single backing-allocation boundary, not a global allocator override and not a test that consumes VRAM. Adapter operation accepts requested byte count and a real allocation closure; production always invokes the closure. Test implementation has deterministic `fail_on_call: Option<usize>` and monotonically counted calls, fails exactly once at the selected call before invoking CUDA, and otherwise invokes the real closure. Use it only in an ignored, GPU-backed integration test (or a small internal unit test if visibility permits). No environment-variable switch, public control path, randomized failures, or cross-test shared state.

Exercise failure at initial allocation and at growth replacement allocation. For growth, start with capacity 1, insert one particle, record capacity, length, handle and position, arm failure for next backing-allocation call, then insert second particle. Require stable error code `DEVICE_ALLOCATION_FAILED` (retain CUDA diagnostic as detail), unchanged capacity/length/first handle and position, and no valid second handle. Retry with injection disabled; require growth and both positions succeed. Avoid asserting driver free-byte equality: CUDA pool/driver retention makes that noisy. Bound fixture to capacities 1 and 2 and two particles; never request an allocation sized to exhaust memory.

The injected failure occurs before any device write and is therefore deterministic. A separate partial-copy/launch failure is not simulated by this seam; production growth must preserve old storage until copy and synchronization succeed. If those operations fail, return an explicit error, do not swap storage or publish a mutation, and mark device state/session failed if asynchronous work leaves completion uncertain. Do not claim recovery where stream completion is unknown. A later fault point for copy/sync should use a fake small allocator/device-independent state model, not deliberate GPU corruption.

### Failure and commit semantics

- Preflight overflow: `SIZE_OVERFLOW`; no CUDA request and no state change.
- Configured capacity exhausted: `OUT_OF_MEMORY`; no allocation and no state change.
- Reserve preflight refusal: `HEADROOM_EXCEEDED`; no allocation and no state change.
- CUDA allocation error after preflight, including injected error: `DEVICE_ALLOCATION_FAILED`; old allocation and committed entities remain authoritative.
- Grow: allocate replacement, copy all live planes, synchronize, then atomically replace arena backing and capacity. Do not update capacity, handle maps, or publish insertion before that sequence commits.
- Insert: write field payload and synchronize before slot generation/dense/free-list publication. An error must not return a handle or increase live count. Device contents at an uncommitted dense index may be dirty but remain unreachable and are overwritten on retry. If write/sync failure makes stream completion ambiguous, fail the owning session at safe boundary rather than continue using uncertain state.
- Tick/session integration: allocation error aborts current uncommitted tick/batch; previously committed tick and checkpoint remain valid. Never cull entities, auto-reduce capacity, or silently retry using destructive changes. Report checkpoint availability separately; never claim checkpoint if it was not successfully written.

### Scratch reserve policy

`headroom_bytes` is a minimum free-memory margin, not arena storage and not a cap. For initial allocation require `new_bytes + headroom_bytes <= observed_free`. For growth require `old_bytes + new_bytes + headroom_bytes <= observed_free`, because both allocations coexist through copy and synchronization. Continue to treat CUDA's actual allocation result as authoritative; free-memory query is a preflight only.

Reserve must be configured from measured non-arena needs (driver/context, renderer/interoperability, checkpoint staging, and bounded scratch workspace), recorded in config/telemetry, and remain explicit. Never invent a universal VRAM percentage or 1 GB cap. Keep it constant over an operation; use checked arithmetic. Telemetry must distinguish arena requested/reserved backing bytes from configured headroom and driver-wide free/total bytes. Current `reserved_bytes` reports arena backing allocation; it must not be described as including this headroom. Scratch buffers should be separately sized, bounded, and included once in the same measured margin; avoid double-counting already allocated buffers if preflight is based on current free memory.

If measured requirements are unavailable, choose a small fixture-specific reserve for tests and label it test-only; production configuration must state its measured basis. A reserve refusal is recoverable before allocation; actual device allocation failure is reported distinctly. Neither justifies entity deletion.

## Acceptance tests

1. Inject initial allocation failure; exact error class, no arena returned, no large allocation attempted.
2. Inject growth allocation failure after one live entity; no capacity/length/handle/position change; retry succeeds.
3. Preflight reserve refusal; injected allocator call count remains zero and state remains unchanged.
4. Checked-size overflow and max-capacity refusal; allocator call count remains zero.
5. Session integration: failed insertion/growth leaves prior committed tick and last valid state readable; next command is rejected or proceeds only according to explicit recovery state, never an implicit partial tick.
6. Repeatable test: fixed fail-call index and bounded 1→2 capacity fixture. No hardware exhaustion, OS settings changes, or benchmark-sized allocations.

## Limitations

This proposal does not modify `arena.rs`, change production errors, or prove current A13. The existing allocator seam needs integration by the arena owner. Existing `HEADROOM_EXCEEDED` and capacity-limit tests are not evidence of a real/injected CUDA allocation failure. GPU synchronization failure and checkpoint recovery need separate session-level validation.