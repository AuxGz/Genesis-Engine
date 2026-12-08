# ADR 0011: Bounded contact velocity-iteration budget

Status: Implemented for Phase 1 contact velocity iteration control. Evidence and remaining dense-workload limits are in STATUS.md.

## Context and scope

`crates/genesis-engine/src/spatial_workspace.rs::iterate_contact_velocities` currently sets `MAX_PASSES = 64` and `SCALED_NORMAL_TOLERANCE = 1.0e-5` as solver constants. For each pass it evaluates residual/status, exits on convergence, or copies updated active velocities before another pass; failure after pass 64 returns an error. `prepare_isolated_contact_velocities_with_ranges` calls it only for multi-contact degree greater than one. `arena.rs::prepare_closed_box_motion` stages this work before commit; `session.rs::particle_motion_tick` publishes staged motion and advances tick only after preparation succeeds. Thus non-convergence is an error, not a partial update.

CPU diagnostic `tests/dense_contact_convergence.py` measured a 20-edge, degree-4 fixture: relaxation 1/d needed 139 updates; 1.5/d needed 91 at same tolerance. GPU fixture remains RED at 64. This supports exposing a bounded cost ceiling, not changing convergence semantics. This ADR defines configuration and checkpoint semantics only. No solver-physics changes, tolerance changes, GPU/build work, or implementation are authorized here.

## Public configuration contract

Add optional `contact_solver` object to top-level `genesis_core::Config`, with a public DTO:

```rust
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContactSolverConfig {
    #[serde(default = "default_contact_velocity_iteration_budget")]
    pub velocity_iteration_budget: u32,
}
```

Use `#[serde(default)]` on `Config.contact_solver: ContactSolverConfig` so legacy configuration JSON without this object retains current behavior. Define public default constant/function value as exactly `64`. Example opt-in JSON:

```json
"contact_solver": { "velocity_iteration_budget": 128 }
```

Validation must accept integer values only in inclusive range `1..=256`; reject zero, values above 256, floats, strings, null, and unknown fields with `SimError::InvalidArgument`. `256` is hard safety cap; selected budget caps solver work, it does not promise convergence. Preserve existing `MAX_PASSES=64` behavior by default. Do not expose degree relaxation, solver tolerance, adaptive stopping, or a mode that converts non-convergence to success. Keep `SCALED_NORMAL_TOLERANCE=1.0e-5` fixed and use identical status/convergence test regardless of configured budget. Define budget precisely as maximum velocity gather/update passes; retain final residual check so exactly N updates can be followed by convergence check without allowing an N+1 update. Report non-convergence when tolerance unmet at budget exhaustion.

The field is named `velocity_iteration_budget` (not tolerance/quality/accuracy). It controls maximum work and may yield a non-convergence error sooner or later; it cannot loosen scientific acceptance. Documentation/UI should label it “maximum velocity iterations” and retain the fixed tolerance separately as solver-internal contract. Do not claim lower budgets preserve same solution when they terminate unconverged.

## Transaction and rollback invariant

Iteration budget applies only to staged candidate data. On exhaustion or allocation/kernel/status error, return before publishing the candidate, advancing the simulation tick, committing fields, or altering authoritative particle state. Preserve the existing lifecycle transition to `FAILED` and its revision increment on solver failure. Keep `StagedBoxMotion` publish-after-success behavior. Use the 32-particle rollback fixture to assert unchanged physics and scheduler state and the expected revision increment. Also assert default config remains behaviorally identical to explicit budget 64. Do not add partial-result/continuation checkpoint state.

## Checkpoint compatibility

Checkpoint manifest `config` is validated complete config (`session.rs` captures `checkpoint_config`; restore parses through `Config::from_json`). Include `contact_solver.velocity_iteration_budget` in the existing config/hash when present; keep the existing integrity comparison unchanged and never rewrite an old checkpoint to insert a default. Absence of `contact_solver` means effective budget 64 on restore. Omitted and explicit 64 are behaviorally equivalent, but their serialized payload hashes need not match. Do not add restore overrides: continuation uses the exact budget from saved config, or its default when absent. Reject malformed/out-of-range saved values before allocating/publishing restored world. Keep restore all-or-nothing.

## Acceptance evidence

1. Config tests cover omitted/default 64; explicit 1, 64, 128, 256; invalid 0, 257, fractional/string/null; unknown nested field; legacy config compatibility.
2. Solver tests prove fixed tolerance, bounded number of updates, final residual check, and error if not converged at budget. Same input with larger budget may converge; budget alone must never mark unconverged result successful.
3. 32-particle rollback test proves budget exhaustion preserves authoritative state and scheduler counters.
4. Checkpoint tests round-trip omitted legacy and explicit budget; verify absent equals explicit 64 effectively, changed budget is detected as config change for deterministic continuation, and invalid budget fails before publication.
5. GPU dense-contact fixture is separate execution evidence; this ADR makes no claim that proposed higher budget solves it.

This configuration changes the bounded work limit only. It does not change the checkpoint version, tolerance, or solver update rule.