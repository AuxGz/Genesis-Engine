# ADR 0007: Explicit SI-to-internal scale boundary

Status: Accepted for core conversion utility; integration lead review required before interface freeze.

## Context
World laws require positive SI reference length L0, mass M0, and time T0. Public inputs remain SI; GPU-oriented internal state uses scaled units and FP32. Directly narrowing microscopic SI quantities to FP32 can underflow before scaling.

## Decision
`genesis_core::scales::Scales` validates finite positive references at construction. Conversion helpers divide the SI `f64` value by its SI reference in `f64`, validate finite/nonzero representability, then narrow to `f32` and reject overflow or nonzero-to-zero underflow. Exact zero remains valid. This module handles base length/mass/time and derived velocity/acceleration scales only; it does not implement physics or modify config/session ownership.

Derived scales: velocity L0/T0; acceleration L0/T0². Other derived dimensions can be added as separately reviewed boundary methods when needed.

## Consequences
Conversions are explicit and checked at the host boundary. Invalid inputs return `SimError::InvalidArgument`; callers cannot silently receive infinities or lose nonzero values to underflow. This does not claim round-trip accuracy beyond FP32 and does not define physical calibration.

## Validation
Focused tests cover positive reference requirements, representative values, nonfinite inputs, f64/f32 overflow, f64/f32 underflow, and valid zero. Test evidence recorded by implementation task; no physics or GPU execution is implied.
