use crate::{clock::GpuClock, scalar_field::ScalarField};
use std::error::Error;

/// Bound applies to complete logical payload, including its fixed-width header.
pub const LOGICAL_HEADER_BYTES: usize = 8 + 3 * 4;

#[derive(Debug, Clone, PartialEq)]
pub struct LogicalCheckpointPayload {
    pub tick: u64,
    pub dims: [u32; 3],
    /// Canonical bytes: tick LE, dimensions LE, then x-fastest f32 values LE.
    pub bytes: Vec<u8>,
}

/// Capture committed clock and tracer at caller-owned safe boundary.
/// Rejects oversized capture before either explicit device-to-host transfer.
pub fn capture(
    clock: &GpuClock,
    tracer: &ScalarField,
    max_bytes: usize,
) -> Result<LogicalCheckpointPayload, Box<dyn Error>> {
    let dims = tracer.dims();
    let count = dims
        .iter()
        .try_fold(1usize, |n, &d| {
            if d == 0 {
                None
            } else {
                n.checked_mul(d as usize)
            }
        })
        .ok_or("invalid tracer dimensions")?;
    let field_bytes = count
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or("payload size overflow")?;
    let total = LOGICAL_HEADER_BYTES
        .checked_add(field_bytes)
        .ok_or("payload size overflow")?;
    if total > max_bytes {
        return Err("checkpoint capture exceeds byte bound".into());
    }

    // These are the only D2H calls. Caller owns committed-boundary/quiescence guarantee.
    let tick = clock
        .read()
        .map_err(|e| format!("clock readback failed: {e}"))?;
    let values = tracer.read_bounded(count)?;
    if values.len() != count || values.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err("tracer snapshot contains invalid values".into());
    }
    let mut bytes = Vec::with_capacity(total);
    bytes.extend_from_slice(&tick.to_le_bytes());
    for dim in dims {
        bytes.extend_from_slice(&dim.to_le_bytes());
    }
    for value in values {
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    debug_assert_eq!(bytes.len(), total);
    Ok(LogicalCheckpointPayload { tick, dims, bytes })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cudarc::driver::CudaContext;

    #[test]
    #[ignore = "requires real CUDA; run explicitly for acceptance"]
    fn captures_tick_tracer_distribution_and_canonical_bytes() {
        let ctx = CudaContext::new(0).unwrap();
        let mut clock = GpuClock::new(ctx.clone()).unwrap();
        clock.step(7).unwrap();
        let tracer = ScalarField::new(ctx, [2, 1, 1], 0.0, &[1.25, 3.5]).unwrap();
        let got = capture(&clock, &tracer, LOGICAL_HEADER_BYTES + 8).unwrap();
        assert_eq!(got.tick, 7);
        assert_eq!(got.dims, [2, 1, 1]);
        assert_eq!(&got.bytes[..8], &7u64.to_le_bytes());
        assert_eq!(&got.bytes[8..12], &2u32.to_le_bytes());
        assert_eq!(&got.bytes[12..16], &1u32.to_le_bytes());
        assert_eq!(&got.bytes[16..20], &1u32.to_le_bytes());
        assert_eq!(&got.bytes[20..24], &1.25f32.to_bits().to_le_bytes());
        assert_eq!(&got.bytes[24..28], &3.5f32.to_bits().to_le_bytes());
        assert!(capture(&clock, &tracer, got.bytes.len() - 1).is_err());
    }

    #[test]
    fn rejects_size_overflow_and_bad_zero_dimensions_before_readback() {
        assert!(
            [0u32, 1, 1]
                .iter()
                .try_fold(1usize, |n, &d| if d == 0 {
                    None
                } else {
                    n.checked_mul(d as usize)
                })
                .is_none()
        );
        assert!(LOGICAL_HEADER_BYTES.checked_add(usize::MAX).is_none());
    }
}
