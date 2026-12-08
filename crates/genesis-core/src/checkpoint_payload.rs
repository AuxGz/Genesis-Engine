//! Bounded logical codec for the clock and tracer grid only; not a full snapshot.
//!
//! Wire format v1: `GCPY` magic, u32 LE version (=1), u64 LE tick,
//! three u32 LE dimensions (x, y, z), then x*y*z IEEE-754 f32 bit patterns
//! in little-endian order with x varying fastest. No padding or trailing bytes.
use std::convert::TryInto;

const MAGIC: &[u8; 4] = b"GCPY";
const VERSION: u32 = 1;
const HEADER_LEN: usize = 28;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub max_cells: usize,
    pub max_payload_bytes: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            max_cells: 16 * 1024 * 1024,
            max_payload_bytes: 64 * 1024 * 1024,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ClockTracer {
    pub tick: u64,
    pub dimensions: [u32; 3],
    /// x-fastest dense grid, with finite nonnegative concentrations.
    pub tracer: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PayloadError {
    Invalid(&'static str),
    LimitExceeded,
    VersionMismatch,
}
impl std::fmt::Display for PayloadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for PayloadError {}

fn checked_cells(dimensions: [u32; 3], limits: Limits) -> Result<usize, PayloadError> {
    if dimensions.contains(&0) {
        return Err(PayloadError::Invalid("zero grid dimension"));
    }
    let count = dimensions
        .into_iter()
        .try_fold(1usize, |n, d| n.checked_mul(d as usize))
        .ok_or(PayloadError::LimitExceeded)?;
    if count > limits.max_cells {
        return Err(PayloadError::LimitExceeded);
    }
    Ok(count)
}
fn encoded_len(cells: usize, limits: Limits) -> Result<usize, PayloadError> {
    let len = cells
        .checked_mul(4)
        .and_then(|v| v.checked_add(HEADER_LEN))
        .ok_or(PayloadError::LimitExceeded)?;
    if len > limits.max_payload_bytes {
        return Err(PayloadError::LimitExceeded);
    }
    Ok(len)
}

pub fn encode(state: &ClockTracer, limits: Limits) -> Result<Vec<u8>, PayloadError> {
    let cells = checked_cells(state.dimensions, limits)?;
    let len = encoded_len(cells, limits)?;
    if state.tracer.len() != cells {
        return Err(PayloadError::Invalid(
            "tracer count does not match dimensions",
        ));
    }
    if state.tracer.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return Err(PayloadError::Invalid(
            "tracer must be finite and nonnegative",
        ));
    }
    let mut out = Vec::with_capacity(len);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&state.tick.to_le_bytes());
    for d in state.dimensions {
        out.extend_from_slice(&d.to_le_bytes());
    }
    for value in &state.tracer {
        out.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    Ok(out)
}

pub fn decode(bytes: &[u8], limits: Limits) -> Result<ClockTracer, PayloadError> {
    if bytes.len() > limits.max_payload_bytes {
        return Err(PayloadError::LimitExceeded);
    }
    if bytes.len() < HEADER_LEN {
        return Err(PayloadError::Invalid("truncated header"));
    }
    if &bytes[..4] != MAGIC {
        return Err(PayloadError::Invalid("bad magic"));
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if version != VERSION {
        return Err(PayloadError::VersionMismatch);
    }
    let tick = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    decode_v1(bytes, limits, tick)
}

fn decode_v1(bytes: &[u8], limits: Limits, tick: u64) -> Result<ClockTracer, PayloadError> {
    let dims = [16, 20, 24]
        .map(|offset| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()));
    let cells = checked_cells(dims, limits)?;
    let expected = encoded_len(cells, limits)?;
    if bytes.len() != expected {
        return Err(PayloadError::Invalid(
            "payload length does not match dimensions",
        ));
    }
    let mut tracer = Vec::with_capacity(cells);
    for chunk in bytes[HEADER_LEN..].chunks_exact(4) {
        let value = f32::from_bits(u32::from_le_bytes(chunk.try_into().unwrap()));
        if !value.is_finite() || value < 0.0 {
            return Err(PayloadError::Invalid(
                "tracer must be finite and nonnegative",
            ));
        }
        tracer.push(value);
    }
    Ok(ClockTracer {
        tick,
        dimensions: dims,
        tracer,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> ClockTracer {
        ClockTracer {
            tick: 0x0102_0304_0506_0708,
            dimensions: [2, 1, 1],
            tracer: vec![1.0, 2.5],
        }
    }
    #[test]
    fn encodes_documented_little_endian_layout_and_roundtrips() {
        let bytes = encode(&sample(), Limits::default()).unwrap();
        assert_eq!(&bytes[..4], b"GCPY");
        assert_eq!(&bytes[4..8], &[1, 0, 0, 0]);
        assert_eq!(&bytes[8..16], &[8, 7, 6, 5, 4, 3, 2, 1]);
        assert_eq!(&bytes[16..28], &[2, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
        assert_eq!(&bytes[28..], &[0, 0, 128, 63, 0, 0, 32, 64]);
        assert_eq!(decode(&bytes, Limits::default()).unwrap(), sample());
    }
    #[test]
    fn rejects_counts_dimensions_and_payload_bounds() {
        let mut s = sample();
        s.tracer.pop();
        assert!(matches!(
            encode(&s, Limits::default()),
            Err(PayloadError::Invalid(_))
        ));
        let mut s = sample();
        s.dimensions = [u32::MAX, u32::MAX, u32::MAX];
        assert_eq!(
            encode(&s, Limits::default()),
            Err(PayloadError::LimitExceeded)
        );
        let limits = Limits {
            max_cells: 1,
            max_payload_bytes: 100,
        };
        assert_eq!(encode(&sample(), limits), Err(PayloadError::LimitExceeded));
    }
    #[test]
    fn rejects_nonfinite_and_negative_values_on_both_paths() {
        for bad in [f32::NAN, f32::INFINITY, -0.25] {
            let mut s = sample();
            s.tracer[0] = bad;
            assert!(matches!(
                encode(&s, Limits::default()),
                Err(PayloadError::Invalid(_))
            ));
            let mut bytes = encode(&sample(), Limits::default()).unwrap();
            bytes[28..32].copy_from_slice(&bad.to_bits().to_le_bytes());
            assert!(matches!(
                decode(&bytes, Limits::default()),
                Err(PayloadError::Invalid(_))
            ));
        }
    }
    #[test]
    fn rejects_truncation_trailing_bytes_and_unknown_version() {
        let bytes = encode(&sample(), Limits::default()).unwrap();
        assert!(decode(&bytes[..bytes.len() - 1], Limits::default()).is_err());
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(decode(&trailing, Limits::default()).is_err());
        let mut version = bytes;
        version[4] = 2;
        assert_eq!(
            decode(&version, Limits::default()),
            Err(PayloadError::VersionMismatch)
        );
    }
}
