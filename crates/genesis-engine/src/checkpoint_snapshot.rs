//! Canonical assembly and validation of logical checkpoint sections.
use crate::{checkpoint_particles, checkpoint_scheduler::SchedulerSnapshot};
use genesis_core::checkpoint_payload::{self, ClockTracer, Limits, PayloadError};

#[derive(Debug, Clone, PartialEq)]
pub struct CheckpointSnapshot {
    pub clock_tracer: ClockTracer,
    pub particles: Vec<checkpoint_particles::ParticleRecord>,
    pub scheduler: SchedulerSnapshot,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SnapshotError {
    Payload(PayloadError),
    Particles(String),
    Scheduler(crate::checkpoint_scheduler::SnapshotError),
    TickMismatch,
    CountMismatch,
    InvalidSectionLayout,
}

const PREFIX_BYTES: usize = 24;

/// Join exactly three canonical sections: clock/tracer, particles, scheduler.
pub fn encode(snapshot: &CheckpointSnapshot, limits: Limits) -> Result<Vec<u8>, SnapshotError> {
    if snapshot.scheduler.tick != snapshot.clock_tracer.tick {
        return Err(SnapshotError::TickMismatch);
    }
    let tracer = checkpoint_payload::encode(&snapshot.clock_tracer, limits)
        .map_err(SnapshotError::Payload)?;
    let particles =
        checkpoint_particles::encode(&snapshot.particles).map_err(SnapshotError::Particles)?;
    let scheduler = snapshot
        .scheduler
        .encode()
        .map_err(SnapshotError::Scheduler)?;
    let total = PREFIX_BYTES
        .checked_add(tracer.len())
        .and_then(|n| n.checked_add(particles.len()))
        .and_then(|n| n.checked_add(scheduler.len()))
        .ok_or(SnapshotError::InvalidSectionLayout)?;
    if total > limits.max_payload_bytes {
        return Err(SnapshotError::Payload(PayloadError::LimitExceeded));
    }
    let mut out = Vec::with_capacity(total);
    for len in [tracer.len(), particles.len(), scheduler.len()] {
        let len = u32::try_from(len).map_err(|_| SnapshotError::InvalidSectionLayout)?;
        out.extend_from_slice(&len.to_le_bytes());
    }
    for count in [
        snapshot.particles.len(),
        snapshot.clock_tracer.tracer.len(),
        snapshot.scheduler.interventions.len(),
    ] {
        let count = u32::try_from(count).map_err(|_| SnapshotError::InvalidSectionLayout)?;
        out.extend_from_slice(&count.to_le_bytes());
    }
    out.extend_from_slice(&tracer);
    out.extend_from_slice(&particles);
    out.extend_from_slice(&scheduler);
    Ok(out)
}

/// Decode every section and enforce cross-section clock/count consistency.
pub fn decode(bytes: &[u8], limits: Limits) -> Result<CheckpointSnapshot, SnapshotError> {
    if bytes.len() > limits.max_payload_bytes || bytes.len() < PREFIX_BYTES {
        return Err(SnapshotError::InvalidSectionLayout);
    }
    let len_at =
        |i: usize| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
    let lengths = [len_at(0), len_at(1), len_at(2)];
    let counts = [len_at(3), len_at(4), len_at(5)];
    let expected = lengths
        .iter()
        .try_fold(PREFIX_BYTES, |n, &len| n.checked_add(len))
        .ok_or(SnapshotError::InvalidSectionLayout)?;
    if expected != bytes.len() || lengths.contains(&0) {
        return Err(SnapshotError::InvalidSectionLayout);
    }
    let a = PREFIX_BYTES;
    let b = a + lengths[0];
    let c = b + lengths[1];
    let clock_tracer =
        checkpoint_payload::decode(&bytes[a..b], limits).map_err(SnapshotError::Payload)?;
    let particles = checkpoint_particles::decode(&bytes[b..c]).map_err(SnapshotError::Particles)?;
    let scheduler = SchedulerSnapshot::decode(&bytes[c..]).map_err(SnapshotError::Scheduler)?;
    if scheduler.tick != clock_tracer.tick {
        return Err(SnapshotError::TickMismatch);
    }
    let actual = [
        particles.len(),
        clock_tracer.tracer.len(),
        scheduler.interventions.len(),
    ];
    if actual
        .iter()
        .zip(counts)
        .any(|(&got, expected)| got != expected)
    {
        return Err(SnapshotError::CountMismatch);
    }
    Ok(CheckpointSnapshot {
        clock_tracer,
        particles,
        scheduler,
    })
}
