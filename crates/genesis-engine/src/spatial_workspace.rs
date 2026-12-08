//! Capacity-aware resident workspace for the complete spatial contact-count chain.
use cudarc::{
    driver::{CudaContext, CudaSlice, LaunchConfig, PushKernelArg},
    nvrtc::Ptx,
};
use std::sync::Arc;

/// Exact worst-case scratch reservation for an active population. Includes all resident
/// arrays: XYZ keys, IDs, sparse range ends, 27 XYZ queries, validity, 27 lookup ranges,
/// and one count per particle. Uses checked arithmetic to reject impossible extents.
pub fn scratch_bytes(active: usize) -> Result<usize, String> {
    if active == 0 {
        return Ok(0);
    }
    let stride = crate::parallel_cell_sort::padded_len(active)?;
    let queries = active
        .checked_mul(crate::neighbor_cells::STENCIL_SIZE)
        .ok_or("spatial scratch size overflow")?;
    if queries > (1 << 30) {
        return Err("spatial query extent exceeds CUDA index limit".into());
    }
    stride
        .checked_mul(3 * 4 + 4 + 4)
        .and_then(|v| v.checked_add(queries.checked_mul(3 * 4 + 4 + 2 * 4)?))
        .and_then(|v| v.checked_add(active.checked_mul(4)?))
        // keys_from_arena and count_overlaps each allocate one status word.
        .and_then(|v| v.checked_add(2 * 4 + 8))
        .ok_or_else(|| "spatial scratch size overflow".into())
}

pub(crate) struct PreparedRanges {
    pub(crate) ids: CudaSlice<u32>,
    pub(crate) ranges: CudaSlice<u32>,
    pub(crate) valid: CudaSlice<u32>,
    /// Logical allocation bytes observed from buffers allocated by prepare_ranges.
    pub(crate) allocation_bytes: PreparedRangeAllocationBytes,
}

/// Actual logical CUDA slice allocation sizes used by range preparation.
/// `retained_bytes` names buffers returned in PreparedRanges; `transient_bytes`
/// names key/end/query buffers released when prepare_ranges returns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PreparedRangeAllocationBytes {
    pub retained_bytes: usize,
    pub transient_bytes: usize,
}

impl PreparedRangeAllocationBytes {
    fn from_lengths(
        retained_lengths: &[usize],
        transient_lengths: &[usize],
    ) -> Result<Self, String> {
        fn bytes(lengths: &[usize]) -> Result<usize, String> {
            lengths
                .iter()
                .try_fold(0usize, |sum, &len| {
                    sum.checked_add(len.checked_mul(std::mem::size_of::<u32>())?)
                })
                .ok_or_else(|| "spatial buffer byte count overflow".to_string())
        }
        Ok(Self {
            retained_bytes: bytes(retained_lengths)?,
            transient_bytes: bytes(transient_lengths)?,
        })
    }
}

/// Prepare sorted IDs and exact neighbor lookup ranges from resident arena.
pub(crate) fn prepare_ranges(
    ctx: &Arc<CudaContext>,
    arena: &CudaSlice<f32>,
    capacity: usize,
    active: usize,
    cell_width: f32,
) -> Result<PreparedRanges, String> {
    if active > capacity
        || capacity > u32::MAX as usize
        || capacity.checked_mul(8) != Some(arena.len())
        || !cell_width.is_finite()
        || cell_width <= 0.0
    {
        return Err("invalid spatial arena extent".into());
    }
    let stride = crate::parallel_cell_sort::padded_len(active)?;
    let q = active
        .checked_mul(27)
        .ok_or("neighbor query count overflow")?;
    if active == 0 {
        let stream = ctx.default_stream();
        return Ok(PreparedRanges {
            ids: stream.null::<u32>().map_err(|e| e.to_string())?,
            ranges: stream.null::<u32>().map_err(|e| e.to_string())?,
            valid: stream.null::<u32>().map_err(|e| e.to_string())?,
            allocation_bytes: PreparedRangeAllocationBytes::default(),
        });
    }
    let stream = ctx.default_stream();
    let mut keys = stream
        .alloc_zeros::<i32>(stride.checked_mul(3).ok_or("key size overflow")?)
        .map_err(|e| e.to_string())?;
    let mut ids = stream
        .alloc_zeros::<u32>(stride)
        .map_err(|e| e.to_string())?;
    let mut ends = stream
        .alloc_zeros::<u32>(stride)
        .map_err(|e| e.to_string())?;
    let mut queries = stream
        .alloc_zeros::<i32>(q.checked_mul(3).ok_or("query size overflow")?)
        .map_err(|e| e.to_string())?;
    let mut valid = stream.alloc_zeros::<u32>(q).map_err(|e| e.to_string())?;
    let mut ranges = stream
        .alloc_zeros::<u32>(q.checked_mul(2).ok_or("range size overflow")?)
        .map_err(|e| e.to_string())?;
    crate::parallel_cell_sort::keys_from_arena(
        ctx, arena, capacity, active, cell_width, &mut keys, &mut ids,
    )?;
    crate::parallel_cell_sort::sort_padded(ctx, &mut keys, &mut ids, active)?;
    crate::parallel_cell_ranges::build_range_ends(ctx, &keys, active, &mut ends)?;
    crate::neighbor_cells::generate_neighbor_cells(ctx, &keys, active, &mut queries, &mut valid)?;
    crate::parallel_cell_ranges::find_cell_ranges(
        ctx,
        &keys,
        &ends,
        active,
        &queries,
        &mut ranges,
    )?;
    let allocation_bytes = PreparedRangeAllocationBytes::from_lengths(
        &[ids.len(), ranges.len(), valid.len()],
        &[keys.len(), ends.len(), queries.len()],
    )?;
    Ok(PreparedRanges {
        ids,
        ranges,
        valid,
        allocation_bytes,
    })
}

pub struct SpatialCounts {
    pub active: usize,
    pub scratch_bytes: usize,
    pub prepared_range_allocation_bytes: PreparedRangeAllocationBytes,
    pub per_particle: CudaSlice<u32>,
    pub total_contacts: u64,
}

/// Logical size of the retained output buffer. Excludes transient index buffers,
/// arena backing, CUDA allocator overhead, other subsystems, and device residency.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetainedSpatialBufferBytes {
    pub per_particle_counts_bytes: usize,
    pub total_bytes: usize,
    pub scope: &'static str,
    pub classification: &'static str,
}

impl SpatialCounts {
    /// Direct allocation readout from the live CUDA slice length.
    pub fn retained_buffer_bytes(&self) -> Result<RetainedSpatialBufferBytes, String> {
        let bytes = self
            .per_particle
            .len()
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| "spatial buffer byte count overflow".to_string())?;
        Ok(RetainedSpatialBufferBytes {
            per_particle_counts_bytes: bytes,
            total_bytes: bytes,
            scope: "spatial_counts_result_per_particle_cuda_slice_only",
            classification: "logical_cuda_allocation_bytes_not_residency",
        })
    }
}

/// Execute arena→keys→sort→ranges→neighbors→lookup→exact-count as one preflighted call.
/// `arena` is the resident eight-plane arena. The final counts stay on the GPU;
/// only the validated total is read back, in addition to error flags.
pub fn count_contacts(
    ctx: &Arc<CudaContext>,
    arena: &CudaSlice<f32>,
    capacity: usize,
    active: usize,
    cell_width: f32,
    headroom_bytes: usize,
) -> Result<SpatialCounts, String> {
    if active > capacity
        || capacity > u32::MAX as usize
        || capacity.checked_mul(8) != Some(arena.len())
        || !cell_width.is_finite()
        || cell_width <= 0.0
    {
        return Err("invalid spatial arena extent".into());
    }
    let bytes = scratch_bytes(active)?;
    let reserve = bytes
        .checked_add(headroom_bytes)
        .ok_or("spatial reservation size overflow")?;
    let free = ctx.mem_get_info().map_err(|e| e.to_string())?.0;
    if reserve > free {
        return Err("HEADROOM_EXCEEDED: spatial scratch plus configured headroom exceeds free device memory".into());
    }
    let stream = ctx.default_stream();
    if active == 0 {
        return Ok(SpatialCounts {
            active,
            scratch_bytes: 0,
            prepared_range_allocation_bytes: PreparedRangeAllocationBytes::default(),
            per_particle: stream.null::<u32>().map_err(|e| e.to_string())?,
            total_contacts: 0,
        });
    }
    let prepared = prepare_ranges(ctx, arena, capacity, active, cell_width)?;
    let prepared_range_allocation_bytes = prepared.allocation_bytes;
    let ids = prepared.ids;
    let valid = prepared.valid;
    let ranges = prepared.ranges;
    let mut counts = stream
        .alloc_zeros::<u32>(active)
        .map_err(|e| e.to_string())?;
    crate::contact_counts::count_overlaps(
        ctx,
        arena,
        capacity,
        active,
        cell_width,
        &ids,
        &ranges,
        &valid,
        &mut counts,
    )?;
    let module = ctx
        .load_module(Ptx::from_src(include_str!(
            "../../../kernels/contact_total.ptx"
        )))
        .map_err(|e| e.to_string())?;
    let kernel = module
        .load_function("contact_total")
        .map_err(|e| e.to_string())?;
    let mut total = stream.alloc_zeros::<u64>(1).map_err(|e| e.to_string())?;
    let n = active as u32;
    unsafe {
        stream
            .launch_builder(&kernel)
            .arg(&counts)
            .arg(&mut total)
            .arg(&n)
            .launch(LaunchConfig::for_num_elems(n))
    }
    .map_err(|e| e.to_string())?;
    let total_contacts = stream.clone_dtoh(&total).map_err(|e| e.to_string())?[0];
    Ok(SpatialCounts {
        active,
        scratch_bytes: bytes,
        prepared_range_allocation_bytes,
        per_particle: counts,
        total_contacts,
    })
}

/// Stage isolated impulses and positional corrections from the same spatial index.
pub(crate) fn prepare_contact_step(
    ctx: &Arc<CudaContext>,
    source: &CudaSlice<f32>,
    capacity: usize,
    active: usize,
    cell_width: f32,
    headroom: usize,
    velocity_iteration_budget: u32,
) -> Result<(CudaSlice<f32>, bool), String> {
    if active == 0 || capacity > (u32::MAX / 8) as usize {
        return Err("invalid contact extent".into());
    }
    let reserve = scratch_bytes(active)?
        .checked_add(headroom)
        .and_then(|b| b.checked_add(capacity.checked_mul(32)?))
        .and_then(|b| b.checked_add(active.checked_mul(4)?))
        .and_then(|b| b.checked_add(capacity.checked_mul(12)?))
        .and_then(|b| b.checked_add(16))
        .ok_or("contact velocity scratch overflow")?;
    if reserve > ctx.mem_get_info().map_err(|e| e.to_string())?.0 {
        return Err("contact velocity scratch exceeds device memory reserve".into());
    }
    let prepared = prepare_ranges(ctx, source, capacity, active, cell_width)?;
    let mut candidate = prepare_isolated_contact_velocities_with_budget(
        ctx,
        source,
        capacity,
        active,
        &prepared,
        velocity_iteration_budget,
    )?;
    let (delta, overlap) = contact_delta_with_prepared_ranges(
        ctx,
        &candidate,
        capacity,
        active,
        cell_width,
        cell_width * 0.5,
        &prepared,
    )?;
    if overlap {
        apply_contact_delta(ctx, &mut candidate, &delta, capacity, active)?;
    }
    Ok((candidate, overlap))
}

/// Consume previously prepared ranges to discover isolated contact velocities.
fn prepare_isolated_contact_velocities_with_budget(
    ctx: &Arc<CudaContext>,
    source: &CudaSlice<f32>,
    capacity: usize,
    active: usize,
    prepared: &PreparedRanges,
    velocity_iteration_budget: u32,
) -> Result<CudaSlice<f32>, String> {
    if active == 0
        || capacity > (u32::MAX / 8) as usize
        || capacity.checked_mul(8) != Some(source.len())
        || active > capacity
    {
        return Err("invalid contact extent".into());
    }
    let stream = ctx.default_stream();
    let module = ctx
        .load_module(Ptx::from_src(include_str!(
            "../../../kernels/contact_partner.generated.ptx"
        )))
        .map_err(|e| e.to_string())?;
    let find = module
        .load_function("contact_partner")
        .map_err(|e| e.to_string())?;
    let velocity = module
        .load_function("contact_partner_velocity")
        .map_err(|e| e.to_string())?;
    let mut partner = stream
        .alloc_zeros::<u32>(active)
        .map_err(|e| e.to_string())?;
    let mut status = stream.alloc_zeros::<u32>(2).map_err(|e| e.to_string())?;
    let cap = capacity as u32;
    let n = active as u32;
    let stride = prepared.ids.len() as u32;
    let launch = LaunchConfig::for_num_elems(n);
    // SAFETY: prepare_ranges generates a permutation and checked range layout for source.
    unsafe {
        stream
            .launch_builder(&find)
            .arg(source)
            .arg(&prepared.ids)
            .arg(&prepared.ranges)
            .arg(&prepared.valid)
            .arg(&mut partner)
            .arg(&mut status)
            .arg(&cap)
            .arg(&n)
            .arg(&stride)
            .launch(launch)
    }
    .map_err(|e| e.to_string())?;
    let result = stream.clone_dtoh(&status).map_err(|e| e.to_string())?;
    if result[0] != 0 {
        return Err("contact partner discovery rejected".into());
    }
    let mut candidate = stream.clone_dtod(source).map_err(|e| e.to_string())?;
    // SAFETY: validated partner extent, frozen source and a distinct candidate.
    unsafe {
        stream
            .launch_builder(&velocity)
            .arg(source)
            .arg(&partner)
            .arg(&mut candidate)
            .arg(&mut status)
            .arg(&cap)
            .arg(&n)
            .launch(launch)
    }
    .map_err(|e| e.to_string())?;
    if stream.clone_dtoh(&status).map_err(|e| e.to_string())?[0] != 0 {
        return Err("contact velocity candidate rejected".into());
    }
    if result[1] > 1 {
        iterate_contact_velocities(
            ctx,
            &mut candidate,
            capacity,
            active,
            prepared,
            result[1],
            velocity_iteration_budget,
        )?;
    }
    Ok(candidate)
}

/// Positions do not change during the velocity iterations, so ranges stay valid.
fn iterate_contact_velocities(
    ctx: &Arc<CudaContext>,
    arena: &mut CudaSlice<f32>,
    capacity: usize,
    active: usize,
    prepared: &PreparedRanges,
    degree: u32,
    velocity_iteration_budget: u32,
) -> Result<(), String> {
    const SCALED_NORMAL_TOLERANCE: f32 = 1.0e-5;
    if !(1..=256).contains(&velocity_iteration_budget) {
        return Err("velocity iteration budget must be in 1..=256".into());
    }
    let stream = ctx.default_stream();
    let module = ctx
        .load_module(Ptx::from_src(include_str!(
            "../../../kernels/contact_velocity_gather.generated.ptx"
        )))
        .map_err(|e| e.to_string())?;
    let kernel = module
        .load_function("contact_velocity_gather")
        .map_err(|e| e.to_string())?;
    let mut velocities = stream
        .alloc_zeros::<f32>(capacity * 3)
        .map_err(|e| e.to_string())?;
    let mut status = stream.alloc_zeros::<u32>(1).map_err(|e| e.to_string())?;
    let (cap, n, stride) = (capacity as u32, active as u32, prepared.ids.len() as u32);
    let relaxation = 1.0 / degree as f32;
    for pass in 0..=velocity_iteration_budget {
        stream
            .memcpy_htod(&[0u32], &mut status)
            .map_err(|e| e.to_string())?;
        // SAFETY: the ranges match the immutable positions, and each lane writes only
        // its own velocity in a separate, capacity-stride output.
        unsafe {
            stream
                .launch_builder(&kernel)
                .arg(&*arena)
                .arg(&prepared.ids)
                .arg(&prepared.ranges)
                .arg(&prepared.valid)
                .arg(&mut velocities)
                .arg(&mut status)
                .arg(&cap)
                .arg(&n)
                .arg(&stride)
                .arg(&degree)
                .arg(&relaxation)
                .arg(&SCALED_NORMAL_TOLERANCE)
                .launch(LaunchConfig::for_num_elems(n))
        }
        .map_err(|e| e.to_string())?;
        let code = stream.clone_dtoh(&status).map_err(|e| e.to_string())?[0];
        if code & !8 != 0 {
            return Err(format!("multi-contact velocity solve rejected: {code}"));
        }
        if code == 0 {
            return Ok(());
        }
        if pass == velocity_iteration_budget {
            break;
        }
        // Copy only active lanes; padding is not written by gather.
        for axis in 0..3 {
            let src = axis * capacity;
            let dst = (axis + 3) * capacity;
            stream
                .memcpy_dtod(
                    &velocities.slice(src..src + active),
                    &mut arena.slice_mut(dst..dst + active),
                )
                .map_err(|e| e.to_string())?;
        }
    }
    Err(format!(
        "multi-contact velocity did not converge within {velocity_iteration_budget} passes (scaled normal tolerance 1e-5)"
    ))
}

/// Run bundled contact Jacobi kernel over ranges prepared from this arena.
pub fn contact_jacobi_delta(
    ctx: &Arc<CudaContext>,
    arena: &CudaSlice<f32>,
    capacity: usize,
    active: usize,
    cell_width: f32,
    max_correction: f32,
) -> Result<CudaSlice<f32>, String> {
    contact_delta_with_headroom(ctx, arena, capacity, active, cell_width, max_correction, 0)
        .map(|(delta, _)| delta)
}

pub(crate) fn contact_delta_with_headroom(
    ctx: &Arc<CudaContext>,
    arena: &CudaSlice<f32>,
    capacity: usize,
    active: usize,
    cell_width: f32,
    max_correction: f32,
    headroom: usize,
) -> Result<(CudaSlice<f32>, bool), String> {
    if !max_correction.is_finite() || max_correction <= 0.0 || capacity > (u32::MAX / 8) as usize {
        return Err("invalid maximum correction or capacity".into());
    }
    let spatial_bytes = scratch_bytes(active)?;
    let bytes = capacity
        .checked_mul(12)
        .and_then(|v| v.checked_add(4))
        .and_then(|v| v.checked_add(spatial_bytes))
        .and_then(|v| v.checked_add(headroom))
        .ok_or("Jacobi scratch size overflow")?;
    if bytes > ctx.mem_get_info().map_err(|e| e.to_string())?.0 {
        return Err("Jacobi scratch exceeds free device memory".into());
    }
    let prepared = prepare_ranges(ctx, arena, capacity, active, cell_width)?;
    contact_delta_with_prepared_ranges(
        ctx,
        arena,
        capacity,
        active,
        cell_width,
        max_correction,
        &prepared,
    )
}

/// Consume previously prepared ranges to compute contact Jacobi deltas.
pub(crate) fn contact_delta_with_prepared_ranges(
    ctx: &Arc<CudaContext>,
    arena: &CudaSlice<f32>,
    capacity: usize,
    active: usize,
    cell_width: f32,
    max_correction: f32,
    prepared: &PreparedRanges,
) -> Result<(CudaSlice<f32>, bool), String> {
    if !max_correction.is_finite()
        || max_correction <= 0.0
        || capacity > (u32::MAX / 8) as usize
        || active > capacity
        || capacity.checked_mul(8) != Some(arena.len())
    {
        return Err("invalid maximum correction or capacity".into());
    }
    let stride = crate::parallel_cell_sort::padded_len(active)?;
    let query_count = active
        .checked_mul(27)
        .ok_or("neighbor query count overflow")?;
    if prepared.ids.len() != stride
        || prepared.valid.len() != query_count
        || prepared.ranges.len() != query_count.checked_mul(2).ok_or("range size overflow")?
    {
        return Err("invalid prepared contact ranges".into());
    }
    let stream = ctx.default_stream();
    let mut delta = stream
        .alloc_zeros::<f32>(capacity.checked_mul(3).ok_or("delta size overflow")?)
        .map_err(|e| e.to_string())?;
    if active == 0 {
        return Ok((delta, false));
    }
    let generated_ptx = include_str!("../../../kernels/contact_jacobi.generated.ptx");
    let module = ctx
        .load_module(Ptx::from_src(generated_ptx))
        .map_err(|e| e.to_string())?;
    let kernel = module
        .load_function("contact_jacobi")
        .map_err(|e| e.to_string())?;
    let mut status = stream.alloc_zeros::<u32>(1).map_err(|e| e.to_string())?;
    let (cap, n, stride) = (capacity as u32, active as u32, stride as u32);
    unsafe {
        stream
            .launch_builder(&kernel)
            .arg(arena)
            .arg(&prepared.ids)
            .arg(&prepared.ranges)
            .arg(&prepared.valid)
            .arg(&mut delta)
            .arg(&mut status)
            .arg(&cap)
            .arg(&n)
            .arg(&stride)
            .arg(&max_correction)
            .arg(&cell_width)
            .launch(LaunchConfig::for_num_elems(n))
    }
    .map_err(|e| e.to_string())?;
    let code = stream.clone_dtoh(&status).map_err(|e| e.to_string())?[0];
    if code & !8 != 0 {
        return Err(format!("contact Jacobi kernel status {code}"));
    }
    Ok((delta, code & 8 != 0))
}

/// Apply Jacobi deltas to a disposable candidate. On error the candidate must be dropped.
pub fn apply_contact_delta(
    ctx: &Arc<CudaContext>,
    candidate: &mut CudaSlice<f32>,
    delta: &CudaSlice<f32>,
    capacity: usize,
    active: usize,
) -> Result<(), String> {
    if active > capacity
        || capacity > (u32::MAX / 8) as usize
        || capacity.checked_mul(8) != Some(candidate.len())
        || capacity.checked_mul(3) != Some(delta.len())
    {
        return Err("invalid contact delta buffer extent".into());
    }
    if active == 0 {
        return Ok(());
    }
    let stream = ctx.default_stream();
    let module = ctx
        .load_module(Ptx::from_src(include_str!(
            "../../../kernels/apply_contact_delta.ptx"
        )))
        .map_err(|e| e.to_string())?;
    let kernel = module
        .load_function("apply_contact_delta")
        .map_err(|e| e.to_string())?;
    let mut status = stream.alloc_zeros::<u32>(1).map_err(|e| e.to_string())?;
    let (cap, n) = (capacity as u32, active as u32);
    // SAFETY: validated buffer geometry; each live lane changes its three positions only.
    unsafe {
        stream
            .launch_builder(&kernel)
            .arg(candidate)
            .arg(delta)
            .arg(&mut status)
            .arg(&cap)
            .arg(&n)
            .launch(LaunchConfig::for_num_elems(n))
    }
    .map_err(|e| e.to_string())?;
    if stream.clone_dtoh(&status).map_err(|e| e.to_string())?[0] != 0 {
        return Err("contact candidate contains an invalid corrected position".into());
    }
    Ok(())
}
