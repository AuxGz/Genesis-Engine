//! Device storage: eight contiguous FP32 planes, indexed by dense particle ordinal.
//! Host metadata resolves handles; particle fields never leave CUDA except explicit inspection.
use cudarc::{
    driver::{CudaContext, CudaFunction, CudaSlice, LaunchConfig, PushKernelArg},
    nvrtc::Ptx,
};
use std::sync::Arc;

#[derive(Clone, Copy)]
pub struct ArenaConfig {
    pub initial_capacity: usize,
    pub max_capacity: usize,
    pub headroom_bytes: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Handle {
    pub slot: u32,
    pub generation: u32,
}
/// Full slot history needed to restore generations of non-live IDs safely.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ArenaSlotLayout {
    pub generations: Vec<u32>,
    pub free: Vec<u32>,
}
struct Slot {
    generation: u32,
    dense: Option<usize>,
}
pub struct ParticleArena {
    ctx: Arc<CudaContext>,
    data: CudaSlice<f32>,
    swap: CudaFunction,
    swap_metadata: CudaFunction,
    overlap_preflight: CudaFunction,
    gravity_update: CudaFunction,
    linear_drag_update: CudaFunction,
    render_pack_kernel: std::cell::OnceCell<CudaFunction>,
    metadata: DeviceMetadata,
    cap: usize,

    cfg: ArenaConfig,
    slots: Vec<Slot>,
    dense: Vec<u32>,
    free: Vec<u32>,
    telemetry: std::cell::Cell<ArenaTelemetry>,
    errors: std::cell::Cell<ArenaErrorTelemetry>,
    poisoned: bool,
    #[cfg(test)]
    fail_next_metadata_allocation: bool,
}
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ArenaTelemetry {
    pub requested_bytes: usize,
    pub reserved_bytes: usize,
    pub used_bytes: usize,
    pub peak_bytes: usize,
    pub h2d_bytes: u64,
    pub d2h_bytes: u64,
    pub d2d_bytes: u64,
    /// Latest successful CUDA-event duration for overlap_preflight; None until measured.
    pub overlap_kernel_ms: Option<f32>,
    pub overlap_kernel_samples: u64,
}
/// Prepared motion holds an exclusive arena borrow, preventing state changes until
/// the staged candidate is committed or dropped.
pub struct StagedBoxMotion<'a> {
    arena: &'a mut ParticleArena,
    data: Option<CudaSlice<f32>>,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArenaErrorTelemetry {
    /// Failed arena operations; diagnostic only, not committed simulation state.
    pub failures: u64,
}
pub const FIELDS: usize = 8;
pub const FIELD_BYTES: usize = 4;
pub const METADATA_PLANES: usize = 3;
pub const METADATA_BYTES: usize = 4;
const TOTAL_PLANES: usize = FIELDS + METADATA_PLANES;

/// Separately allocated stable-handle metadata: slot, generation, flags planes.
pub struct DeviceMetadata {
    data: CudaSlice<u32>,
    capacity: usize,
    ctx: Arc<CudaContext>,
}
impl DeviceMetadata {
    pub fn new(ctx: Arc<CudaContext>, capacity: usize) -> Result<Self, String> {
        if capacity == 0 || capacity > u32::MAX as usize {
            return Err("invalid metadata capacity".into());
        }
        let words = capacity
            .checked_mul(3)
            .ok_or_else(|| "SIZE_OVERFLOW: metadata allocation size overflow".to_string())?;
        let data = ctx
            .default_stream()
            .alloc_zeros(words)
            .map_err(|e| format!("DEVICE_ALLOCATION_FAILED: {e}"))?;
        Ok(Self {
            data,
            capacity,
            ctx,
        })
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn write(
        &mut self,
        index: usize,
        slot: u32,
        generation: u32,
        flags: u32,
    ) -> Result<(), String> {
        if index >= self.capacity {
            return Err("METADATA_BOUNDS: index out of range".into());
        }
        let stream = self.ctx.default_stream();
        for (plane, value) in [slot, generation, flags].iter().enumerate() {
            let offset = plane * self.capacity + index;
            stream
                .memcpy_htod(
                    std::slice::from_ref(value),
                    &mut self.data.slice_mut(offset..offset + 1),
                )
                .map_err(err)?;
        }
        stream.synchronize().map_err(err)
    }
    fn write_batch(
        &mut self,
        slots: &[u32],
        generations: &[u32],
        flags: &[u32],
    ) -> Result<(), String> {
        let count = slots.len();
        if count > self.capacity || generations.len() != count || flags.len() != count {
            return Err("METADATA_BOUNDS: invalid batch length".into());
        }
        let stream = self.ctx.default_stream();
        for (plane, values) in [slots, generations, flags].iter().enumerate() {
            let offset = plane * self.capacity;
            stream
                .memcpy_htod(*values, &mut self.data.slice_mut(offset..offset + count))
                .map_err(err)?;
        }
        stream.synchronize().map_err(err)
    }
    pub fn read(&self, index: usize) -> Result<(u32, u32, u32), String> {
        if index >= self.capacity {
            return Err("METADATA_BOUNDS: index out of range".into());
        }
        let stream = self.ctx.default_stream();
        let mut values = [0u32; 3];
        for (plane, value) in values.iter_mut().enumerate() {
            let offset = plane * self.capacity + index;
            stream
                .memcpy_dtoh(
                    &self.data.slice(offset..offset + 1),
                    std::slice::from_mut(value),
                )
                .map_err(err)?;
        }
        stream.synchronize().map_err(err)?;
        Ok((values[0], values[1], values[2]))
    }
}
pub fn checked_allocation_bytes(cap: usize) -> Result<usize, String> {
    allocation_bytes(cap)
}
pub fn field_offset(field: usize, capacity: usize) -> Option<usize> {
    if field < FIELDS {
        field.checked_mul(capacity)?.checked_mul(FIELD_BYTES)
    } else {
        None
    }
}
fn allocation_bytes(cap: usize) -> Result<usize, String> {
    cap.checked_mul(FIELDS * FIELD_BYTES + METADATA_PLANES * METADATA_BYTES)
        .ok_or_else(|| "SIZE_OVERFLOW: arena allocation size overflow".into())
}
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
impl ParticleArena {
    /// Restore records in their given dense order. Layout includes every historic slot.
    pub fn restore_from_records(
        ctx: Arc<CudaContext>,
        mut cfg: ArenaConfig,
        records: &[crate::checkpoint_entities::EntityRecord],
        layout: ArenaSlotLayout,
    ) -> Result<Self, String> {
        if cfg.initial_capacity == 0
            || records.len() > cfg.max_capacity
            || layout.generations.len() > cfg.max_capacity
        {
            return Err("invalid checkpoint arena dimensions".into());
        }
        let mut dense_by_slot = vec![None; layout.generations.len()];
        for (dense, record) in records.iter().enumerate() {
            let slot = record.handle.slot as usize;
            if record.handle.generation == 0
                || slot >= dense_by_slot.len()
                || layout.generations[slot] != record.handle.generation
                || dense_by_slot[slot].is_some()
                || record
                    .position
                    .iter()
                    .chain(record.velocity.iter())
                    .chain([&record.radius, &record.mass])
                    .any(|v| !v.is_finite())
                || record.radius <= 0.0
                || record.mass <= 0.0
            {
                return Err("invalid checkpoint entity layout or value".into());
            }
            dense_by_slot[slot] = Some(dense);
        }
        if layout.generations.contains(&0) {
            return Err("invalid checkpoint slot generation".into());
        }
        let mut free_seen = vec![false; dense_by_slot.len()];
        for &slot in &layout.free {
            let i = slot as usize;
            if i >= free_seen.len() || free_seen[i] || dense_by_slot[i].is_some() {
                return Err("invalid checkpoint free-slot layout".into());
            }
            free_seen[i] = true;
        }
        if dense_by_slot
            .iter()
            .zip(&free_seen)
            .any(|(d, f)| d.is_none() != *f)
        {
            return Err("checkpoint slot history incomplete".into());
        }
        let count = records.len();
        cfg.initial_capacity = cfg.initial_capacity.max(count);
        let mut arena = Self::new(ctx, cfg)?;
        let mut planes: [Vec<f32>; FIELDS] = std::array::from_fn(|_| Vec::with_capacity(count));
        for r in records {
            for (p, v) in planes.iter_mut().zip(
                r.position
                    .into_iter()
                    .chain(r.velocity)
                    .chain([r.radius, r.mass]),
            ) {
                p.push(v);
            }
        }
        let stream = arena.ctx.default_stream();
        if count > 0 {
            for (field, values) in planes.iter().enumerate() {
                stream
                    .memcpy_htod(
                        values,
                        &mut arena
                            .data
                            .slice_mut(field * arena.cap..field * arena.cap + count),
                    )
                    .map_err(err)?;
            }
        }
        let slots: Vec<u32> = records.iter().map(|r| r.handle.slot).collect();
        let generations: Vec<u32> = records.iter().map(|r| r.handle.generation).collect();
        if count > 0 {
            arena
                .metadata
                .write_batch(&slots, &generations, &vec![0; count])?;
            stream.synchronize().map_err(err)?;
        }
        arena.slots = layout
            .generations
            .iter()
            .enumerate()
            .map(|(i, &generation)| Slot {
                generation,
                dense: dense_by_slot[i],
            })
            .collect();
        arena.dense = slots;
        arena.free = layout.free;
        let mut t = arena.telemetry.get();
        t.h2d_bytes = (count * (FIELDS + METADATA_PLANES) * FIELD_BYTES) as u64;
        t.used_bytes = count * (FIELDS * FIELD_BYTES + METADATA_PLANES * METADATA_BYTES);
        t.peak_bytes = t.peak_bytes.max(t.used_bytes);
        arena.telemetry.set(t);
        Ok(arena)
    }

    pub(crate) fn checkpoint_slots(&self) -> usize {
        self.slots.len()
    }

    pub(crate) fn checkpoint_layout(&self) -> (ArenaSlotLayout, &[u32]) {
        (
            ArenaSlotLayout {
                generations: self.slots.iter().map(|s| s.generation).collect(),
                free: self.free.clone(),
            },
            &self.dense,
        )
    }
    fn allocate(
        ctx: &Arc<CudaContext>,
        cap: usize,
        reserve: usize,
    ) -> Result<CudaSlice<f32>, String> {
        let bytes = allocation_bytes(cap)?;
        let words = cap
            .checked_mul(FIELDS)
            .ok_or_else(|| "SIZE_OVERFLOW: arena allocation size overflow".to_string())?;
        let required = bytes
            .checked_add(reserve)
            .ok_or_else(|| "SIZE_OVERFLOW: reservation size overflow".to_string())?;
        if required > ctx.mem_get_info().map_err(err)?.0 {
            return Err(
                "HEADROOM_EXCEEDED: allocation plus configured headroom exceeds free device memory"
                    .into(),
            );
        }
        ctx.default_stream()
            .alloc_zeros(words)
            .map_err(|e| format!("DEVICE_ALLOCATION_FAILED: {e}"))
    }
    pub fn new(ctx: Arc<CudaContext>, cfg: ArenaConfig) -> Result<Self, String> {
        Self::new_with_allocator(ctx, cfg, Self::allocate)
    }
    fn new_with_allocator<F>(
        ctx: Arc<CudaContext>,
        cfg: ArenaConfig,
        allocate: F,
    ) -> Result<Self, String>
    where
        F: FnOnce(&Arc<CudaContext>, usize, usize) -> Result<CudaSlice<f32>, String>,
    {
        let cap = cfg.initial_capacity;
        if cap == 0 || cap > cfg.max_capacity || cfg.max_capacity > u32::MAX as usize {
            return Err("invalid capacity".into());
        }
        let bytes = allocation_bytes(cap)?;
        let required = bytes
            .checked_add(cfg.headroom_bytes)
            .ok_or_else(|| "SIZE_OVERFLOW: reservation size overflow".to_string())?;
        if required > ctx.mem_get_info().map_err(err)?.0 {
            return Err(
                "HEADROOM_EXCEEDED: allocation plus configured headroom exceeds free device memory"
                    .into(),
            );
        }
        let data = allocate(&ctx, cap, cfg.headroom_bytes)?;
        let metadata = DeviceMetadata::new(ctx.clone(), cap)?;
        let module = ctx
            .load_module(Ptx::from_src(include_str!("../../../kernels/arena.ptx")))
            .map_err(err)?;
        let swap = module.load_function("swap_last").map_err(err)?;
        let swap_metadata = module.load_function("swap_metadata").map_err(err)?;
        let overlap_module = ctx
            .load_module(Ptx::from_src(include_str!("../../../kernels/overlap.ptx")))
            .map_err(err)?;
        let overlap_preflight = overlap_module
            .load_function("overlap_preflight")
            .map_err(err)?;
        let gravity_module = ctx
            .load_module(Ptx::from_src(include_str!("../../../kernels/gravity.ptx")))
            .map_err(err)?;
        let gravity_update = gravity_module
            .load_function("gravity_update")
            .map_err(err)?;
        let drag_module = ctx
            .load_module(Ptx::from_src(include_str!(
                "../../../kernels/linear_drag.ptx"
            )))
            .map_err(err)?;
        let linear_drag_update = drag_module
            .load_function("linear_drag_update")
            .map_err(err)?;
        Ok(Self {
            ctx,
            data,
            swap,
            swap_metadata,
            overlap_preflight,
            gravity_update,
            linear_drag_update,
            render_pack_kernel: std::cell::OnceCell::new(),
            metadata,
            cap,

            cfg,
            slots: vec![],
            dense: vec![],
            free: vec![],
            telemetry: std::cell::Cell::new(ArenaTelemetry {
                requested_bytes: allocation_bytes(cap)?,
                reserved_bytes: allocation_bytes(cap)?,
                peak_bytes: allocation_bytes(cap)?,
                ..Default::default()
            }),
            errors: std::cell::Cell::new(ArenaErrorTelemetry::default()),
            poisoned: false,
            #[cfg(test)]
            fail_next_metadata_allocation: false,
        })
    }
    pub fn len(&self) -> usize {
        self.dense.len()
    }
    pub fn is_empty(&self) -> bool {
        self.dense.is_empty()
    }
    pub fn telemetry(&self) -> ArenaTelemetry {
        self.telemetry.get()
    }
    /// Logical CUDA bytes of the two backing buffers; excludes transient copies.
    pub(crate) fn backing_allocation_bytes(&self) -> [usize; 2] {
        [
            self.data.len() * size_of::<f32>(),
            self.metadata.data.len() * size_of::<u32>(),
        ]
    }
    pub fn capacity(&self) -> usize {
        self.cap
    }

    /// Pack current dense particle geometry into caller-owned CUDA backing.
    /// The buffer contains four floats per particle in dense order, not entity IDs.
    pub fn pack_render_geometry(
        &self,
        graphics: &mut CudaSlice<f32>,
        length_m: f64,
        extent_m: [f64; 3],
    ) -> Result<(), String> {
        self.pack_render_geometry_impl(graphics, length_m, extent_m, false)
            .map(|_| ())
    }

    /// CUDA event milliseconds for the packing launch only. Empty arenas have no sample.
    pub fn pack_render_geometry_timed(
        &self,
        graphics: &mut CudaSlice<f32>,
        length_m: f64,
        extent_m: [f64; 3],
    ) -> Result<Option<f32>, String> {
        self.pack_render_geometry_impl(graphics, length_m, extent_m, true)
    }

    fn pack_render_geometry_impl(
        &self,
        graphics: &mut CudaSlice<f32>,
        length_m: f64,
        extent_m: [f64; 3],
        timed: bool,
    ) -> Result<Option<f32>, String> {
        self.ensure_healthy()?;
        if !Arc::ptr_eq(graphics.context(), &self.ctx) {
            return Err("render buffer must belong to the arena CUDA context".into());
        }
        let range = crate::render_pack::RenderRange::new(self.cap, self.len())?;
        crate::render_pack::validate_buffers(
            &self.data,
            graphics.len(),
            range,
            length_m,
            extent_m,
        )?;
        if self.is_empty() {
            return Ok(None);
        }
        let kernel = if let Some(kernel) = self.render_pack_kernel.get() {
            kernel
        } else {
            let loaded = crate::render_pack::load_render_kernel(&self.ctx)?;
            self.render_pack_kernel.get_or_init(|| loaded)
        };
        let stream = self.ctx.default_stream();
        // SAFETY: ranges and buffers were checked above; kernel and both buffers share this context.
        let mut launch = || unsafe {
            crate::render_pack::launch_render_pack(
                &self.ctx, kernel, &self.data, graphics, range, length_m, extent_m,
            )
        };
        if timed {
            let (_, ms) = crate::stage_timing::measure_stage(&stream, launch)?;
            return Ok(Some(ms));
        }
        launch()?;
        stream.synchronize().map_err(err)?;
        Ok(None)
    }
    #[cfg(windows)]
    pub(crate) fn validate_external_render_geometry(
        &self,
        target: &crate::render_external::ImportedRenderTarget,
        length_m: f64,
        extent_m: [f64; 3],
    ) -> Result<crate::render_pack::RenderRange, String> {
        self.ensure_healthy()?;
        if !Arc::ptr_eq(target.context(), &self.ctx) {
            return Err("external render context mismatch".into());
        }
        let range = crate::render_pack::RenderRange::new(self.cap, self.len())?;
        crate::render_pack::validate_buffers(
            &self.data,
            target.words(),
            range,
            length_m,
            extent_m,
        )?;
        Ok(range)
    }

    #[cfg(windows)]
    pub(crate) unsafe fn pack_external_render_geometry(
        &self,
        target: &mut crate::render_external::ImportedRenderTarget,
        length_m: f64,
        extent_m: [f64; 3],
    ) -> Result<(), String> {
        let range = self.validate_external_render_geometry(target, length_m, extent_m)?;
        if self.is_empty() {
            return Ok(());
        }
        let kernel = if let Some(kernel) = self.render_pack_kernel.get() {
            kernel
        } else {
            let loaded = crate::render_pack::load_render_kernel(&self.ctx)?;
            self.render_pack_kernel.get_or_init(|| loaded)
        };
        // SAFETY: target holds its mapping; caller guarantees CUDA access ownership.
        unsafe {
            crate::render_pack::launch_external_render_pack(
                &self.ctx,
                kernel,
                &self.data,
                target.address(),
                range,
                length_m,
                extent_m,
            )?;
        }
        self.ctx.default_stream().synchronize().map_err(err)
    }

    /// Stage bounded closed-box motion. The source stays committed until publication.
    pub fn prepare_closed_box_motion<'a>(
        &'a mut self,
        dt: f32,
        acceleration: [f32; 3],
        bounds: [[f32; 2]; 3],
    ) -> Result<Option<StagedBoxMotion<'a>>, String> {
        self.ensure_healthy()?;
        // Validate before empty fast path, so invalid requests are always rejected.
        if !dt.is_finite() || dt <= 0.0 || acceleration.iter().any(|v| !v.is_finite()) {
            return Err(
                "dt must be finite and positive; acceleration must be finite in internal units"
                    .into(),
            );
        }
        for (axis, [lo, hi]) in bounds.iter().enumerate() {
            if !lo.is_finite() || !hi.is_finite() || lo >= hi {
                return Err(format!(
                    "axis {axis} bounds must be finite and increasing (internal length units)"
                ));
            }
        }
        if self.is_empty() {
            return Ok(None);
        }
        let data = crate::arena_motion::advance_with_headroom(
            &self.ctx,
            &self.data,
            self.cap,
            self.len(),
            dt,
            acceleration,
            bounds,
            self.cfg.headroom_bytes,
        )?;
        Ok(Some(StagedBoxMotion {
            arena: self,
            data: Some(data),
        }))
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_stokes_motion(
        &mut self,
        stage: &crate::stokes_stage::StokesStage,
        scales: genesis_core::scales::Scales,
        dt_s: f32,
        rho: f32,
        mu: f32,
        gravity: [f32; 3],
        fluid: [f32; 3],
        bounds: [[f32; 2]; 3],
        contact_width: Option<f32>,
        velocity_iteration_budget: u32,
    ) -> Result<Option<StagedBoxMotion<'_>>, String> {
        self.ensure_healthy()?;
        if self.is_empty() {
            return Ok(None);
        }
        let cap = u32::try_from(self.cap).map_err(|_| "arena capacity exceeds CUDA index width")?;
        let live = self.len();
        let mut data = stage
            .prepare_scaled(
                &self.data,
                cap,
                live as u32,
                scales,
                dt_s,
                rho,
                mu,
                gravity,
                fluid,
                self.cfg.headroom_bytes,
            )?
            .into_candidate();
        crate::arena_motion::reflect_candidate(
            &self.ctx,
            &mut data,
            self.cap,
            live,
            bounds,
            self.cfg.headroom_bytes,
        )?;
        if let Some(width) = contact_width.filter(|_| live > 1) {
            let (corrected, mut overlap) = crate::spatial_workspace::prepare_contact_step(
                &self.ctx,
                &data,
                self.cap,
                live,
                width,
                self.cfg.headroom_bytes,
                velocity_iteration_budget,
            )?;
            data = corrected;
            // Rebuild only after a possibly moving correction. A zero net delta is
            // not sufficient evidence: simultaneous corrections can cancel.
            for pass in 0..4 {
                if !overlap {
                    break;
                }
                crate::arena_motion::reflect_candidate(
                    &self.ctx,
                    &mut data,
                    self.cap,
                    live,
                    bounds,
                    self.cfg.headroom_bytes,
                )?;
                if pass == 3 {
                    break;
                }
                let (delta, found) = crate::spatial_workspace::contact_delta_with_headroom(
                    &self.ctx,
                    &data,
                    self.cap,
                    live,
                    width,
                    width * 0.5,
                    self.cfg.headroom_bytes,
                )?;
                overlap = found;
                if overlap {
                    crate::spatial_workspace::apply_contact_delta(
                        &self.ctx, &mut data, &delta, self.cap, live,
                    )?;
                }
            }
        }
        Ok(Some(StagedBoxMotion {
            arena: self,
            data: Some(data),
        }))
    }

    /// Publish is infallible: exclusive borrow guarantees arena state cannot change.
    pub fn commit_closed_box_motion(staged: StagedBoxMotion<'_>) {
        let mut staged = staged;
        staged.arena.data = staged.data.take().expect("staged motion data exists");
    }
    pub fn error_telemetry(&self) -> ArenaErrorTelemetry {
        self.errors.get()
    }
    pub(crate) fn record_failure(&self) {
        let mut errors = self.errors.get();
        errors.failures = errors.failures.saturating_add(1);
        self.errors.set(errors);
    }
    #[cfg(test)]
    pub(crate) fn fail_next_metadata_allocation(&mut self) {
        self.fail_next_metadata_allocation = true;
    }
    fn ensure_healthy(&self) -> Result<(), String> {
        if self.poisoned {
            Err(
                "ARENA_POISONED: device compaction did not complete; arena state is unusable"
                    .into(),
            )
        } else {
            Ok(())
        }
    }
    fn index(&self, h: Handle) -> Result<usize, String> {
        self.ensure_healthy()?;
        self.slots
            .get(h.slot as usize)
            .filter(|s| s.generation == h.generation)
            .and_then(|s| s.dense)
            .ok_or_else(|| "STALE_ENTITY".into())
    }
    fn grow(&mut self) -> Result<(), String> {
        self.ensure_healthy()?;
        let next = self
            .cap
            .checked_mul(2)
            .unwrap_or(self.cfg.max_capacity)
            .min(self.cfg.max_capacity);
        if next <= self.cap {
            return Err("OUT_OF_MEMORY: arena capacity exhausted".into());
        }
        let next_bytes = allocation_bytes(next)?;
        let old_bytes = allocation_bytes(self.cap)?;
        let free = self.ctx.mem_get_info().map_err(err)?.0;
        // mem_get_info free excludes existing arena backing; charge only new allocation and margin.
        let peak = next_bytes
            .checked_add(self.cfg.headroom_bytes)
            .ok_or_else(|| "SIZE_OVERFLOW: growth preflight overflow".to_string())?;
        if peak > free {
            return Err(
                "HEADROOM_EXCEEDED: growth requires temporary old and new allocations".into(),
            );
        }
        let mut new = Self::allocate(&self.ctx, next, self.cfg.headroom_bytes)?;
        #[cfg(test)]
        if self.fail_next_metadata_allocation {
            self.fail_next_metadata_allocation = false;
            return Err(
                "DEVICE_ALLOCATION_FAILED: injected replacement metadata allocation failure".into(),
            );
        }
        let mut new_metadata = DeviceMetadata::new(self.ctx.clone(), next)?;
        let stream = self.ctx.default_stream();
        for i in 0..FIELDS {
            stream
                .memcpy_dtod(
                    &self.data.slice(i * self.cap..i * self.cap + self.len()),
                    &mut new.slice_mut(i * next..i * next + self.len()),
                )
                .map_err(err)?;
            let mut telemetry = self.telemetry.get();
            telemetry.d2d_bytes = telemetry
                .d2d_bytes
                .saturating_add((self.len() * FIELD_BYTES) as u64);
            self.telemetry.set(telemetry);
        }
        for plane in 0..3 {
            stream
                .memcpy_dtod(
                    &self
                        .metadata
                        .data
                        .slice(plane * self.cap..plane * self.cap + self.len()),
                    &mut new_metadata
                        .data
                        .slice_mut(plane * next..plane * next + self.len()),
                )
                .map_err(err)?;
            let mut telemetry = self.telemetry.get();
            telemetry.d2d_bytes = telemetry
                .d2d_bytes
                .saturating_add((self.len() * METADATA_BYTES) as u64);
            self.telemetry.set(telemetry);
        }
        stream.synchronize().map_err(err)?;
        self.data = new;
        self.metadata = new_metadata;
        self.cap = next;

        let mut telemetry = self.telemetry.get();
        telemetry.requested_bytes = next_bytes;
        telemetry.reserved_bytes = next_bytes;
        telemetry.peak_bytes = telemetry
            .peak_bytes
            .max(old_bytes.saturating_add(next_bytes));
        self.telemetry.set(telemetry);
        Ok(())
    }
    pub fn insert(&mut self, p: [f32; 3], v: [f32; 3], r: f32, m: f32) -> Result<Handle, String> {
        self.ensure_healthy()?;
        let fields = [p[0], p[1], p[2], v[0], v[1], v[2], r, m];
        if fields.iter().any(|x| !x.is_finite()) || r <= 0. || m <= 0. {
            return Err("invalid particle".into());
        }
        let idx = self.len();
        if idx == self.cap {
            self.grow()?
        }
        let slot = match self.free.last() {
            Some(&s) => s,
            None => u32::try_from(self.slots.len()).map_err(err)?,
        };
        let stream = self.ctx.default_stream();
        for (i, val) in fields.iter().enumerate() {
            let k = i * self.cap + idx;
            stream
                .memcpy_htod(
                    std::slice::from_ref(val),
                    &mut self.data.slice_mut(k..k + 1),
                )
                .map_err(err)?;
            let mut telemetry = self.telemetry.get();
            telemetry.h2d_bytes = telemetry.h2d_bytes.saturating_add(FIELD_BYTES as u64);
            self.telemetry.set(telemetry);
        }
        stream.synchronize().map_err(err)?;
        let generation = if self.free.is_empty() {
            1
        } else {
            self.slots[slot as usize].generation
        };
        self.metadata.write(idx, slot, generation, 0)?;
        let mut telemetry = self.telemetry.get();
        telemetry.h2d_bytes = telemetry
            .h2d_bytes
            .saturating_add((METADATA_PLANES * METADATA_BYTES) as u64);
        self.telemetry.set(telemetry);
        if self.free.pop().is_none() {
            self.slots.push(Slot {
                generation: 1,
                dense: None,
            })
        }
        self.slots[slot as usize].dense = Some(idx);
        self.dense.push(slot);
        let mut telemetry = self.telemetry.get();
        telemetry.used_bytes = self
            .len()
            .saturating_mul(FIELDS * FIELD_BYTES + METADATA_PLANES * METADATA_BYTES);
        telemetry.peak_bytes = telemetry.peak_bytes.max(telemetry.used_bytes);
        self.telemetry.set(telemetry);
        Ok(Handle {
            slot,
            generation: self.slots[slot as usize].generation,
        })
    }
    /// Populate a fresh, unpublished arena using contiguous plane uploads.
    pub(crate) fn initialize_batch(&mut self, records: &[[f32; 8]]) -> Result<Vec<Handle>, String> {
        self.ensure_healthy()?;
        if !self.is_empty()
            || !self.slots.is_empty()
            || !self.free.is_empty()
            || records.len() > self.cap
        {
            return Err("invalid batch initialization state or length".into());
        }
        if records
            .iter()
            .any(|r| r.iter().any(|v| !v.is_finite()) || r[6] <= 0.0 || r[7] <= 0.0)
        {
            return Err("invalid particle".into());
        }
        let count = records.len();
        let mut planes: [Vec<f32>; FIELDS] = std::array::from_fn(|_| Vec::with_capacity(count));
        for record in records {
            for (plane, value) in planes.iter_mut().zip(record) {
                plane.push(*value);
            }
        }
        let stream = self.ctx.default_stream();
        for (field, values) in planes.iter().enumerate() {
            stream
                .memcpy_htod(
                    values,
                    &mut self
                        .data
                        .slice_mut(field * self.cap..field * self.cap + count),
                )
                .map_err(err)?;
        }
        let slots: Vec<u32> = (0..count)
            .map(|i| u32::try_from(i).map_err(err))
            .collect::<Result<_, _>>()?;
        self.metadata
            .write_batch(&slots, &vec![1; count], &vec![0; count])?;
        let mut telemetry = self.telemetry.get();
        telemetry.h2d_bytes = telemetry
            .h2d_bytes
            .saturating_add((count * (FIELDS + METADATA_PLANES) * FIELD_BYTES) as u64);
        telemetry.used_bytes =
            count.saturating_mul(FIELDS * FIELD_BYTES + METADATA_PLANES * METADATA_BYTES);
        telemetry.peak_bytes = telemetry.peak_bytes.max(telemetry.used_bytes);
        self.telemetry.set(telemetry);
        self.slots = (0..count)
            .map(|i| Slot {
                generation: 1,
                dense: Some(i),
            })
            .collect();
        self.dense = slots.clone();
        Ok(slots
            .into_iter()
            .map(|slot| Handle {
                slot,
                generation: 1,
            })
            .collect())
    }
    /// Diagnostic constant-acceleration integration; no walls, contacts, drag, or buoyancy.
    pub fn advance_unbounded_gravity(
        &mut self,
        dt_internal: f32,
        a: [f32; 3],
    ) -> Result<(), String> {
        self.ensure_healthy()?;
        if !dt_internal.is_finite() || dt_internal <= 0.0 || a.iter().any(|v| !v.is_finite()) {
            return Err("invalid gravity input".into());
        }
        if self.is_empty() {
            return Ok(());
        }
        let cap = u32::try_from(self.cap).map_err(err)?;
        let live = u32::try_from(self.len()).map_err(err)?;
        let [ax, ay, az] = a;
        let stream = self.ctx.default_stream();
        let launch = unsafe {
            stream
                .launch_builder(&self.gravity_update)
                .arg(&mut self.data)
                .arg(&cap)
                .arg(&live)
                .arg(&dt_internal)
                .arg(&ax)
                .arg(&ay)
                .arg(&az)
                .launch(LaunchConfig {
                    grid_dim: (live.saturating_add(255) / 256, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
        };
        if let Err(e) = launch {
            self.poisoned = true;
            return Err(format!("ARENA_POISONED: {e}"));
        }
        if let Err(e) = stream.synchronize() {
            self.poisoned = true;
            return Err(format!("ARENA_POISONED: {e}"));
        }
        Ok(())
    }

    /// Advance exactly one live particle under checked, scaled Stokes parameters.
    /// This diagnostic is unbounded: no walls, contacts, or ordinary Step wiring.
    pub fn advance_single_stokes(
        &mut self,
        dt_internal: f32,
        params: crate::aquatic::StokesParams,
    ) -> Result<(), String> {
        self.ensure_healthy()?;
        if self.len() != 1 {
            return Err("STOKES_REQUIRES_SINGLE_PARTICLE".into());
        }
        if !dt_internal.is_finite()
            || dt_internal <= 0.0
            || !params.tau.is_finite()
            || params.tau <= 0.0
            || params
                .current
                .iter()
                .chain(params.acceleration.iter())
                .any(|v| !v.is_finite())
        {
            return Err("invalid scaled Stokes input".into());
        }
        let cap = u32::try_from(self.cap).map_err(err)?;
        let live = 1u32;
        let [ux, uy, uz] = params.current;
        let [ax, ay, az] = params.acceleration;
        let stream = self.ctx.default_stream();
        let result = unsafe {
            stream
                .launch_builder(&self.linear_drag_update)
                .arg(&mut self.data)
                .arg(&cap)
                .arg(&live)
                .arg(&dt_internal)
                .arg(&params.tau)
                .arg(&ux)
                .arg(&uy)
                .arg(&uz)
                .arg(&ax)
                .arg(&ay)
                .arg(&az)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })
        };
        if let Err(e) = result {
            self.poisoned = true;
            return Err(format!("ARENA_POISONED: {e}"));
        }
        if let Err(e) = stream.synchronize() {
            self.poisoned = true;
            return Err(format!("ARENA_POISONED: {e}"));
        }
        Ok(())
    }

    /// Check candidate sphere against live device-resident spheres. Reads back one result word.
    pub fn overlaps(&self, position: [f32; 3], radius: f32) -> Result<bool, String> {
        self.ensure_healthy()?;
        if position.iter().any(|v| !v.is_finite()) || !radius.is_finite() || radius <= 0.0 {
            return Err("invalid overlap query".into());
        }
        if self.is_empty() {
            return Ok(false);
        }
        let stream = self.ctx.default_stream();
        let mut result = stream.alloc_zeros::<u32>(1).map_err(err)?;
        let capacity = u32::try_from(self.cap).map_err(err)?;
        let live = u32::try_from(self.len()).map_err(err)?;
        let [x, y, z] = position;
        let (_, elapsed_ms) = crate::stage_timing::measure_stage(&stream, || {
            // SAFETY: kernel indexes only [0, live), live <= capacity; result owns one u32.
            unsafe {
                stream
                    .launch_builder(&self.overlap_preflight)
                    .arg(&self.data)
                    .arg(&capacity)
                    .arg(&live)
                    .arg(&x)
                    .arg(&y)
                    .arg(&z)
                    .arg(&radius)
                    .arg(&mut result)
                    .launch(LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (1, 1, 1),
                        shared_mem_bytes: 0,
                    })
            }
            .map_err(err)
        })?;
        let mut value = [0u32; 1];
        stream.memcpy_dtoh(&result, &mut value).map_err(err)?;
        stream.synchronize().map_err(err)?;
        let mut telemetry = self.telemetry.get();
        telemetry.overlap_kernel_ms = Some(elapsed_ms);
        telemetry.overlap_kernel_samples = telemetry.overlap_kernel_samples.saturating_add(1);
        telemetry.d2h_bytes = telemetry.d2h_bytes.saturating_add(METADATA_BYTES as u64);
        self.telemetry.set(telemetry);
        Ok(value[0] != 0)
    }
    pub fn remove(&mut self, h: Handle) -> Result<(), String> {
        let dst = self.index(h)?;
        let src = self.len() - 1;
        if dst != src {
            self.ensure_healthy()?;
            let stream = self.ctx.default_stream();
            let cap = self.cap as u64;
            let d = dst as u64;
            let s = src as u64;
            // SAFETY: a single block copies eight disjoint field words between two verified live ordinals.
            unsafe {
                stream
                    .launch_builder(&self.swap)
                    .arg(&mut self.data)
                    .arg(&cap)
                    .arg(&d)
                    .arg(&s)
                    .launch(LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (8, 1, 1),
                        shared_mem_bytes: 0,
                    })
            }
            .map_err(|e| {
                self.poisoned = true;
                format!("ARENA_POISONED: {e}")
            })?;
            // Mirror swap-remove in metadata planes before updating host mappings.
            unsafe {
                stream
                    .launch_builder(&self.swap_metadata)
                    .arg(&mut self.metadata.data)
                    .arg(&cap)
                    .arg(&d)
                    .arg(&s)
                    .launch(LaunchConfig {
                        grid_dim: (1, 1, 1),
                        block_dim: (3, 1, 1),
                        shared_mem_bytes: 0,
                    })
            }
            .map_err(|e| {
                self.poisoned = true;
                format!("ARENA_POISONED: {e}")
            })?;
            let mut telemetry = self.telemetry.get();
            telemetry.d2d_bytes = telemetry
                .d2d_bytes
                .saturating_add((TOTAL_PLANES * FIELD_BYTES) as u64);
            self.telemetry.set(telemetry);
            stream.synchronize().map_err(|e| {
                self.poisoned = true;
                format!("ARENA_POISONED: {e}")
            })?;
            let moved = self.dense[src];
            self.slots[moved as usize].dense = Some(dst);
        }
        self.dense.swap_remove(dst);
        let mut telemetry = self.telemetry.get();
        telemetry.used_bytes = self
            .len()
            .saturating_mul(FIELDS * FIELD_BYTES + METADATA_PLANES * METADATA_BYTES);
        self.telemetry.set(telemetry);
        let e = &mut self.slots[h.slot as usize];
        e.dense = None;
        if let Some(n) = e.generation.checked_add(1) {
            e.generation = n;
            self.free.push(h.slot)
        }
        Ok(())
    }
    pub fn metadata(&self, h: Handle) -> Result<(u32, u32, u32), String> {
        let idx = self.index(h)?;
        self.metadata.read(idx)
    }
    pub fn read_velocity(&self, h: Handle) -> Result<[f32; 3], String> {
        let idx = self.index(h)?;
        let stream = self.ctx.default_stream();
        let mut xyz = [0.0; 3];
        for (axis, value) in xyz.iter_mut().enumerate() {
            let offset = (axis + 3) * self.cap + idx;
            stream
                .memcpy_dtoh(
                    &self.data.slice(offset..offset + 1),
                    std::slice::from_mut(value),
                )
                .map_err(err)?;
        }
        stream.synchronize().map_err(err)?;
        let mut telemetry = self.telemetry.get();
        telemetry.d2h_bytes = telemetry.d2h_bytes.saturating_add((3 * FIELD_BYTES) as u64);
        self.telemetry.set(telemetry);
        Ok(xyz)
    }
    pub(crate) fn capture_live_records(
        &self,
        limit: usize,
    ) -> Result<Vec<crate::checkpoint_entities::EntityRecord>, String> {
        self.ensure_healthy()?;
        let count = limit.min(self.len());
        if count == 0 {
            return Ok(Vec::new());
        }
        let stream = self.ctx.default_stream();
        let mut planes: [Vec<f32>; FIELDS] = std::array::from_fn(|_| vec![0.0; count]);
        for (field, plane) in planes.iter_mut().enumerate() {
            stream
                .memcpy_dtoh(
                    &self.data.slice(field * self.cap..field * self.cap + count),
                    plane,
                )
                .map_err(err)?;
        }
        stream.synchronize().map_err(err)?;
        let mut telemetry = self.telemetry.get();
        telemetry.d2h_bytes = telemetry
            .d2h_bytes
            .saturating_add((count * FIELDS * FIELD_BYTES) as u64);
        self.telemetry.set(telemetry);
        Ok((0..count)
            .map(|index| {
                let slot = self.dense[index];
                let metadata = &self.slots[slot as usize];
                crate::checkpoint_entities::EntityRecord {
                    handle: Handle {
                        slot,
                        generation: metadata.generation,
                    },
                    position: [planes[0][index], planes[1][index], planes[2][index]],
                    velocity: [planes[3][index], planes[4][index], planes[5][index]],
                    radius: planes[6][index],
                    mass: planes[7][index],
                }
            })
            .collect())
    }

    pub(crate) fn inspect_live_record(
        &self,
        handle: Handle,
    ) -> Result<crate::checkpoint_entities::EntityRecord, String> {
        self.ensure_healthy()?;
        let index = self.index(handle)?;
        let stream = self.ctx.default_stream();
        let mut fields = [0.0; FIELDS];
        for (field, value) in fields.iter_mut().enumerate() {
            let offset = field * self.cap + index;
            stream
                .memcpy_dtoh(
                    &self.data.slice(offset..offset + 1),
                    std::slice::from_mut(value),
                )
                .map_err(err)?;
        }
        stream.synchronize().map_err(err)?;
        let mut telemetry = self.telemetry.get();
        telemetry.d2h_bytes = telemetry
            .d2h_bytes
            .saturating_add((FIELDS * FIELD_BYTES) as u64);
        self.telemetry.set(telemetry);
        Ok(crate::checkpoint_entities::EntityRecord {
            handle,
            position: [fields[0], fields[1], fields[2]],
            velocity: [fields[3], fields[4], fields[5]],
            radius: fields[6],
            mass: fields[7],
        })
    }

    pub fn read_position(&self, h: Handle) -> Result<[f32; 3], String> {
        let idx = self.index(h)?;
        let stream = self.ctx.default_stream();
        let mut xyz = [0.; 3];
        for (i, v) in xyz.iter_mut().enumerate() {
            let k = i * self.cap + idx;
            stream
                .memcpy_dtoh(&self.data.slice(k..k + 1), std::slice::from_mut(v))
                .map_err(err)?;
            let mut telemetry = self.telemetry.get();
            telemetry.d2h_bytes = telemetry.d2h_bytes.saturating_add(FIELD_BYTES as u64);
            self.telemetry.set(telemetry);
        }
        stream.synchronize().map_err(err)?;
        let mut metadata = [0u32; METADATA_PLANES];
        for (plane, value) in metadata.iter_mut().enumerate() {
            stream
                .memcpy_dtoh(
                    &self
                        .metadata
                        .data
                        .slice(plane * self.cap + idx..plane * self.cap + idx + 1),
                    std::slice::from_mut(value),
                )
                .map_err(err)?;
        }
        stream.synchronize().map_err(err)?;
        let mut telemetry = self.telemetry.get();
        telemetry.d2h_bytes = telemetry
            .d2h_bytes
            .saturating_add((METADATA_PLANES * METADATA_BYTES) as u64);
        self.telemetry.set(telemetry);
        Ok(xyz)
    }
}

#[cfg(test)]
mod allocation_failure_tests {
    use super::*;

    #[test]
    #[ignore = "requires exclusive real CUDA; run explicitly for measurements"]
    fn measure_packing_at_100k_and_1m() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        let mut config: genesis_core::Config =
            serde_json::from_str(include_str!("../../../experiments/phase1-aquatic.json")).unwrap();
        for count in [100_000, 1_000_000] {
            config.particles.count = count;
            let (arena, ids) =
                crate::seeded_world::initialize_with_context(&config, ctx.clone(), 0).unwrap();
            assert_eq!(arena.len(), count as usize);
            assert_eq!(ids.len(), arena.len());
            let mut output = stream.alloc_zeros::<f32>(arena.len() * 4).unwrap();
            let length = config.scales.length_m;
            let extent = config.world.size_m;
            arena
                .pack_render_geometry(&mut output, length, extent)
                .unwrap();
            for sample in 1..=3 {
                let wall = std::time::Instant::now();
                let ms = arena
                    .pack_render_geometry_timed(&mut output, length, extent)
                    .unwrap()
                    .unwrap();
                let timed_wall_ns = wall.elapsed().as_nanos();
                let wall = std::time::Instant::now();
                arena
                    .pack_render_geometry(&mut output, length, extent)
                    .unwrap();
                let plain_wall_ns = wall.elapsed().as_nanos();
                assert!(ms.is_finite() && ms >= 0.);
                println!(
                    "PACK active={count} sample={sample} cuda_event_ms={ms} timed_wall_ns={timed_wall_ns} plain_wall_ns={plain_wall_ns} output_bytes={}",
                    output.len() * size_of::<f32>()
                );
            }
        }
    }

    #[test]
    #[ignore = "requires real CUDA; run explicitly for acceptance"]
    fn packs_actual_arena_before_and_after_committed_motion() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        let mut arena = ParticleArena::new(
            ctx,
            ArenaConfig {
                initial_capacity: 2,
                max_capacity: 2,
                headroom_bytes: 0,
            },
        )
        .unwrap();
        arena.insert([2., 3., 4.], [2., 0., 0.], 0.5, 1.).unwrap();
        let mut out = stream.clone_htod(&[-99f32; 8]).unwrap();
        let mut short = stream.alloc_zeros::<f32>(3).unwrap();
        assert!(arena.render_pack_kernel.get().is_none());
        assert!(
            arena
                .pack_render_geometry(&mut short, 0.5, [2., 4., 8.])
                .is_err()
        );
        assert!(arena.render_pack_kernel.get().is_none());
        arena
            .pack_render_geometry(&mut out, 0.5, [2., 4., 8.])
            .unwrap();
        let first = stream.clone_dtoh(&out).unwrap();
        assert!(arena.render_pack_kernel.get().is_some());
        let timing = arena
            .pack_render_geometry_timed(&mut out, 0.5, [2., 4., 8.])
            .unwrap()
            .unwrap();
        assert!(timing.is_finite() && timing >= 0.);
        assert_eq!(stream.clone_dtoh(&out).unwrap(), first);
        println!(
            "CUDA arena packing event: {timing} ms; active={}",
            arena.len()
        );
        assert_eq!(
            first,
            [0.125, 0.1875, 0.25, 0.03125, -99., -99., -99., -99.]
        );
        arena.advance_unbounded_gravity(0.5, [0.; 3]).unwrap();
        arena
            .pack_render_geometry(&mut out, 0.5, [2., 4., 8.])
            .unwrap();
        let second = stream.clone_dtoh(&out).unwrap();
        assert_eq!(
            second,
            [0.1875, 0.1875, 0.25, 0.03125, -99., -99., -99., -99.]
        );
    }

    #[test]
    #[ignore = "requires real CUDA; run explicitly for acceptance"]
    fn restore_preserves_dense_order_and_stale_generation() {
        let ctx = CudaContext::new(0).unwrap();
        let cfg = ArenaConfig {
            initial_capacity: 1,
            max_capacity: 8,
            headroom_bytes: 0,
        };
        let mut arena = ParticleArena::new(ctx.clone(), cfg).unwrap();
        let first = arena.insert([1.; 3], [0.; 3], 0.25, 1.0).unwrap();
        let removed = arena.insert([2.; 3], [0.; 3], 0.5, 2.0).unwrap();
        let last = arena.insert([3.; 3], [0.1; 3], 0.75, 3.0).unwrap();
        arena.remove(removed).unwrap();
        let records = arena.capture_live_records(2).unwrap();
        let (layout, order) = arena.checkpoint_layout();
        assert_eq!(order, &[first.slot, last.slot]);
        let mut invalid = layout.clone();
        invalid.free.clear();
        assert!(ParticleArena::restore_from_records(ctx.clone(), cfg, &records, invalid).is_err());
        let mut restored = ParticleArena::restore_from_records(ctx, cfg, &records, layout).unwrap();
        let got = restored.capture_live_records(2).unwrap();
        assert_eq!(
            crate::checkpoint_entities::encode(&got).unwrap(),
            crate::checkpoint_entities::encode(&records).unwrap()
        );
        assert_eq!(restored.checkpoint_layout().1, order);
        assert!(restored.read_position(removed).is_err());
        let replacement = restored.insert([8.; 3], [0.; 3], 0.25, 1.0).unwrap();
        assert_eq!(replacement.slot, removed.slot);
        assert!(replacement.generation > removed.generation);
    }

    #[test]
    #[ignore = "requires real CUDA; run explicitly for acceptance"]
    fn capture_live_records_returns_bounded_live_entities_after_compaction() {
        let ctx = CudaContext::new(0).expect("CUDA device required");
        let mut arena = ParticleArena::new(
            ctx,
            ArenaConfig {
                initial_capacity: 1,
                max_capacity: 8,
                headroom_bytes: 0,
            },
        )
        .expect("arena");
        let first = arena
            .insert([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], 0.25, 10.0)
            .unwrap();
        let removed = arena
            .insert([7.0, 8.0, 9.0], [1.0, 2.0, 3.0], 0.5, 20.0)
            .unwrap();
        let survivor = arena
            .insert([11.0, 12.0, 13.0], [7.0, 8.0, 9.0], 0.75, 30.0)
            .unwrap();
        arena.remove(removed).unwrap();

        let records = arena.capture_live_records(1).unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].handle, first);
        assert_eq!(records[0].radius, 0.25);
        assert_eq!(records[0].mass, 10.0);
        let records = arena.capture_live_records(usize::MAX).unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(records[1].handle, survivor);
        assert_eq!(records[1].position, [11.0, 12.0, 13.0]);
        assert_eq!(records[1].velocity, [7.0, 8.0, 9.0]);
        assert_eq!(records[1].radius, 0.75);
        assert_eq!(records[1].mass, 30.0);
    }

    #[test]
    #[ignore = "requires real CUDA; run explicitly for acceptance"]
    fn initial_allocation_preflight_and_retry() {
        let ctx = CudaContext::new(0).expect("CUDA device required");
        let cfg = ArenaConfig {
            initial_capacity: 1,
            max_capacity: 2,
            headroom_bytes: 0,
        };
        let calls = std::cell::Cell::new(0);
        let error = ParticleArena::new_with_allocator(ctx.clone(), cfg, |_, _, _| {
            calls.set(calls.get() + 1);
            Err("INJECTED_INITIAL_ALLOCATION_FAILURE".into())
        })
        .err()
        .expect("injected allocator error");
        assert_eq!(error, "INJECTED_INITIAL_ALLOCATION_FAILURE");
        assert_eq!(calls.get(), 1);

        let calls = std::cell::Cell::new(0);
        let error = ParticleArena::new_with_allocator(
            ctx.clone(),
            ArenaConfig {
                headroom_bytes: usize::MAX,
                ..cfg
            },
            |_, _, _| {
                calls.set(calls.get() + 1);
                Err("unexpected allocator invocation".into())
            },
        )
        .err()
        .expect("headroom overflow rejected");
        assert!(error.starts_with("SIZE_OVERFLOW:"), "{error}");
        assert_eq!(calls.get(), 0);

        let calls = std::cell::Cell::new(0);
        let error = ParticleArena::new_with_allocator(
            ctx.clone(),
            ArenaConfig {
                max_capacity: 0,
                ..cfg
            },
            |_, _, _| {
                calls.set(calls.get() + 1);
                Err("unexpected allocator invocation".into())
            },
        )
        .err()
        .expect("invalid cap rejected");
        assert_eq!(error, "invalid capacity");
        assert_eq!(calls.get(), 0);

        let arena = ParticleArena::new(ctx, cfg).expect("real CUDA allocation retry");
        assert_eq!(arena.capacity(), 1);
    }

    #[test]
    #[ignore = "requires real CUDA; run explicitly for acceptance"]
    fn second_growth_allocation_failure_preserves_state_and_retry_succeeds() {
        let ctx = CudaContext::new(0).expect("CUDA device required");
        let mut arena = ParticleArena::new(
            ctx,
            ArenaConfig {
                initial_capacity: 1,
                max_capacity: 2,
                headroom_bytes: 0,
            },
        )
        .expect("initial allocation");
        let first = arena
            .insert([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], 0.5, 2.0)
            .expect("first insert");
        assert_eq!(arena.read_position(first).unwrap(), [1.0, 2.0, 3.0]);
        assert_eq!(
            arena.metadata(first).unwrap(),
            (first.slot, first.generation, 0)
        );
        let before = arena.telemetry();

        arena.fail_next_metadata_allocation = true;
        let error = arena
            .insert([7.0, 8.0, 9.0], [0.0; 3], 1.0, 1.0)
            .expect_err("injected replacement allocation failure");
        assert!(error.starts_with("DEVICE_ALLOCATION_FAILED:"), "{error}");
        assert_eq!(arena.capacity(), 1);
        assert_eq!(arena.len(), 1);
        assert_eq!(arena.telemetry(), before);
        assert_eq!(arena.read_position(first).unwrap(), [1.0, 2.0, 3.0]);
        assert_eq!(
            arena.metadata(first).unwrap(),
            (first.slot, first.generation, 0)
        );

        let second = arena
            .insert([7.0, 8.0, 9.0], [0.0; 3], 1.0, 1.0)
            .expect("retry after one-shot failure");
        assert_eq!(arena.capacity(), 2);
        assert_eq!(arena.len(), 2);
        assert_eq!(arena.read_position(first).unwrap(), [1.0, 2.0, 3.0]);
        assert_eq!(
            arena.metadata(first).unwrap(),
            (first.slot, first.generation, 0)
        );
        assert_eq!(arena.read_position(second).unwrap(), [7.0, 8.0, 9.0]);
        assert_eq!(
            arena.metadata(second).unwrap(),
            (second.slot, second.generation, 0)
        );
    }
}
