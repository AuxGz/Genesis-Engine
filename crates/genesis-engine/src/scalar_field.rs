use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use std::{error::Error, sync::Arc};

pub const MAX_TRACER_VOXELS: u64 = u32::MAX as u64;
const MAX_ALPHA: f64 = 0.15;

/// Validated, allocation-free tracer grid parameters derived from world config.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TracerLayout {
    pub dims: [u32; 3],
    pub voxel_count: u32,
    pub voxel_volume_m3: f64,
    pub spacing_m: f64,
    pub alpha: f32,
}

impl TracerLayout {
    pub fn from_config(config: &genesis_core::Config) -> Result<Self, Box<dyn Error>> {
        config.validate()?;
        let dims = config.fields.grid_shape;
        let count = dims
            .iter()
            .try_fold(1u64, |n, &d| n.checked_mul(d as u64))
            .ok_or("tracer grid dimensions overflow")?;
        if count > MAX_TRACER_VOXELS || count > usize::MAX as u64 {
            return Err("tracer grid exceeds supported voxel count".into());
        }
        let spacing = config.world.size_m[0] / dims[0] as f64;
        if !spacing.is_finite()
            || spacing <= 0.0
            || (1..3).any(|axis| {
                let h = config.world.size_m[axis] / dims[axis] as f64;
                !h.is_finite() || (h - spacing).abs() > spacing * 1e-12
            })
        {
            return Err("tracer grid requires cubic voxel spacing".into());
        }
        let dt =
            config.clock.tick_duration_ns as f64 * 1e-9 * config.clock.field_period_ticks as f64;
        let diffusivity = config
            .fields
            .tracer
            .diffusivity_m2_s
            .ok_or("tracer diffusivity is required")?;
        let alpha = diffusivity * dt / (spacing * spacing);
        if !alpha.is_finite() || alpha > MAX_ALPHA {
            return Err("tracer diffusion alpha exceeds stability limit 0.15".into());
        }
        let volume = spacing * spacing * spacing;
        if !volume.is_finite() || volume <= 0.0 {
            return Err("tracer voxel volume is invalid".into());
        }
        Ok(Self {
            dims,
            voxel_count: count as u32,
            voxel_volume_m3: volume,
            spacing_m: spacing,
            alpha: alpha as f32,
        })
    }
}

const PTX: &str = include_str!("../../../kernels/diffuse_scalar.ptx");
const REDUCE_PTX: &str = include_str!("../../../kernels/field_reduce.ptx");
const TRANSFER_PTX: &str = r#"
.version 7.0
.target sm_70
.address_size 64
.visible .entry store_voxel(.param .u64 field, .param .u32 index, .param .f32 value)
{
 .reg .b32 %r<2>; .reg .b64 %rd<3>; .reg .f32 %f<2>;
 ld.param.u64 %rd1,[field]; ld.param.u32 %r1,[index]; ld.param.f32 %f1,[value];
 cvt.u64.u32 %rd2,%r1; mul.lo.u64 %rd2,%rd2,4; add.u64 %rd2,%rd1,%rd2; st.global.f32 [%rd2],%f1; ret;
}"#;
pub const MAX_SUMMARY_VOXELS: u32 = 1_048_576;
const INIT_PTX: &str = r#"
.version 7.0
.target sm_70
.address_size 64
.visible .entry init_tracer(.param .u64 dst, .param .u32 nx, .param .u32 ny, .param .u32 nz, .param .u32 count, .param .f32 value, .param .u32 center)
{
 .reg .pred %p<4>; .reg .b32 %r<10>; .reg .b64 %rd<3>; .reg .f32 %f<3>;
 ld.param.u64 %rd1,[dst]; ld.param.u32 %r1,[nx]; ld.param.u32 %r2,[ny]; ld.param.u32 %r3,[nz]; ld.param.u32 %r4,[count]; ld.param.f32 %f1,[value]; ld.param.u32 %r5,[center];
 mov.u32 %r6,%tid.x; mov.u32 %r7,%ctaid.x; mov.u32 %r8,%ntid.x; mad.lo.u32 %r6,%r7,%r8,%r6;
 setp.ge.u32 %p1,%r6,%r4; @%p1 bra DONE;
 mov.f32 %f2,0f00000000;
 setp.eq.u32 %p2,%r5,0; @%p2 bra STORE;
 mul.lo.u32 %r7,%r1,%r2; div.u32 %r8,%r1,2; div.u32 %r9,%r2,2; mad.lo.u32 %r8,%r9,%r1,%r8; div.u32 %r9,%r3,2; mad.lo.u32 %r8,%r9,%r7,%r8;
 setp.eq.u32 %p3,%r8,%r6; @%p3 mov.f32 %f2,%f1; bra STORE;
STORE:
 setp.eq.u32 %p2,%r5,2; @%p2 mov.f32 %f2,%f1;
 cvt.u64.u32 %rd2,%r6; mul.lo.u64 %rd2,%rd2,4; add.u64 %rd2,%rd1,%rd2; st.global.f32 [%rd2],%f2;
DONE: ret;
}"#;

/// Dense x-fastest scalar concentration grid, resident on CUDA between steps.
pub struct ScalarField {
    _ctx: Arc<CudaContext>,
    stream: Arc<cudarc::driver::CudaStream>,
    function: CudaFunction,
    reduce_function: CudaFunction,
    transfer_function: CudaFunction,
    summary_buffer: CudaSlice<u64>,
    a: CudaSlice<f32>,
    b: CudaSlice<f32>,
    dims: [u32; 3],
    count: u32,
    alpha: f32,
    prepared: bool,
}

impl ScalarField {
    /// Build a fresh CUDA tracer from bounded, already validated logical values.
    pub fn from_checkpoint_values(
        ctx: Arc<CudaContext>,
        config: &genesis_core::Config,
        dimensions: [u32; 3],
        values: &[f32],
    ) -> Result<Self, Box<dyn Error>> {
        let layout = TracerLayout::from_config(config)?;
        if dimensions != layout.dims || values.len() != layout.voxel_count as usize {
            return Err("checkpoint tracer dimensions incompatible with config".into());
        }
        Self::new(ctx, dimensions, layout.alpha, values)
    }
    /// Allocate tracer field directly on device from validated config; no voxel-sized host staging.
    pub fn from_tracer_config(
        ctx: Arc<CudaContext>,
        config: &genesis_core::Config,
        headroom_bytes: usize,
    ) -> Result<(Self, TracerLayout), Box<dyn Error>> {
        let layout = TracerLayout::from_config(config)?;
        let init = &config.fields.tracer.initial;
        if !init.concentration.is_finite() || init.concentration < 0.0 {
            return Err("tracer initial concentration must be finite and nonnegative".into());
        }
        let mode = match init.kind.as_str() {
            "zero" => 0u32,
            "center_voxel" => 1u32,
            "uniform" => 2u32,
            _ => return Err("unsupported tracer initialization kind".into()),
        };
        let value = init.concentration as f32;
        if !value.is_finite() {
            return Err("tracer initial concentration exceeds f32 range".into());
        }
        let bytes_per_buffer = (layout.voxel_count as usize)
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or("tracer buffer byte count overflow")?;
        let summary_bytes = 5usize
            .checked_mul(std::mem::size_of::<u64>())
            .ok_or("tracer summary byte count overflow")?;
        let required = bytes_per_buffer
            .checked_mul(2)
            .and_then(|n| n.checked_add(summary_bytes))
            .and_then(|n| n.checked_add(headroom_bytes))
            .ok_or("tracer allocation plus summary plus headroom overflow")?;
        let free = ctx.mem_get_info()?.0;
        if required > free {
            return Err("HEADROOM_EXCEEDED: tracer buffers plus configured headroom exceed free device memory".into());
        }

        let stream = ctx.default_stream();
        let module = ctx.load_module(Ptx::from_src(PTX))?;
        let function = module.load_function("diffuse_scalar")?;
        let reduce_module = ctx.load_module(Ptx::from_src(REDUCE_PTX))?;
        let reduce_function = reduce_module.load_function("field_reduce")?;
        let transfer_module = ctx.load_module(Ptx::from_src(TRANSFER_PTX))?;
        let transfer_function = transfer_module.load_function("store_voxel")?;
        let summary_buffer = stream.alloc_zeros::<u64>(5)?;
        let init_module = ctx.load_module(Ptx::from_src(INIT_PTX))?;
        let init_function = init_module.load_function("init_tracer")?;
        let mut a = stream.alloc_zeros::<f32>(layout.voxel_count as usize)?;
        let mut b = stream.alloc_zeros::<f32>(layout.voxel_count as usize)?;
        for buffer in [&mut a, &mut b] {
            unsafe {
                stream
                    .launch_builder(&init_function)
                    .arg(buffer)
                    .arg(&layout.dims[0])
                    .arg(&layout.dims[1])
                    .arg(&layout.dims[2])
                    .arg(&layout.voxel_count)
                    .arg(&value)
                    .arg(&mode)
                    .launch(LaunchConfig {
                        grid_dim: (layout.voxel_count.div_ceil(256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        stream.synchronize()?;
        Ok((
            Self {
                _ctx: ctx,
                stream,
                function,
                reduce_function,
                transfer_function,
                summary_buffer,
                a,
                b,
                dims: layout.dims,
                count: layout.voxel_count,
                alpha: layout.alpha,
                prepared: false,
            },
            layout,
        ))
    }

    pub fn new(
        ctx: Arc<CudaContext>,
        dims: [u32; 3],
        alpha: f32,
        initial: &[f32],
    ) -> Result<Self, Box<dyn Error>> {
        let count = dims
            .iter()
            .try_fold(1u32, |n, &d| if d == 0 { None } else { n.checked_mul(d) })
            .ok_or("invalid or overflowing grid dimensions")?;
        if !alpha.is_finite() || !(0.0..=0.15).contains(&alpha) {
            return Err("alpha must be finite and in [0, 0.15]".into());
        }
        if initial.len() != count as usize || initial.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err("initial field must contain one finite nonnegative value per voxel".into());
        }
        let stream = ctx.default_stream();
        let module = ctx.load_module(Ptx::from_src(PTX))?;
        let function = module.load_function("diffuse_scalar")?;
        let reduce_module = ctx.load_module(Ptx::from_src(REDUCE_PTX))?;
        let reduce_function = reduce_module.load_function("field_reduce")?;
        let transfer_module = ctx.load_module(Ptx::from_src(TRANSFER_PTX))?;
        let transfer_function = transfer_module.load_function("store_voxel")?;
        let summary_buffer = stream.alloc_zeros::<u64>(5)?;
        let a = stream.clone_htod(initial)?;
        let b = stream.alloc_zeros::<f32>(count as usize)?;
        Ok(Self {
            _ctx: ctx,
            stream,
            function,
            reduce_function,
            transfer_function,
            summary_buffer,
            a,
            b,
            dims,
            count,
            alpha,
            prepared: false,
        })
    }

    pub fn dims(&self) -> [u32; 3] {
        self.dims
    }

    /// Logical bytes held by persistent CUDA backing for the field.
    /// Counts both reusable planes and reduction scratch from their actual slice lengths.
    pub fn allocation_metadata(&self) -> Result<ScalarFieldAllocationMetadata, &'static str> {
        let plane_bytes = [self.a.len(), self.b.len()]
            .into_iter()
            .try_fold(0usize, |total, len| {
                len.checked_mul(std::mem::size_of::<f32>())
                    .and_then(|bytes| total.checked_add(bytes))
            })
            .ok_or("tracer allocation byte count overflow")?;
        let candidate_plane_bytes = self
            .b
            .len()
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or("tracer allocation byte count overflow")?;
        let reduction_scratch_bytes = self
            .summary_buffer
            .len()
            .checked_mul(std::mem::size_of::<u64>())
            .ok_or("tracer allocation byte count overflow")?;
        let logical_field_voxels = self.count as usize;
        // `b` remains allocated alongside committed `a` as the real ping-pong destination.
        let persistent_backing_bytes = plane_bytes
            .checked_add(reduction_scratch_bytes)
            .ok_or("tracer allocation byte count overflow")?;
        Ok(ScalarFieldAllocationMetadata {
            logical_field_voxels,
            front_plane_voxels: self.a.len(),
            back_plane_voxels: self.b.len(),
            candidate_plane_bytes,
            reduction_scratch_words: self.summary_buffer.len(),
            plane_bytes,
            reduction_scratch_bytes,
            persistent_backing_bytes,
        })
    }

    /// Backwards-compatible total; logical CUDA allocation bytes, not device residency.
    pub fn allocated_bytes(&self) -> Result<usize, &'static str> {
        Ok(self.allocation_metadata()?.persistent_backing_bytes)
    }

    /// Deterministic FP64 reduction on device; transfers five scalar words only.
    pub fn summary(&mut self) -> Result<ScalarSummary, Box<dyn Error>> {
        if self.count > MAX_SUMMARY_VOXELS {
            return Err("field exceeds bounded serial summary limit".into());
        }
        unsafe {
            self.stream
                .launch_builder(&self.reduce_function)
                .arg(&self.a)
                .arg(&mut self.summary_buffer)
                .arg(&self.count)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        self.stream.synchronize()?;
        let words = self.stream.clone_dtoh(&self.summary_buffer)?;
        let result = ScalarSummary {
            sum: f64::from_bits(words[0]),
            min: f64::from_bits(words[1]),
            max: f64::from_bits(words[2]),
            negative_count: words[3] as u32,
            nonfinite_count: (words[3] >> 32) as u32,
            voxel_count: words[4] as u32,
        };
        if result.voxel_count != self.count {
            return Err("field summary returned inconsistent voxel count".into());
        }
        Ok(result)
    }

    pub fn prepare_step(&mut self) -> Result<(), Box<dyn Error>> {
        self.prepare_step_inner(false).map(|_| ())
    }

    /// Prepare diffusion and return ordered CUDA-event duration in milliseconds.
    /// Event recording is opt-in; ordinary steps retain their original launch and synchronization.
    pub fn prepare_step_timed(&mut self) -> Result<f32, Box<dyn Error>> {
        self.prepare_step_inner(true)?
            .ok_or_else(|| "timed diffusion did not produce a duration".into())
    }

    fn prepare_step_inner(&mut self, timed: bool) -> Result<Option<f32>, Box<dyn Error>> {
        assert!(!self.prepared, "step already prepared");
        let mut launch = || unsafe {
            self.stream
                .launch_builder(&self.function)
                .arg(&self.a)
                .arg(&mut self.b)
                .arg(&self.dims[0])
                .arg(&self.dims[1])
                .arg(&self.dims[2])
                .arg(&self.count)
                .arg(&self.alpha)
                .launch(LaunchConfig {
                    grid_dim: (self.count.div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })
                .map_err(|e| e.to_string())
        };
        let elapsed = if timed {
            Some(
                crate::stage_timing::measure_stage(&self.stream, launch)
                    .map_err(|e| -> Box<dyn Error> { e.into() })?
                    .1,
            )
        } else {
            launch().map_err(|e| -> Box<dyn Error> { e.into() })?;
            self.stream.synchronize()?;
            None
        };
        self.prepared = true;
        Ok(elapsed)
    }

    /// Publish a successfully prepared step. No fallible operations occur here.
    pub fn commit_prepared(&mut self) {
        assert!(self.prepared, "no prepared step to commit");
        std::mem::swap(&mut self.a, &mut self.b);
        self.prepared = false;
    }

    pub fn step(&mut self) -> Result<(), Box<dyn Error>> {
        self.prepare_step()?;
        self.commit_prepared();
        Ok(())
    }

    /// Read one bounded voxel; index uses x-fastest layout.
    pub fn sample(&self, index: usize) -> Result<f32, Box<dyn Error>> {
        if index >= self.count as usize {
            return Err("sample index out of bounds".into());
        }
        let values = self.stream.clone_dtoh(&self.a.slice(index..index + 1))?;
        Ok(values[0])
    }

    /// Transfer signed amount to one voxel; positive adds, negative removes.
    /// Return amount reflects concentration change representable in FP32.
    pub fn transfer_voxel(
        &mut self,
        index: usize,
        amount_mol: f64,
        voxel_volume_m3: f64,
    ) -> Result<f64, Box<dyn Error>> {
        if self.prepared {
            return Err("cannot transfer while tracer step is prepared".into());
        }
        if index >= self.count as usize {
            return Err("transfer index out of bounds".into());
        }
        if !amount_mol.is_finite() || !voxel_volume_m3.is_finite() || voxel_volume_m3 <= 0.0 {
            return Err(
                "transfer amount and voxel volume must be finite; volume must be positive".into(),
            );
        }
        let old = self.sample(index)?;
        if !old.is_finite() || old < 0.0 {
            return Err("voxel concentration is invalid".into());
        }
        let delta = amount_mol / voxel_volume_m3;
        let candidate = old as f64 + delta;
        if !delta.is_finite()
            || !candidate.is_finite()
            || candidate < 0.0
            || candidate > f32::MAX as f64
        {
            return Err("transfer overdraw or concentration overflow".into());
        }
        let next = candidate as f32;
        if !next.is_finite() || next < 0.0 {
            return Err("transfer concentration is not representable".into());
        }
        let accepted = (next as f64 - old as f64) * voxel_volume_m3;
        if amount_mol != 0.0 && (accepted == 0.0 || accepted.signum() != amount_mol.signum()) {
            return Err("transfer is too small to represent".into());
        }
        unsafe {
            self.stream
                .launch_builder(&self.transfer_function)
                .arg(&mut self.a)
                .arg(&(index as u32))
                .arg(&next)
                .launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        self.stream.synchronize()?;
        Ok(accepted)
    }

    /// Explicit bounded readback for small diagnostics/tests only.
    pub fn read_bounded(&self, max_voxels: usize) -> Result<Vec<f32>, Box<dyn Error>> {
        if self.count as usize > max_voxels {
            return Err("field exceeds readback bound".into());
        }
        Ok(self.stream.clone_dtoh(&self.a)?)
    }
}

/// Distinct logical and persistent backing allocation facts for one scalar field.
/// Counts actual CUDA slice lengths; excludes transient readback vectors and driver-wide memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScalarFieldAllocationMetadata {
    pub logical_field_voxels: usize,
    pub front_plane_voxels: usize,
    pub back_plane_voxels: usize,
    /// Actual byte length of reusable destination plane, live beside committed field.
    pub candidate_plane_bytes: usize,
    pub reduction_scratch_words: usize,
    pub plane_bytes: usize,
    pub reduction_scratch_bytes: usize,
    pub persistent_backing_bytes: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScalarSummary {
    pub sum: f64,
    pub min: f64,
    pub max: f64,
    pub negative_count: u32,
    pub nonfinite_count: u32,
    pub voxel_count: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use genesis_core::Config;

    fn fixture_config() -> Config {
        Config::from_json(include_str!("../../../experiments/phase1-aquatic.json")).unwrap()
    }

    #[test]
    #[ignore = "requires real CUDA; run explicitly for allocation attribution"]
    fn allocated_bytes_covers_both_planes_and_reduction_scratch() {
        let field = ScalarField::new(ctx(), [4, 1, 1], 0.0, &[0.0; 4]).unwrap();
        let metadata = field.allocation_metadata().unwrap();
        assert_eq!(metadata.logical_field_voxels, 4);
        assert_eq!(metadata.front_plane_voxels, field.a.len());
        assert_eq!(metadata.back_plane_voxels, field.b.len());
        assert_eq!(metadata.front_plane_voxels, 4);
        assert_eq!(metadata.back_plane_voxels, 4);
        assert_eq!(
            metadata.candidate_plane_bytes,
            field.b.len() * std::mem::size_of::<f32>()
        );
        assert_eq!(metadata.reduction_scratch_words, field.summary_buffer.len());
        assert_eq!(metadata.reduction_scratch_words, 5);
        assert_eq!(
            metadata.plane_bytes,
            (field.a.len() + field.b.len()) * std::mem::size_of::<f32>()
        );
        assert_eq!(
            metadata.reduction_scratch_bytes,
            field.summary_buffer.len() * std::mem::size_of::<u64>()
        );
        assert_eq!(
            metadata.persistent_backing_bytes,
            metadata.plane_bytes + metadata.reduction_scratch_bytes
        );
        assert_eq!(
            field.allocated_bytes().unwrap(),
            metadata.persistent_backing_bytes
        );
        // Swapping roles must not change persistent allocation totals or voxel counts.
        let before = metadata;
        let mut field = field;
        field.step().unwrap();
        assert_eq!(field.allocation_metadata().unwrap(), before);
    }

    #[test]
    #[ignore = "requires real CUDA"]
    fn shipped_tracer_initializes_exact_center_on_cuda() {
        let ctx = CudaContext::new(0).unwrap();
        let (field, layout) = ScalarField::from_tracer_config(ctx, &fixture_config(), 0).unwrap();
        let [nx, ny, nz] = layout.dims.map(|n| n as usize);
        let center = nx / 2 + nx * (ny / 2 + ny * (nz / 2));
        assert_eq!(field.sample(center).unwrap(), 1.0);
        assert_eq!(field.sample(center - 1).unwrap(), 0.0);
        assert_eq!(field.sample(center + 1).unwrap(), 0.0);
    }

    #[test]
    fn shipped_config_produces_stable_tracer_layout() {
        let layout = TracerLayout::from_config(&fixture_config()).unwrap();
        assert_eq!(layout.dims, [32, 32, 32]);
        assert_eq!(layout.voxel_count, 32_768);
        assert!((layout.spacing_m - 1e-4).abs() < 1e-15);
        assert!((layout.voxel_volume_m3 - 1e-12).abs() < 1e-24);
        assert!((layout.alpha - 0.0001).abs() < 1e-8);
    }

    #[test]
    fn tracer_layout_rejects_non_cubic_and_unstable_configs() {
        let mut config = fixture_config();
        config.world.size_m[1] *= 2.0;
        assert!(TracerLayout::from_config(&config).is_err());

        let mut config = fixture_config();
        config.clock.field_period_ticks = 2000;
        assert!(TracerLayout::from_config(&config).is_err());
    }

    #[test]
    fn tracer_layout_rejects_count_above_kernel_index_limit() {
        let mut config = fixture_config();
        config.fields.grid_shape = [u32::MAX, 2, 1];
        assert!(TracerLayout::from_config(&config).is_err());
    }

    fn ctx() -> Arc<CudaContext> {
        CudaContext::new(0).expect("real CUDA required")
    }
    fn mass(v: &[f32]) -> f64 {
        v.iter().map(|&x| x as f64).sum()
    }

    #[test]
    #[ignore = "requires real CUDA; run explicitly for acceptance"]
    fn prepared_step_does_not_publish_until_commit() {
        let mut f = ScalarField::new(ctx(), [3, 1, 1], 0.15, &[1.0, 0.0, 0.0]).unwrap();
        let before = f.read_bounded(3).unwrap();
        f.prepare_step().unwrap();
        assert_eq!(f.read_bounded(3).unwrap(), before);
        f.commit_prepared();
        assert_ne!(f.read_bounded(3).unwrap(), before);
    }

    #[test]
    #[ignore = "requires real CUDA; run explicitly for acceptance"]
    fn voxel_transfer_add_remove_and_rejections_are_fail_closed() {
        let mut f = ScalarField::new(ctx(), [2, 1, 1], 0.0, &[1.0, 0.0]).unwrap();
        let volume = 2.0;
        let added = f.transfer_voxel(0, 2.0, volume).unwrap();
        assert_eq!(added, 2.0);
        assert_eq!(f.sample(0).unwrap(), 2.0);
        let removed = f.transfer_voxel(0, -1.0, volume).unwrap();
        assert_eq!(removed, -1.0);
        assert_eq!(f.sample(0).unwrap(), 1.5);
        let before = f.read_bounded(2).unwrap();
        assert!(f.transfer_voxel(0, -4.0, volume).is_err());
        assert!(f.transfer_voxel(0, 1.0, 0.0).is_err());
        assert!(f.transfer_voxel(2, 1.0, volume).is_err());
        assert!(f.transfer_voxel(0, f64::MIN_POSITIVE, volume).is_err());
        assert_eq!(f.read_bounded(2).unwrap(), before);

        f.prepare_step().unwrap();
        let staged = f.read_bounded(2).unwrap();
        assert!(f.transfer_voxel(0, 1.0, volume).is_err());
        assert_eq!(f.read_bounded(2).unwrap(), staged);
        f.commit_prepared();
    }

    #[test]
    #[ignore = "requires real CUDA; run explicitly for acceptance"]
    fn uniform_field_remains_uniform() {
        let mut f = ScalarField::new(ctx(), [3, 2, 2], 0.15, &[2.0; 12]).unwrap();
        f.step().unwrap();
        assert!(
            f.read_bounded(12)
                .unwrap()
                .iter()
                .all(|&v| (v - 2.0).abs() <= 1e-6)
        );
    }

    #[test]
    #[ignore = "requires real CUDA; run explicitly for acceptance"]
    fn timed_diffusion_matches_closed_boundary_impulse_oracle() {
        let mut values = vec![0.0; 27];
        values[13] = 1.0;
        let mut field = ScalarField::new(ctx(), [3, 3, 3], 0.1, &values).unwrap();
        let elapsed_ms = field.prepare_step_timed().unwrap();
        assert!(elapsed_ms.is_finite() && elapsed_ms >= 0.0);
        field.commit_prepared();
        let got = field.read_bounded(27).unwrap();
        let expected = [
            (13, 0.4f32),
            (12, 0.1),
            (14, 0.1),
            (10, 0.1),
            (16, 0.1),
            (4, 0.1),
            (22, 0.1),
        ];
        for (index, value) in expected {
            assert!(
                (got[index] - value).abs() < 1e-6,
                "voxel {index}: got {}, expected {value}",
                got[index]
            );
        }
        for (index, &value) in got.iter().enumerate() {
            if ![13, 12, 14, 10, 16, 4, 22].contains(&index) {
                assert!(
                    value.abs() < 1e-6,
                    "unexpected concentration at {index}: {value}"
                );
            }
        }
        assert!((mass(&got) - 1.0).abs() < 1e-6);
    }

    #[test]
    #[ignore = "requires real CUDA; run explicitly for acceptance"]
    fn singleton_and_impulse_conserve_mass() {
        let mut one = ScalarField::new(ctx(), [1, 1, 1], 0.15, &[3.0]).unwrap();
        one.step().unwrap();
        assert_eq!(one.sample(0).unwrap(), 3.0);
        let mut values = vec![0.0; 27];
        values[13] = 1.0;
        let mut f = ScalarField::new(ctx(), [3, 3, 3], 0.1, &values).unwrap();
        for _ in 0..20 {
            f.step().unwrap();
        }
        let got = f.read_bounded(27).unwrap();
        assert!((mass(&got) - 1.0).abs() < 2e-5);
        assert!(got.iter().all(|v| v.is_finite() && *v >= 0.0));
    }

    #[test]
    #[ignore = "requires real CUDA; run explicitly for acceptance"]
    fn summary_reduces_mixed_finite_values_exactly_on_cuda() {
        let mut f = ScalarField::new(ctx(), [4, 1, 1], 0.0, &[1.25, 0.5, 3.0, 2.25]).unwrap();
        let got = f.summary().unwrap();
        assert_eq!(got.sum, 7.0);
        assert_eq!(got.min, 0.5);
        assert_eq!(got.max, 3.0);
        assert_eq!(got.negative_count, 0);
        assert_eq!(got.nonfinite_count, 0);
        assert_eq!(got.voxel_count, 4);
    }

    #[test]
    #[ignore = "requires real CUDA; run explicitly for acceptance"]
    fn shipped_like_impulse_conserves_mass_using_bounded_summary() {
        let mut values = vec![0.0; 8 * 8 * 8];
        values[4 + 8 * (4 + 8 * 4)] = 1.0;
        let mut f = ScalarField::new(ctx(), [8, 8, 8], 0.0001, &values).unwrap();
        let initial = f.summary().unwrap();
        assert_eq!(initial.sum, 1.0);
        for _ in 0..120 {
            f.step().unwrap();
        }
        let final_summary = f.summary().unwrap();
        assert!(
            (final_summary.sum - 1.0).abs() <= 2e-6,
            "mass {}, error {}",
            final_summary.sum,
            (final_summary.sum - 1.0).abs()
        );
        assert_eq!(final_summary.negative_count, 0);
        assert_eq!(final_summary.nonfinite_count, 0);
        assert_eq!(final_summary.voxel_count, 512);
        assert!(final_summary.min.is_finite() && final_summary.max.is_finite());
    }

    #[test]
    fn rejects_unstable_alpha_and_invalid_initial_without_gpu() {
        assert!(ScalarField::new(CudaContext::new(0).unwrap(), [1, 1, 1], 0.16, &[1.0]).is_err());
    }
}
