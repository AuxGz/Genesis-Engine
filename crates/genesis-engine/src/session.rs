use crate::allocation_ledger::{AllocationId, AllocationLedger, ScratchClass};
use crate::{
    budget::{Budget, BudgetRequest, DeviceScratch},
    clock::GpuClock,
};
use cudarc::driver::{CudaContext, CudaSlice};
use genesis_core::{Config, command::*, scales::Scales};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
    time::Instant,
};
struct World {
    arena: crate::arena::ParticleArena,
    scratch: DeviceScratch,
    scratch_budget: Budget,
    clock: GpuClock,
    tick: u64,
    rev: u64,
    state: &'static str,
    dt: u64,
    field_period_ticks: u64,
    field_due_count: u64,
    tracer: crate::scalar_field::ScalarField,
    extent_m: [f64; 3],
    scales: Scales,
    config: Config,
    checkpoint_config: Value,
    checkpoint_audit: Vec<Value>,
    seeded: bool,
    tracer_layout: crate::scalar_field::TracerLayout,
    particle_motion_mode: bool,
    stokes: Option<crate::stokes_stage::StokesStage>,
    contact_width: Option<f32>,
}
impl World {
    /// One staged gravity/reflection tick with scheduled tracer publication.
    fn particle_motion_tick(&mut self, use_session_mode: bool) -> Result<(), Failure> {
        let dt_s = self.dt as f64 * 1e-9;
        let dt = self
            .scales
            .time(dt_s)
            .map_err(|e| (e.code(), e.to_string()))?;
        let acceleration = self.config.world.gravity_m_s2.map(|g| {
            self.scales
                .acceleration(g)
                .map_err(|e| (e.code(), e.to_string()))
        });
        let acceleration = acceleration
            .map(|v| v)
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?;
        let acceleration = [acceleration[0], acceleration[1], acceleration[2]];
        let bounds = self
            .extent_m
            .map(|extent| {
                let hi = self
                    .scales
                    .length(extent)
                    .map_err(|e| (e.code(), e.to_string()))?;
                Ok::<_, Failure>([0.0, hi])
            })
            .into_iter()
            .collect::<Result<Vec<_>, _>>()?;
        let bounds = [bounds[0], bounds[1], bounds[2]];
        let tick = self.tick;
        let next_due = tick
            .checked_div(self.field_period_ticks)
            .and_then(|period| period.checked_add(1))
            .and_then(|period| period.checked_mul(self.field_period_ticks))
            .ok_or(("LIMIT_EXCEEDED", "field schedule tick overflow".into()))?;
        let due = tick.checked_add(1) == Some(next_due);
        fn narrow(x: f64) -> Result<f32, Failure> {
            let y = x as f32;
            if !y.is_finite() || (x != 0.0 && y == 0.0) {
                return Err((
                    "INVALID_ARGUMENT",
                    "Stokes config outside FP32 SI range".into(),
                ));
            }
            Ok(y)
        }
        fn vector(x: [f64; 3]) -> Result<[f32; 3], Failure> {
            Ok([narrow(x[0])?, narrow(x[1])?, narrow(x[2])?])
        }
        let motion = match self.stokes.as_ref().filter(|_| use_session_mode) {
            Some(stage) => {
                let f = &self.config.world.fluid;
                self.arena.prepare_stokes_motion(
                    stage,
                    self.scales,
                    narrow(dt_s)?,
                    narrow(f.density_kg_m3)?,
                    narrow(f.dynamic_viscosity_pa_s)?,
                    vector(self.config.world.gravity_m_s2)?,
                    vector(f.velocity_m_s)?,
                    bounds,
                    self.contact_width,
                    self.config.contact_solver.velocity_iteration_budget,
                )
            }
            None => self
                .arena
                .prepare_closed_box_motion(dt, acceleration, bounds),
        }
        .map_err(|e| ("GPU_ERROR", e))?;
        if due {
            self.tracer
                .prepare_step()
                .map_err(|e| ("GPU_ERROR", e.to_string()))?;
        }
        let committed_tick = self.clock.step(1).map_err(|e| ("GPU_ERROR", e))?;
        if let Some(motion) = motion {
            crate::arena::ParticleArena::commit_closed_box_motion(motion);
        }
        if due {
            self.tracer.commit_prepared();
            self.field_due_count += 1;
        }
        self.tick = committed_tick;
        Ok(())
    }
}
pub struct Owner {
    #[cfg(windows)]
    checkpoint_root: Option<checkpoint_io::TrustedRoot>,
    ctx: Arc<CudaContext>,
    worlds: BTreeMap<String, World>,
    scratch_ledger: Arc<Mutex<AllocationLedger>>,
    next: u64,
    pub audit: Vec<Value>,
}
type Failure = (&'static str, String);

/// Identity of the committed state used to populate a device render buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderFrameStamp {
    pub tick: u64,
    pub revision: u64,
    pub active_particles: usize,
}

fn tracer_voxel_index(
    position_m: &[f64; 3],
    extent_m: [f64; 3],
    dims: [u32; 3],
    spacing_m: f64,
) -> Option<usize> {
    if !spacing_m.is_finite()
        || spacing_m <= 0.0
        || position_m
            .iter()
            .enumerate()
            .any(|(i, p)| !p.is_finite() || *p < 0.0 || *p > extent_m[i])
    {
        return None;
    }
    let idx = |v: f64, extent: f64, n: u32| {
        if v == extent {
            n - 1
        } else {
            (v / spacing_m).floor() as u32
        }
    };
    let (nx, ny, nz) = (dims[0], dims[1], dims[2]);
    let (x, y, z) = (
        idx(position_m[0], extent_m[0], nx),
        idx(position_m[1], extent_m[1], ny),
        idx(position_m[2], extent_m[2], nz),
    );
    Some(x as usize + nx as usize * (y as usize + ny as usize * z as usize))
}
impl Owner {
    /// Allocate a reusable local render target on the owner's CUDA context.
    /// This backing is not imported or shared with graphics APIs.
    pub fn allocate_local_render_target(
        &self,
        particle_capacity: usize,
    ) -> Result<CudaSlice<f32>, String> {
        let words = particle_capacity
            .checked_mul(4)
            .filter(|n| *n != 0)
            .ok_or("invalid render capacity")?;
        words
            .checked_mul(size_of::<f32>())
            .ok_or("render allocation byte overflow")?;
        self.ctx
            .default_stream()
            .alloc_zeros(words)
            .map_err(|error| error.to_string())
    }

    /// Publish current committed geometry without a particle readback.
    /// This in-process API does not expose buffer handles through CLI or MCP.
    pub fn pack_committed_render_frame(
        &self,
        id: &str,
        expected_revision: u64,
        output: &mut CudaSlice<f32>,
    ) -> Result<RenderFrameStamp, String> {
        let world = self.worlds.get(id).ok_or("unknown render session")?;
        if world.rev != expected_revision {
            return Err("render session revision changed".into());
        }
        if !matches!(world.state, "READY" | "PAUSED") {
            return Err("session has no readable committed render state".into());
        }
        world
            .arena
            .pack_render_geometry(output, world.scales.length_m, world.extent_m)?;
        Ok(RenderFrameStamp {
            tick: world.tick,
            revision: world.rev,
            active_particles: world.arena.len(),
        })
    }

    /// Import a local Vulkan render target into the context that owns the worlds.
    ///
    /// # Safety
    /// The Win32 handle must refer to a live OPAQUE_WIN32 Vulkan buffer on this
    /// CUDA adapter, bound at offset zero. Sizes and dedicated flag must match
    /// the allocation, which must outlive the returned mapping.
    #[cfg(windows)]
    pub unsafe fn import_vulkan_render_target(
        &self,
        handle: std::fs::File,
        vulkan_adapter_uuid: [u8; 16],
        allocation_bytes: u64,
        logical_bytes: usize,
        dedicated: bool,
    ) -> Result<crate::render_external::ImportedRenderTarget, String> {
        let cuda_uuid = self.ctx.uuid().map_err(|error| error.to_string())?;
        if cuda_uuid.bytes.map(|byte| byte as u8) != vulkan_adapter_uuid {
            return Err("Vulkan render adapter differs from the simulation CUDA adapter".into());
        }
        unsafe {
            crate::render_external::ImportedRenderTarget::import(
                self.ctx.clone(),
                handle,
                allocation_bytes,
                logical_bytes,
                dedicated,
            )
        }
    }

    /// Read the stamp for a particular committed revision without reading particle data.
    #[cfg(windows)]
    pub fn committed_render_stamp(
        &self,
        id: &str,
        expected_revision: u64,
    ) -> Result<RenderFrameStamp, String> {
        let world = self.worlds.get(id).ok_or("unknown render session")?;
        if world.rev != expected_revision {
            return Err("render session revision changed".into());
        }
        if !matches!(world.state, "READY" | "PAUSED") {
            return Err("session has no readable committed render state".into());
        }
        Ok(RenderFrameStamp {
            tick: world.tick,
            revision: world.rev,
            active_particles: world.arena.len(),
        })
    }

    /// Validate metadata and buffer capacity without writing or waiting on GPU semaphores.
    #[cfg(windows)]
    pub fn validate_external_frame(
        &self,
        id: &str,
        expected_revision: u64,
        target: &crate::render_external::ImportedRenderTarget,
    ) -> Result<RenderFrameStamp, String> {
        let stamp = self.committed_render_stamp(id, expected_revision)?;
        let world = &self.worlds[id];
        world.arena.validate_external_render_geometry(
            target,
            world.scales.length_m,
            world.extent_m,
        )?;
        Ok(stamp)
    }

    /// Pack directly from committed arena state into the imported Vulkan backing.
    ///
    /// # Safety
    /// The caller must complete Vulkan's release to external ownership and
    /// acquire CUDA access before calling. Vulkan must not access the buffer
    /// until the caller completes the matching handoff after this call succeeds.
    #[cfg(windows)]
    pub unsafe fn pack_committed_external_frame(
        &self,
        id: &str,
        expected_revision: u64,
        target: &mut crate::render_external::ImportedRenderTarget,
    ) -> Result<RenderFrameStamp, String> {
        let stamp = self.validate_external_frame(id, expected_revision, target)?;
        let world = self.worlds.get(id).ok_or("unknown render session")?;
        unsafe {
            world.arena.pack_external_render_geometry(
                target,
                world.scales.length_m,
                world.extent_m,
            )?;
        }
        Ok(stamp)
    }

    /// Capture one committed live session as a bounded, checksummed logical bundle.
    /// File publication and restoring into a new session are separate operations.
    pub fn capture_checkpoint(&self, id: &str) -> Result<Vec<u8>, String> {
        use genesis_core::checkpoint_container as container;
        const LIMIT: usize = 16 * 1024 * 1024;
        let world = self.worlds.get(id).ok_or("unknown session")?;
        if !matches!(world.state, "READY" | "PAUSED") {
            return Err("checkpoint capture requires a committed ready or paused session".into());
        }
        let count = world.arena.len();
        if world.arena.checkpoint_slots() > crate::checkpoint_entities::MAX_ENTITY_RECORDS {
            return Err("too many entities to capture".into());
        }
        let entity_bytes = count
            .checked_mul(40)
            .and_then(|n| n.checked_add(4))
            .ok_or("entity size overflow")?;
        let mode = if world.contact_width.is_some() {
            "stokes_position_contacts"
        } else if world.stokes.is_some() {
            "stokes_reflection"
        } else if world.particle_motion_mode {
            "gravity_reflection"
        } else {
            "static"
        };
        let (slots, dense_slots) = world.arena.checkpoint_layout();
        let config_hash = container::digest(
            &serde_json::to_vec(&world.checkpoint_config).map_err(|e| e.to_string())?,
        );
        let event = serde_json::to_vec(
            &json!({"version":2,"mode":mode,"state":world.state,"revision":world.rev,
            "field_period_ticks":world.field_period_ticks,"field_due_count":world.field_due_count,
            "slots":slots,"dense_slots":dense_slots,"config_sha256":config_hash,"seeded":world.seeded}),
        )
        .map_err(|e| e.to_string())?;
        struct Bounded(Vec<u8>, usize);
        impl std::io::Write for Bounded {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                if bytes.len() > self.1.saturating_sub(self.0.len()) {
                    return Err(std::io::Error::other("checkpoint audit exceeds byte limit"));
                }
                self.0.extend_from_slice(bytes);
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let budget = LIMIT
            .checked_sub(entity_bytes + event.len())
            .ok_or("checkpoint exceeds byte limit")?;
        let mut audit = Bounded(vec![b'['], budget);
        let mut audit_count = 0;
        for record in world.checkpoint_audit.iter().chain(
            self.audit
                .iter()
                .filter(|record| record["session_id"].as_str() == Some(id)),
        ) {
            if audit_count > 0 {
                std::io::Write::write_all(&mut audit, b",").map_err(|e| e.to_string())?;
            }
            serde_json::to_writer(&mut audit, record).map_err(|e| e.to_string())?;
            audit_count += 1;
        }
        std::io::Write::write_all(&mut audit, b"]").map_err(|e| e.to_string())?;
        let fields =
            crate::checkpoint_capture::capture(&world.clock, &world.tracer, budget - audit.0.len())
                .map_err(|e| e.to_string())?;
        if fields.tick != world.tick {
            return Err("host and GPU tick differ".into());
        }
        let mut bytes = Vec::new();
        let mut sections = Vec::new();
        let entities =
            crate::checkpoint_entities::encode(&world.arena.capture_live_records(count)?)?;
        for (name, data, count) in [
            ("entities", entities, count),
            ("fields", fields.bytes, 1),
            ("event_state", event, 1),
            ("interventions", audit.0, audit_count),
        ] {
            sections.push(json!({"name":name,"offset":bytes.len(),"length":data.len(),"count":count,"codec":"genesis-logical-v1"}));
            bytes.extend_from_slice(&data);
        }
        let manifest = serde_json::to_vec(&json!({
            "format_version":1,"payload_codec":"genesis-logical-v1","payload_length":bytes.len(),
            "payload_sha256":container::digest(&bytes),"engine_schema_version":"1","world_laws_version":"1",
            "seed":world.config.seed,"tick":world.tick.to_string(),"config":world.checkpoint_config,
            "generator":{"id":if world.seeded {"seeded_centres"} else {"empty_particles"},"version":"1","parameters":{}},
            "numerical_profile":{"id":mode,"version":"1","determinism":"same-device"},
            "counts":{"entities":count,"fields":1,"rng_streams":0,"interventions":audit_count},"sections":sections
        })).map_err(|e| e.to_string())?;
        container::encode(&manifest, &bytes, LIMIT as u64).map_err(|e| e.to_string())
    }

    /// Restore validated bytes into an independent session on the same CUDA owner.
    pub fn restore_checkpoint_from_bytes(&mut self, bytes: &[u8]) -> Result<String, String> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Event {
            version: u32,
            mode: String,
            state: String,
            revision: u64,
            field_period_ticks: u64,
            field_due_count: u64,
            slots: crate::arena::ArenaSlotLayout,
            dense_slots: Vec<u32>,
            config_sha256: String,
            seeded: bool,
        }
        let (manifest, payload) =
            genesis_core::checkpoint_container::verify(bytes, 16 * 1024 * 1024)
                .map_err(|e| e.to_string())?;
        let manifest: genesis_core::checkpoint_manifest::CheckpointManifest =
            serde_json::from_slice(manifest).map_err(|e| e.to_string())?;
        let config = Config::from_json(&manifest.config.to_string()).map_err(|e| e.to_string())?;
        let tick = manifest.tick.parse::<u64>().map_err(|e| e.to_string())?;
        if manifest.engine_schema_version != "1"
            || manifest.world_laws_version != "1"
            || manifest.generator.version != "1"
            || manifest.seed != config.seed
            || manifest.numerical_profile.version != "1"
            || manifest.sections.len() != 4
            || manifest.counts.fields != 1
            || manifest.counts.rng_streams != 0
        {
            return Err("incompatible checkpoint manifest".into());
        }
        let seeded = match manifest.generator.id.as_str() {
            "empty_particles" => false,
            "seeded_centres" => true,
            _ => return Err("unsupported checkpoint generator".into()),
        };
        let section = |name: &str| -> Result<&[u8], String> {
            let s = manifest
                .sections
                .iter()
                .find(|s| s.name == name)
                .ok_or_else(|| format!("missing {name} section"))?;
            payload
                .get(s.offset as usize..(s.offset + s.length) as usize)
                .ok_or_else(|| format!("invalid {name} extent"))
        };
        let event: Event =
            serde_json::from_slice(section("event_state")?).map_err(|e| e.to_string())?;
        let dt = config.clock.tick_duration_ns;
        let field_period_ticks = config.clock.field_period_ticks;
        if event.version != 2
            || event.seeded != seeded
            || event.config_sha256
                != genesis_core::checkpoint_container::digest(
                    &serde_json::to_vec(&manifest.config).map_err(|e| e.to_string())?,
                )
            || event.revision == 0
            || event.mode != manifest.numerical_profile.id
            || event.field_period_ticks != field_period_ticks
            || event.field_due_count != tick / field_period_ticks
            || event.slots.generations.len() > crate::checkpoint_entities::MAX_ENTITY_RECORDS
        {
            return Err("invalid checkpoint scheduler state".into());
        }
        let state = match event.state.as_str() {
            "READY" => "READY",
            "PAUSED" => "PAUSED",
            _ => return Err("invalid checkpoint state".into()),
        };
        let (particle_motion_mode, stokes_mode, contact_mode) = match event.mode.as_str() {
            "gravity_reflection" => (true, false, false),
            "stokes_reflection" => (true, true, false),
            "stokes_position_contacts" => (true, true, true),
            "static" => (false, false, false),
            _ => return Err("invalid checkpoint motion mode".into()),
        };
        let mut records = crate::checkpoint_entities::decode(section("entities")?)?;
        if records.len() as u64 != manifest.counts.entities
            || records.len() != event.dense_slots.len()
        {
            return Err("checkpoint particle count mismatch".into());
        }
        let mut by_slot = records
            .drain(..)
            .map(|r| (r.handle.slot, r))
            .collect::<BTreeMap<_, _>>();
        for slot in event.dense_slots {
            records.push(
                by_slot
                    .remove(&slot)
                    .ok_or("invalid checkpoint dense order")?,
            );
        }
        let audit: Vec<Value> =
            serde_json::from_slice(section("interventions")?).map_err(|e| e.to_string())?;
        if audit.len() as u64 != manifest.counts.interventions
            || audit.iter().any(|record| !record.is_object())
        {
            return Err("invalid checkpoint audit history".into());
        }
        let tracer_layout =
            crate::scalar_field::TracerLayout::from_config(&config).map_err(|e| e.to_string())?;
        let field = section("fields")?;
        if field.len() != 20 + tracer_layout.voxel_count as usize * 4
            || u64::from_le_bytes(field[..8].try_into().unwrap()) != tick
            || (0..3).any(|i| {
                u32::from_le_bytes(field[8 + 4 * i..12 + 4 * i].try_into().unwrap())
                    != tracer_layout.dims[i]
            })
        {
            return Err("invalid checkpoint tracer header".into());
        }
        let values = field[20..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect::<Vec<_>>();
        if values.iter().any(|x| !x.is_finite() || *x < 0.0) {
            return Err("invalid checkpoint tracer values".into());
        }
        let scales = Scales::new(
            config.scales.length_m,
            config.scales.mass_kg,
            config.scales.time_s,
        )
        .map_err(|e| e.to_string())?;
        let extent_m = config.world.size_m;
        let extent = [
            scales.length(extent_m[0]),
            scales.length(extent_m[1]),
            scales.length(extent_m[2]),
        ];
        let [x, y, z] = extent.map(|v| v.map_err(|e| e.to_string()));
        let extent = [x?, y?, z?];
        let contact_width = if contact_mode {
            Some(
                scales
                    .length(config.particles.radius_m)
                    .map_err(|e| e.to_string())?
                    * 2.0,
            )
        } else {
            None
        };
        if contact_width.is_some_and(|w| !w.is_finite() || w <= 0.0)
            || records.iter().any(|r| {
                contact_width.is_some_and(|w| r.radius > w / 2.0)
                    || r.position
                        .iter()
                        .zip(extent)
                        .any(|(p, e)| *p < r.radius || *p > e - r.radius)
            })
        {
            return Err("checkpoint particles outside supported geometry".into());
        }
        let (free, total) = self.ctx.mem_get_info().map_err(|e| e.to_string())?;
        let id = self.next.checked_add(1).ok_or("session IDs exhausted")?;
        let scratch_budget = Budget::checked(BudgetRequest {
            driver_free_bytes: free,
            driver_display_reserve_bytes: total / 8,
            future_interop_checkpoint_reserve_bytes: 0,
            scratch_bytes: 64,
        })
        .map_err(|e| e.to_string())?;
        let field_and_clock = values
            .len()
            .checked_mul(8)
            .and_then(|n| n.checked_add(112))
            .ok_or("restore size overflow")?;
        let arena = crate::arena::ParticleArena::restore_from_records(
            self.ctx.clone(),
            crate::arena::ArenaConfig {
                initial_capacity: 1,
                max_capacity: u32::MAX as usize,
                headroom_bytes: (total / 8)
                    .checked_add(field_and_clock)
                    .ok_or("restore headroom overflow")?,
            },
            &records,
            event.slots,
        )?;
        let scratch = DeviceScratch::new_tracked(
            &self.ctx,
            scratch_budget,
            self.scratch_ledger.clone(),
            AllocationId(id),
            ScratchClass::Persistent,
        )
        .map_err(|e| e.to_string())?;
        let clock = GpuClock::at_tick(self.ctx.clone(), tick)?;
        let tracer = crate::scalar_field::ScalarField::from_checkpoint_values(
            self.ctx.clone(),
            &config,
            tracer_layout.dims,
            &values,
        )
        .map_err(|e| e.to_string())?;
        let stokes = if stokes_mode {
            Some(crate::stokes_stage::StokesStage::new(&self.ctx)?)
        } else {
            None
        };
        let name = format!("s{id}");
        self.worlds.insert(
            name.clone(),
            World {
                arena,
                scratch,
                scratch_budget,
                clock,
                tick,
                rev: event.revision,
                state,
                dt,
                field_period_ticks,
                field_due_count: event.field_due_count,
                tracer,
                extent_m,
                scales,
                config,
                checkpoint_config: manifest.config,
                checkpoint_audit: audit,
                seeded,
                tracer_layout,
                particle_motion_mode,
                stokes,
                contact_width,
            },
        );
        self.next = id;
        Ok(name)
    }

    pub fn new() -> Result<Self, String> {
        Ok(Self::with_cuda_context(
            CudaContext::new(0).map_err(|e| e.to_string())?,
        ))
    }

    /// Create the in-process owner on the caller's matched CUDA context.
    pub fn with_cuda_context(ctx: Arc<CudaContext>) -> Self {
        Self {
            #[cfg(windows)]
            checkpoint_root: None,
            ctx,
            worlds: BTreeMap::new(),
            scratch_ledger: Arc::new(Mutex::new(AllocationLedger::default())),
            next: 0,
            audit: vec![],
        }
    }

    #[cfg(windows)]
    pub fn attach_checkpoint_root(&mut self, path: &std::path::Path) -> Result<(), String> {
        self.checkpoint_root =
            Some(checkpoint_io::TrustedRoot::open(path).map_err(|e| e.to_string())?);
        Ok(())
    }

    #[cfg(windows)]
    fn checkpoint_command(
        &mut self,
        q: &Request<Command>,
        r: &mut Response<Value>,
    ) -> Result<Value, Failure> {
        use genesis_core::{
            checkpoint_container as container, checkpoint_name::validate_checkpoint_name,
        };
        let (name, saving) = match &q.command {
            Command::CheckpointSave { name } => (name, true),
            Command::CheckpointRestore { name } => (name, false),
            _ => unreachable!(),
        };
        let name = validate_checkpoint_name(name)
            .map_err(|_| ("INVALID_ARGUMENT", "invalid checkpoint name".into()))?;
        let root = self
            .checkpoint_root
            .as_ref()
            .ok_or(("UNSUPPORTED", "checkpoint root is not configured".into()))?;
        if saving {
            let id = q
                .session_id
                .as_deref()
                .ok_or(("INVALID_ARGUMENT", "session_id required".into()))?;
            let world = self
                .worlds
                .get(id)
                .ok_or(("UNKNOWN_SESSION", "unknown session".into()))?;
            r.tick = Some(DecimalTick(world.tick));
            r.revision = Some(world.rev);
            if q.expected_revision != Some(world.rev) {
                return Err(("CONFLICT", "revision changed".into()));
            }
            if !matches!(world.state, "READY" | "PAUSED") {
                return Err((
                    "INVALID_ARGUMENT",
                    "checkpoint requires ready or paused state".into(),
                ));
            }
            let bytes = self
                .capture_checkpoint(id)
                .map_err(|e| ("CHECKPOINT_ERROR", e))?;
            let (manifest, _) =
                container::verify(&bytes, checkpoint_io::MAX_PUBLICATION_BYTES as u64)
                    .map_err(|e| ("CHECKPOINT_ERROR", e.to_string()))?;
            let manifest: Value = serde_json::from_slice(manifest)
                .map_err(|e| ("CHECKPOINT_ERROR", e.to_string()))?;
            checkpoint_io::publish_immutable(root, name, &bytes).map_err(|e| {
                if matches!(&e, checkpoint_io::PublishError::Publish(io) if io.kind() == std::io::ErrorKind::AlreadyExists) {
                    ("CONFLICT", "checkpoint name already exists".into())
                } else { ("CHECKPOINT_ERROR", e.to_string()) }
            })?;
            Ok(
                json!({"artifact":name,"tick":world.tick.to_string(),"manifest":manifest,"sha256":container::digest(&bytes)}),
            )
        } else {
            let bytes =
                checkpoint_io::read_verified(root, name, checkpoint_io::MAX_VERIFIED_READ_BYTES)
                    .map_err(|e| ("CHECKPOINT_ERROR", e.to_string()))?;
            let id = self
                .restore_checkpoint_from_bytes(&bytes)
                .map_err(|e| ("CHECKPOINT_ERROR", e))?;
            let world = &self.worlds[&id];
            r.session_id = Some(id);
            r.tick = Some(DecimalTick(world.tick));
            r.revision = Some(world.rev);
            Ok(json!({"artifact":name,"state":world.state}))
        }
    }
    pub fn apply(&mut self, q: Request<Command>) -> Response<Value> {
        self.apply_interruptible(q, || false)
    }
    pub fn apply_interruptible(
        &mut self,
        q: Request<Command>,
        mut pause: impl FnMut() -> bool,
    ) -> Response<Value> {
        let mut r = Response {
            schema_version: 1,
            request_id: q.request_id.clone(),
            session_id: q.session_id.clone(),
            revision: None,
            tick: None,
            ok: false,
            warnings: vec![],
            error: None,
            data: None,
        };
        match self.dispatch(&q, &mut r, &mut pause) {
            Ok(v) => {
                r.ok = true;
                r.data = Some(v.clone());
                if q.command.kind() != CommandKind::Read {
                    self.audit.push(json!({"request_id":q.request_id,"session_id":r.session_id,"revision":r.revision,"actor":q.actor,"command":q.command,"result":v,"tick":r.tick}));
                }
            }
            Err((code, message)) => {
                r.error = Some(ErrorEnvelope {
                    code: code.into(),
                    message,
                    details: Value::Null,
                    retryable: false,
                })
            }
        };
        r
    }
    fn dispatch(
        &mut self,
        q: &Request<Command>,
        r: &mut Response<Value>,
        pause: &mut dyn FnMut() -> bool,
    ) -> Result<Value, Failure> {
        q.validate().map_err(|e| (e.code(), e.to_string()))?;
        if matches!(
            q.command,
            Command::CheckpointSave { .. } | Command::CheckpointRestore { .. }
        ) {
            #[cfg(windows)]
            return self.checkpoint_command(q, r);
            #[cfg(not(windows))]
            return Err((
                "UNSUPPORTED",
                "checkpoint storage is not wired into the session owner".into(),
            ));
        }
        if let Command::Create { config }
        | Command::CreateSeeded { config }
        | Command::CreateParticleMotion { config, .. }
        | Command::CreateSeededParticleMotion { config, .. } = &q.command
        {
            let particle_motion_mode = matches!(
                q.command,
                Command::CreateParticleMotion { .. } | Command::CreateSeededParticleMotion { .. }
            );
            let stokes_mode = matches!(&q.command, Command::CreateParticleMotion {mode,..} | Command::CreateSeededParticleMotion {mode,..} if matches!(mode.as_str(),"stokes_reflection"|"stokes_position_contacts"));
            let contact_mode = matches!(&q.command, Command::CreateParticleMotion {mode,..} | Command::CreateSeededParticleMotion {mode,..} if mode=="stokes_position_contacts");
            if q.actor.as_deref().is_none_or(str::is_empty) {
                return Err(("INVALID_ARGUMENT", "actor required".into()));
            }
            let c =
                Config::from_json(&config.to_string()).map_err(|e| (e.code(), e.to_string()))?;
            let contact_width = if contact_mode {
                let scales = Scales::new(c.scales.length_m, c.scales.mass_kg, c.scales.time_s)
                    .map_err(|e| (e.code(), e.to_string()))?;
                let width = scales
                    .length(c.particles.radius_m)
                    .map_err(|e| (e.code(), e.to_string()))?
                    * 2.0;
                if !width.is_finite() || width <= 0.0 {
                    return Err((
                        "INVALID_ARGUMENT",
                        "contact cell width outside FP32 range".into(),
                    ));
                }
                Some(width)
            } else {
                None
            };
            let id = self
                .next
                .checked_add(1)
                .ok_or(("LIMIT_EXCEEDED", "session IDs exhausted".into()))?;
            let clock = GpuClock::new(self.ctx.clone()).map_err(|e| ("GPU_ERROR", e))?;
            let (free, total) = self
                .ctx
                .mem_get_info()
                .map_err(|e| ("GPU_ERROR", e.to_string()))?;
            let scratch_budget = Budget::checked(BudgetRequest {
                driver_free_bytes: free,
                // Policy headroom based on device capacity; not measured display usage.
                driver_display_reserve_bytes: total / 8,
                future_interop_checkpoint_reserve_bytes: 0,
                scratch_bytes: 64,
            })
            .map_err(|e| ("OUT_OF_MEMORY", e.to_string()))?;
            let scratch = DeviceScratch::new_tracked(
                &self.ctx,
                scratch_budget,
                self.scratch_ledger.clone(),
                AllocationId(id),
                ScratchClass::Persistent,
            )
            .map_err(|e| ("OUT_OF_MEMORY", e.to_string()))?;
            // Scratch is already allocated; retain only explicit driver/future reserves
            // as allocation headroom for arena and tracer allocations.
            let allocation_headroom = scratch_budget
                .driver_display_reserve_bytes
                .checked_add(scratch_budget.future_interop_checkpoint_reserve_bytes)
                .ok_or(("OUT_OF_MEMORY", "VRAM reserve arithmetic overflow".into()))?;
            let seeded = matches!(
                &q.command,
                Command::CreateSeeded { .. } | Command::CreateSeededParticleMotion { .. }
            );
            let (arena, _seeded_handles) = if seeded {
                crate::seeded_world::initialize_with_context(
                    &c,
                    self.ctx.clone(),
                    allocation_headroom,
                )
                .map_err(|e| ("OUT_OF_MEMORY", e))?
            } else {
                (
                    crate::arena::ParticleArena::new(
                        self.ctx.clone(),
                        crate::arena::ArenaConfig {
                            initial_capacity: 1,
                            max_capacity: u32::MAX as usize,
                            headroom_bytes: allocation_headroom,
                        },
                    )
                    .map_err(|e| ("OUT_OF_MEMORY", e))?,
                    Vec::new(),
                )
            };
            let (tracer, tracer_layout) = crate::scalar_field::ScalarField::from_tracer_config(
                self.ctx.clone(),
                &c,
                allocation_headroom,
            )
            .map_err(|e| ("OUT_OF_MEMORY", e.to_string()))?;
            let active_particle_count = arena.len();
            let response_seed = c.seed.clone();
            let key = format!("s{id}");
            self.worlds.insert(
                key.clone(),
                World {
                    arena,
                    scratch,
                    scratch_budget,
                    clock,
                    tick: 0,
                    rev: 1,
                    state: "READY",
                    dt: c.clock.tick_duration_ns,
                    field_period_ticks: c.clock.field_period_ticks,
                    field_due_count: 0,
                    tracer,
                    extent_m: c.world.size_m,
                    scales: Scales::new(c.scales.length_m, c.scales.mass_kg, c.scales.time_s)
                        .map_err(|e| (e.code(), e.to_string()))?,
                    config: c,
                    checkpoint_config: config.clone(),
                    checkpoint_audit: Vec::new(),
                    seeded,
                    tracer_layout,
                    particle_motion_mode,
                    contact_width,
                    stokes: if stokes_mode {
                        Some(
                            crate::stokes_stage::StokesStage::new(&self.ctx)
                                .map_err(|e| ("GPU_ERROR", e))?,
                        )
                    } else {
                        None
                    },
                },
            );
            self.next = id;
            r.session_id = Some(key.clone());
            r.tick = Some(DecimalTick(0));
            r.revision = Some(1);
            return if seeded {
                Ok(json!({
                    "state": "READY",
                    "config": config,
                    "active_particle_count": active_particle_count,
                    "generator_version": "seeded_centres_v1",
                    "seed": response_seed,
                }))
            } else {
                Ok(json!({"state": "READY", "config": config}))
            };
        }
        if let Command::List { limit, cursor } = &q.command {
            let cap = limit.unwrap_or(100) as usize;
            let mut it = self
                .worlds
                .iter()
                .filter(|(id, _)| cursor.as_ref().is_none_or(|c| *id > c));
            let rows:Vec<_>=it.by_ref().take(cap).map(|(id,w)|json!({"session_id":id,"state":w.state,"tick":w.tick.to_string(),"revision":w.rev})).collect();
            let next = if it.next().is_some() {
                rows.last().map(|v| v["session_id"].clone())
            } else {
                None
            };
            return Ok(json!({"sessions":rows,"next_cursor":next}));
        }
        let key = q
            .session_id
            .as_ref()
            .ok_or(("INVALID_ARGUMENT", "session_id missing".into()))?;
        let covered = if matches!(q.command, Command::Metrics) {
            let mut sums = [0usize; 5];
            for world in self.worlds.values() {
                let [arena, metadata] = world.arena.backing_allocation_bytes();
                let bytes = [
                    arena,
                    metadata,
                    world
                        .tracer
                        .allocated_bytes()
                        .map_err(|e| ("INTERNAL", e.into()))?,
                    world.clock.allocated_bytes(),
                    world.scratch.allocated_bytes(),
                ];
                for (sum, value) in sums.iter_mut().zip(bytes) {
                    *sum = sum
                        .checked_add(value)
                        .ok_or(("INTERNAL", "coverage byte sum overflow".into()))?;
                }
            }
            Some(sums)
        } else {
            None
        };
        let w = self
            .worlds
            .get_mut(key)
            .ok_or(("UNKNOWN_SESSION", "unknown session".into()))?;
        r.tick = Some(DecimalTick(w.tick));
        r.revision = Some(w.rev);
        let next = if let Some(rev) = q.expected_revision {
            if rev != w.rev {
                return Err(("CONFLICT", "revision changed".into()));
            }
            checked_revision_increment(rev).map_err(|e| (e.code(), e.to_string()))?
        } else {
            w.rev
        };
        let mut data = json!({});
        match &q.command {
            Command::DiagnosticGravityTick => {
                if !matches!(w.state, "READY" | "PAUSED") {
                    return Err((
                        "INVALID_STATE",
                        "diagnostic gravity tick requires READY or PAUSED session".into(),
                    ));
                }
                if w.arena.is_empty() {
                    return Err((
                        "INVALID_ARGUMENT",
                        "diagnostic gravity tick requires at least one particle".into(),
                    ));
                }
                let next_tick = w
                    .tick
                    .checked_add(1)
                    .ok_or(("LIMIT_EXCEEDED", "tick overflow".into()))?;
                if next_tick.is_multiple_of(w.field_period_ticks) {
                    w.field_due_count
                        .checked_add(1)
                        .ok_or(("LIMIT_EXCEEDED", "field schedule counter overflow".into()))?;
                }
                w.particle_motion_tick(false)?;
                data = json!({"committed_ticks":"1","field_due_count":w.field_due_count,"field_period_ticks":w.field_period_ticks});
            }
            Command::Step { .. } | Command::Run { .. } => {
                if w.state == "FAILED" {
                    return Err(("GPU_ERROR", "failed session".into()));
                }
                let (n, limit) = match q.command {
                    Command::Step { ticks } => (ticks, None),
                    Command::Run {
                        max_ticks,
                        max_wall_ms,
                    } => (max_ticks, max_wall_ms),
                    _ => unreachable!(),
                };
                let start_tick = w.tick;
                let target_tick = start_tick
                    .checked_add(n)
                    .ok_or(("LIMIT_EXCEEDED", "tick overflow".into()))?;
                let target_field_due = target_tick / w.field_period_ticks;
                let due_delta = target_field_due - w.tick / w.field_period_ticks;
                w.field_due_count
                    .checked_add(due_delta)
                    .ok_or(("LIMIT_EXCEEDED", "field schedule counter overflow".into()))?;
                let start = Instant::now();
                let mut done = 0;
                w.state = "RUNNING";
                let mut interrupted = false;
                while done < n {
                    if matches!(q.command, Command::Run { .. }) && pause() {
                        interrupted = true;
                        break;
                    }
                    if limit.is_some_and(|ms| start.elapsed().as_millis() >= ms.into()) {
                        break;
                    }
                    if w.particle_motion_mode && !w.arena.is_empty() {
                        if let Err(e) = w.particle_motion_tick(true) {
                            w.state = "FAILED";
                            w.rev = next;
                            r.tick = Some(DecimalTick(w.tick));
                            r.revision = Some(next);
                            return Err(e);
                        }
                        done += 1;
                        continue;
                    }
                    let tick = w.tick;
                    let next_due = tick
                        .checked_div(w.field_period_ticks)
                        .and_then(|period| period.checked_add(1))
                        .and_then(|period| period.checked_mul(w.field_period_ticks))
                        .ok_or(("LIMIT_EXCEEDED", "field schedule tick overflow".into()))?;
                    let batch = (n - done).min(256).min(next_due - tick);
                    let due = tick + batch == next_due;
                    if due && let Err(e) = w.tracer.prepare_step() {
                        w.state = "FAILED";
                        w.rev = next;
                        r.tick = Some(DecimalTick(w.tick));
                        r.revision = Some(next);
                        return Err(("GPU_ERROR", e.to_string()));
                    }
                    match w.clock.step(batch) {
                        Ok(t) => {
                            if due {
                                w.tracer.commit_prepared();
                                w.field_due_count += 1;
                            }
                            w.tick = t;
                        }
                        Err(e) => {
                            w.state = "FAILED";
                            w.rev = next;
                            r.tick = Some(DecimalTick(w.tick));
                            r.revision = Some(next);
                            return Err(("GPU_ERROR", e));
                        }
                    }
                    done += batch;
                }
                w.state = "PAUSED";
                let field_due_delta =
                    w.tick / w.field_period_ticks - start_tick / w.field_period_ticks;
                data = json!({"committed_ticks":done.to_string(),"stop_reason":if interrupted{"pause_requested"}else if done==n{"tick_limit"}else{"wall_limit"},"wall_seconds":start.elapsed().as_secs_f64(),"sim_seconds":done as f64*w.dt as f64*1e-9,"field_due_count":w.field_due_count,"field_period_ticks":w.field_period_ticks,"field_due_this_call":field_due_delta,"field_kernel_executed":field_due_delta > 0});
            }
            Command::ParticleSpawn {
                position_m,
                velocity_m_s,
                radius_m,
                mass_kg,
            } => {
                if w.contact_width.is_some() && *radius_m > w.config.particles.radius_m {
                    return Err((
                        "INVALID_ARGUMENT",
                        "radius exceeds contact mode configured maximum".into(),
                    ));
                }
                if !radius_m.is_finite()
                    || *radius_m <= 0.0
                    || !mass_kg.is_finite()
                    || *mass_kg <= 0.0
                    || position_m.iter().any(|p| !p.is_finite())
                    || velocity_m_s.iter().any(|v| !v.is_finite())
                    || position_m
                        .iter()
                        .zip(w.extent_m)
                        .any(|(p, e)| *p < 0.0 || *p > e || *radius_m > e - *p || *p < *radius_m)
                {
                    return Err((
                        "INVALID_ARGUMENT",
                        "particle sphere outside configured world bounds or invalid physical values".into(),
                    ));
                }
                let pos = [
                    w.scales.length(position_m[0]),
                    w.scales.length(position_m[1]),
                    w.scales.length(position_m[2]),
                ]
                .map(|v| v.map_err(|e| (e.code(), e.to_string())))
                .into_iter()
                .collect::<Result<Vec<_>, _>>()?;
                let vel = [
                    w.scales.velocity(velocity_m_s[0]),
                    w.scales.velocity(velocity_m_s[1]),
                    w.scales.velocity(velocity_m_s[2]),
                ]
                .map(|v| v.map_err(|e| (e.code(), e.to_string())))
                .into_iter()
                .collect::<Result<Vec<_>, _>>()?;
                let pos = [pos[0], pos[1], pos[2]];
                let vel = [vel[0], vel[1], vel[2]];
                let radius = w
                    .scales
                    .length(*radius_m)
                    .map_err(|e| (e.code(), e.to_string()))?;
                let mass = w
                    .scales
                    .mass(*mass_kg)
                    .map_err(|e| (e.code(), e.to_string()))?;
                let stored_radius_m = f64::from(radius) * w.scales.length_m;
                if radius <= 0.0
                    || mass <= 0.0
                    || position_m
                        .iter()
                        .zip(pos)
                        .zip(w.extent_m)
                        .any(|((si, stored), extent)| {
                            let stored_si = f64::from(stored) * w.scales.length_m;
                            stored_si < stored_radius_m
                                || stored_si > extent - stored_radius_m
                                || !si.is_finite()
                        })
                {
                    return Err((
                        "INVALID_ARGUMENT",
                        "rounded particle sphere outside configured world bounds".into(),
                    ));
                }
                let overlaps = w.arena.overlaps(pos, radius).map_err(|e| {
                    w.arena.record_failure();
                    ("GPU_ERROR", e)
                })?;
                if overlaps {
                    return Err((
                        "INVALID_ARGUMENT",
                        "particle sphere overlaps an existing particle".into(),
                    ));
                }
                let h = w.arena.insert(pos, vel, radius, mass).map_err(|e| {
                    w.arena.record_failure();
                    let code = if e.starts_with("DEVICE_ALLOCATION_FAILED:")
                        || e.starts_with("OUT_OF_MEMORY:")
                        || e.starts_with("HEADROOM_EXCEEDED:")
                    {
                        "OUT_OF_MEMORY"
                    } else {
                        "INVALID_ARGUMENT"
                    };
                    (code, e)
                })?;
                data = json!({"entity_id":format!("{}:{}", h.slot, h.generation)});
            }
            Command::Pause => {
                if w.state != "FAILED" {
                    w.state = "PAUSED"
                }
            }
            Command::Close => w.state = "CLOSED",
            Command::Status => {}
            Command::ParticleSnapshot { limit } => {
                // Limit validated before any device readback.
                let records = w
                    .arena
                    .capture_live_records(*limit as usize)
                    .map_err(|e| ("GPU_ERROR", e))?;
                let count = records.len();
                let truncated = count < w.arena.len();
                let particles: Vec<_> = records.into_iter().map(|record| {
                    let entity_id = format!("{}:{}", record.handle.slot, record.handle.generation);
                    let length = w.scales.length_m;
                    let mass = w.scales.mass_kg;
                    let time = w.scales.time_s;
                    json!({"entity_id":entity_id,"position_m":record.position.map(|v| f64::from(v)*length),"velocity_m_s":record.velocity.map(|v| f64::from(v)*length/time),"radius_m":f64::from(record.radius)*length,"mass_kg":f64::from(record.mass)*mass})
                }).collect();
                data = json!({"unit":"m","world_extent_m":w.extent_m,"count":count,"selection_method":if truncated {"bounded_prefix"} else {"all"},"truncated":truncated,"particles":particles});
            }
            Command::ParticleInspect { entity_id } => {
                let (slot, generation) = entity_id
                    .split_once(':')
                    .ok_or(("INVALID_ARGUMENT", "invalid entity_id".into()))?;
                let handle = crate::arena::Handle {
                    slot: slot
                        .parse()
                        .map_err(|_| ("INVALID_ARGUMENT", "invalid entity_id".into()))?,
                    generation: generation
                        .parse()
                        .map_err(|_| ("INVALID_ARGUMENT", "invalid entity_id".into()))?,
                };
                let record = w.arena.inspect_live_record(handle).map_err(|e| {
                    if e.starts_with("STALE_HANDLE") {
                        ("UNKNOWN_ENTITY", e)
                    } else {
                        ("GPU_ERROR", e)
                    }
                })?;
                let l = w.scales.length_m;
                let m = w.scales.mass_kg;
                let t = w.scales.time_s;
                data = json!({"entity_id":entity_id,"position_m":record.position.map(|v| f64::from(v)*l),"velocity_m_s":record.velocity.map(|v| f64::from(v)*l/t),"radius_m":f64::from(record.radius)*l,"mass_kg":f64::from(record.mass)*m});
            }
            Command::Metrics => {
                let [arena, metadata, tracer, clock, scratch] =
                    covered.expect("metrics coverage collected");
                let tracked = self
                    .scratch_ledger
                    .lock()
                    .map_err(|_| ("INTERNAL", "scratch ledger poisoned".into()))?
                    .snapshot()
                    .map_err(|e| ("INTERNAL", e.to_string()))?;
                let t = w.arena.telemetry();
                let (free, total) = self
                    .ctx
                    .mem_get_info()
                    .map_err(|e| ("GPU_ERROR", e.to_string()))?;
                data = json!({"active_particles":w.arena.len(),"driver_free_bytes":free,"driver_total_bytes":total,"device_scratch":{"reserved_bytes":w.scratch.reserved_bytes(),"capacity_bytes":w.scratch.capacity_bytes(),"budget_free_bytes":w.scratch_budget.driver_free_bytes,"allocatable_bytes":w.scratch_budget.allocatable_bytes},"particle_arena":{"requested_bytes":t.requested_bytes,"reserved_bytes":t.reserved_bytes,"used_bytes":t.used_bytes,"peak_bytes":t.peak_bytes,"h2d_bytes":t.h2d_bytes,"d2h_bytes":t.d2h_bytes,"d2d_bytes":t.d2d_bytes,"overlap_kernel_ms":t.overlap_kernel_ms,"overlap_kernel_samples":t.overlap_kernel_samples,"errors":{"failures":w.arena.error_telemetry().failures}},"tick_duration_ns":w.dt.to_string(),"clock_payload_bytes":8,"field_period_ticks":w.field_period_ticks,"field_due_count":w.field_due_count,"field_kernel_executed":w.field_due_count > 0});
                data["clock_payload_bytes"] = json!(w.clock.allocated_bytes());
                data["device_scratch"]["allocated_bytes"] = json!(w.scratch.allocated_bytes());
                data["tracked_gpu_allocations"] = json!({
                    "scope": "daemon_world_persistent_scratch_only",
                    "active_allocated_bytes": tracked.allocated_bytes,
                    "peak_allocated_bytes": tracked.high_water_bytes,
                    "allocation_count": tracked.allocation_count,
                    "classification": "logical_cuda_allocation_bytes_not_residency",
                });
                data["covered_persistent_gpu_allocations"] = json!({
                    "scope":"daemon_all_worlds_persistent_backing_subset",
                    "classification":"logical_cuda_allocation_bytes_not_residency",
                    "particle_data_bytes":arena,"entity_metadata_bytes":metadata,
                    "tracer_backing_bytes":tracer,"clock_bytes":clock,"world_scratch_bytes":scratch,
                    "exclusions":["transient_cuda_workspaces","driver_and_allocator_overhead","renderer_and_external_memory"]
                });
                data["tracer_allocated_bytes"] = json!(
                    w.tracer
                        .allocated_bytes()
                        .map_err(|e| ("INTERNAL", e.to_string()))?
                );
                data["measurement_scope"] = json!({
                    "driver_memory": {"source":"cudaMemGetInfo", "scope":"device", "classification":"measured"},
                    "particle_arena": {"scope":"session_particle_arena", "includes_other_subsystems":false},
                    "tracer_allocated_bytes": {"source":"CUDA slice lengths", "scope":"session_tracer_two_planes_and_reduction_scratch", "classification":"tracked_logical_allocation", "includes_physical_residency":false},
                    "overlap_kernel_ms": {"source":"cuda_events", "scope":"last_overlap_query_kernel", "includes_transfers":false},
                    "engine_active_allocated_bytes": {"value":null, "classification":"unavailable", "reason":"allocation tracker does not cover all subsystems"},
                    "physical_residency_bytes": {"value":null, "classification":"unavailable", "reason":"process physical residency is not verified"},
                    "display_driver_headroom_policy_bytes": w.scratch_budget.driver_display_reserve_bytes
                });
            }
            Command::FieldSummary { field } => {
                if field != "tracer" {
                    return Err((
                        "UNSUPPORTED",
                        "static field summaries unavailable without spatial model".into(),
                    ));
                }
                let s = w
                    .tracer
                    .summary()
                    .map_err(|e| ("GPU_ERROR", e.to_string()))?;
                let volume = w.tracer_layout.voxel_volume_m3;
                data = json!({"field":"tracer","unit":"mol/m3","total_mol":s.sum * volume,"min":s.min,"max":s.max,"mean":s.sum / f64::from(s.voxel_count),"negative_count":s.negative_count,"nonfinite_count":s.nonfinite_count,"voxel_count":s.voxel_count});
            }
            Command::FieldSetTemperature {
                temperature_k,
                reason,
            } => {
                w.config.fields.temperature_k = *temperature_k;
                w.checkpoint_config["fields"]["temperature_k"] = json!(temperature_k);
                data = json!({"field":"temperature","unit":"K","actual_temperature_k":w.config.fields.temperature_k,"reason":reason});
            }
            Command::FieldSetLight {
                surface_irradiance_w_m2,
                attenuation_m_inv,
                reason,
            } => {
                w.config.fields.light.surface_irradiance_w_m2 = *surface_irradiance_w_m2;
                w.config.fields.light.attenuation_m_inv = *attenuation_m_inv;
                w.checkpoint_config["fields"]["light"]["surface_irradiance_w_m2"] =
                    json!(surface_irradiance_w_m2);
                w.checkpoint_config["fields"]["light"]["attenuation_m_inv"] =
                    json!(attenuation_m_inv);
                data = json!({"field":"light","unit":"W/m2","attenuation_unit":"m^-1","actual_surface_irradiance_w_m2":w.config.fields.light.surface_irradiance_w_m2,"actual_attenuation_m_inv":w.config.fields.light.attenuation_m_inv,"reason":reason});
            }
            Command::FieldTransfer {
                field,
                position_m,
                amount_mol,
                reason,
            } => {
                if field != "tracer" {
                    return Err(("UNSUPPORTED", "only tracer transfers are supported".into()));
                }
                let index = tracer_voxel_index(
                    position_m,
                    w.extent_m,
                    w.tracer_layout.dims,
                    w.tracer_layout.spacing_m,
                )
                .ok_or((
                    "INVALID_ARGUMENT",
                    "transfer position outside configured world bounds".into(),
                ))?;
                match w
                    .tracer
                    .transfer_voxel(index, *amount_mol, w.tracer_layout.voxel_volume_m3)
                {
                    Ok(actual_mol) => {
                        data = json!({"field":"tracer","position_m":position_m,"requested_mol":amount_mol,"actual_mol":actual_mol,"reason":reason})
                    }
                    Err(e) => {
                        let message = e.to_string();
                        let rejected = ["transfer index out of bounds", "transfer amount and voxel volume must be finite; volume must be positive", "voxel concentration is invalid", "transfer overdraw or concentration overflow", "transfer concentration is not representable", "transfer is too small to represent", "cannot transfer while tracer step is prepared"].iter().any(|text| message == *text);
                        if !rejected {
                            w.state = "FAILED";
                            w.rev = next;
                            r.revision = Some(next);
                            r.tick = Some(DecimalTick(w.tick));
                        }
                        return Err((
                            if rejected {
                                "INVALID_ARGUMENT"
                            } else {
                                "GPU_ERROR"
                            },
                            message,
                        ));
                    }
                }
            }
            Command::FieldSample { field, positions_m } => {
                if field != "tracer" {
                    let kind = crate::field_registry::FieldKind::from_name(field)
                        .map_err(|_| ("UNSUPPORTED", "unknown field".into()))?;
                    let values = positions_m
                        .iter()
                        .map(|&p| {
                            kind.sample(&w.config, p).map_err(|_| {
                                (
                                    "INVALID_ARGUMENT",
                                    "unsupported field or position outside domain".into(),
                                )
                            })
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    let unit = crate::field_registry::registry()
                        .iter()
                        .find(|m| m.name == field)
                        .unwrap()
                        .unit;
                    data = json!({"field":field,"unit":unit,"count":values.len(),"selection":"analytic_field_value_at_requested_position","truncated":false,"values":values});
                } else {
                    let mut values = Vec::with_capacity(positions_m.len());
                    for p in positions_m {
                        let index = tracer_voxel_index(
                            p,
                            w.extent_m,
                            w.tracer_layout.dims,
                            w.tracer_layout.spacing_m,
                        )
                        .ok_or((
                            "INVALID_ARGUMENT",
                            "sample position outside configured world bounds".into(),
                        ))?;
                        values.push(
                            w.tracer
                                .sample(index)
                                .map_err(|e| ("GPU_ERROR", e.to_string()))?,
                        );
                    }
                    data = json!({"field":"tracer","unit":"mol/m3","count":values.len(),"selection":"nearest_cell_center; x-fastest; y-up; half-open cells; upper boundary maps to last cell","truncated":false,"values":values});
                }
            }
            Command::FieldRegion {
                field,
                min_m,
                max_m,
            } => {
                if field != "tracer" {
                    return Err((
                        "UNSUPPORTED",
                        "only tracer region sampling is supported".into(),
                    ));
                }
                if (0..3).any(|axis| min_m[axis] < 0.0 || max_m[axis] > w.extent_m[axis]) {
                    return Err((
                        "INVALID_ARGUMENT",
                        "field region outside configured world bounds".into(),
                    ));
                }
                let h = w.tracer_layout.spacing_m;
                let dims = w.tracer_layout.dims;
                let begin: [u32; 3] = std::array::from_fn(|axis| {
                    ((min_m[axis] / h - 0.5).ceil() as i64).clamp(0, dims[axis] as i64) as u32
                });
                let end: [u32; 3] = std::array::from_fn(|axis| {
                    ((max_m[axis] / h - 0.5).ceil() as i64).clamp(0, dims[axis] as i64) as u32
                });
                let count = (0..3)
                    .try_fold(1usize, |n, axis| {
                        n.checked_mul(end[axis].saturating_sub(begin[axis]) as usize)
                    })
                    .ok_or(("LIMIT_EXCEEDED", "field region voxel count overflow".into()))?;
                if count > 100 {
                    return Err((
                        "LIMIT_EXCEEDED",
                        "field region exceeds 100 voxel readback cap".into(),
                    ));
                }
                let mut voxels = Vec::with_capacity(count);
                for z in begin[2]..end[2] {
                    for y in begin[1]..end[1] {
                        for x in begin[0]..end[0] {
                            let index = x as usize
                                + dims[0] as usize * (y as usize + dims[1] as usize * z as usize);
                            let concentration = w
                                .tracer
                                .sample(index)
                                .map_err(|e| ("GPU_ERROR", e.to_string()))?;
                            voxels.push(json!({"position_m":[(x as f64+0.5)*h,(y as f64+0.5)*h,(z as f64+0.5)*h],"concentration":concentration}));
                        }
                    }
                }
                data = json!({"field":"tracer","unit":"mol/m3","count":count,"selection":"voxel_centers_in_half_open_aabb; x-fastest lexicographic","min_m":min_m,"max_m":max_m,"truncated":false,"voxels":voxels});
            }
            Command::Validate { checks } => {
                if checks
                    .as_ref()
                    .is_some_and(|c| c.iter().any(|s| s != "clock"))
                {
                    return Err(("UNSUPPORTED", "only clock validation available".into()));
                }
                let tick = w.clock.read().map_err(|e| ("GPU_ERROR", e))?;
                if tick != w.tick {
                    return Err(("GPU_ERROR", "GPU clock divergence".into()));
                }
                let expected_field_due = tick / w.field_period_ticks;
                if expected_field_due != w.field_due_count {
                    return Err(("GPU_ERROR", "field schedule divergence".into()));
                }
                data = json!({"gpu_tick":tick.to_string(),"field_period_ticks":w.field_period_ticks,"field_due_count":w.field_due_count,"field_kernel_executed":false})
            }
            _ => unreachable!(),
        };
        data["state"] = json!(w.state);
        w.rev = next;
        r.revision = Some(next);
        r.tick = Some(DecimalTick(w.tick));
        if w.state == "CLOSED" {
            self.worlds.remove(key);
        }
        Ok(data)
    }
}

#[cfg(test)]
mod allocation_failure_tests {
    use super::*;
    use serde_json::json;

    #[test]
    #[ignore = "requires real CUDA; run explicitly for acceptance"]
    fn ordinary_contact_step_separates_approaching_spheres() {
        let mut owner = Owner::new().unwrap();
        let mut config: Value =
            serde_json::from_str(include_str!("../../../experiments/phase1-aquatic.json")).unwrap();
        config["world"]["gravity_m_s2"] = json!([0, 0, 0]);
        for mode in ["stokes_position_contacts", "stokes_reflection"] {
            let created = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"create-contact-world","actor":"test","command":{"type":"create_particle_motion","mode":mode,"config":config}})).unwrap());
            assert!(created.ok, "{:?}", created.error);
            let id = created.session_id.unwrap();
            let mut handles = Vec::new();
            for (rev, x, v) in [(1, 0.0008, 0.004), (2, 0.00081004, -0.004)] {
                let spawned=owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":format!("spawn-{rev}"),"actor":"test","session_id":id,"expected_revision":rev,"command":{"type":"particle_spawn","position_m":[x,0.0008,0.0008],"velocity_m_s":[v,0.0,0.0],"radius_m":0.000005,"mass_kg":1e-12}})).unwrap());
                assert!(spawned.ok, "{:?}", spawned.error);
                let data = spawned.data.unwrap();
                let (slot, generation) =
                    data["entity_id"].as_str().unwrap().split_once(':').unwrap();
                handles.push(crate::arena::Handle {
                    slot: slot.parse().unwrap(),
                    generation: generation.parse().unwrap(),
                });
            }
            let stepped=owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"contact-step","actor":"test","session_id":id,"expected_revision":3,"command":{"type":"step","ticks":1}})).unwrap());
            assert!(stepped.ok, "{:?}", stepped.error);
            let world = &owner.worlds[&id];
            let gap = world.arena.read_position(handles[1]).unwrap()[0]
                - world.arena.read_position(handles[0]).unwrap()[0];
            if mode == "stokes_position_contacts" {
                assert!((gap - 1.0).abs() < 2e-5, "gap={gap}");
            } else {
                assert!(gap < 0.999, "gap={gap}");
            }
            assert_eq!(world.clock.read().unwrap(), 1);
            assert_eq!(world.field_due_count, 1);
        }
    }

    #[test]
    #[ignore = "requires real CUDA; run explicitly for acceptance"]
    fn ordinary_contact_step_solves_closing_three_sphere_chain() {
        let mut owner = Owner::new().unwrap();
        let mut config: Value =
            serde_json::from_str(include_str!("../../../experiments/phase1-aquatic.json")).unwrap();
        config["world"]["gravity_m_s2"] = json!([0, 0, 0]);
        config["clock"]["tick_duration_ns"] = json!("1000");
        let created = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"velocity-chain-create","actor":"test","command":{"type":"create_particle_motion","mode":"stokes_position_contacts","config":config}})).unwrap());
        assert!(created.ok, "{:?}", created.error);
        let id = created.session_id.unwrap();
        for (revision, x, velocity) in [
            (1, 0.000800000, 0.008),
            (2, 0.000810001, 0.0),
            (3, 0.000820002, -0.008),
        ] {
            let spawned = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"velocity-chain-spawn","actor":"test","session_id":id,"expected_revision":revision,"command":{"type":"particle_spawn","position_m":[x,0.0008,0.0008],"velocity_m_s":[velocity,0,0],"radius_m":5e-6,"mass_kg":1e-12}})).unwrap());
            assert!(spawned.ok, "{:?}", spawned.error);
        }
        let stepped = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"velocity-chain-step","actor":"test","session_id":id,"expected_revision":4,"command":{"type":"step","ticks":1}})).unwrap());
        assert!(stepped.ok, "{:?}", stepped.error);
        let world = &owner.worlds[&id];
        let records = world.arena.capture_live_records(3).unwrap();
        let vx = records.iter().map(|r| r.velocity[0]).collect::<Vec<_>>();
        assert!(
            vx.iter().all(|v| v.abs() <= 1.1e-5),
            "inelastic equal-mass chain should converge to its zero center-of-mass speed: {vx:?}"
        );
        assert!(vx.iter().sum::<f32>().abs() <= 1e-6, "{vx:?}");
        assert_eq!(world.tick, 1);
        assert_eq!(world.field_due_count, 1);
    }

    #[test]
    #[ignore = "requires real CUDA; run explicitly for acceptance"]
    fn ordinary_contact_step_rechecks_new_contacts_after_correction() {
        let mut owner = Owner::new().unwrap();
        let mut config: Value =
            serde_json::from_str(include_str!("../../../experiments/phase1-aquatic.json")).unwrap();
        config["world"]["gravity_m_s2"] = json!([0, 0, 0]);
        let created = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"chain-create","actor":"test","command":{"type":"create_particle_motion","mode":"stokes_position_contacts","config":config}})).unwrap());
        assert!(created.ok, "{:?}", created.error);
        let id = created.session_id.unwrap();
        for (revision, x, velocity) in [
            (1, 0.0008, 0.008),
            (2, 0.00081004, 0.0),
            (3, 0.00082005, 0.0),
        ] {
            let spawned = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"chain-spawn","actor":"test","session_id":id,"expected_revision":revision,"command":{"type":"particle_spawn","position_m":[x,0.0008,0.0008],"velocity_m_s":[velocity,0,0],"radius_m":5e-6,"mass_kg":1e-12}})).unwrap());
            assert!(spawned.ok, "{:?}", spawned.error);
        }
        let before = owner.worlds[&id].arena.capture_live_records(3).unwrap();
        let stepped = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"chain-step","actor":"test","session_id":id,"expected_revision":4,"command":{"type":"step","ticks":1}})).unwrap());
        assert!(stepped.ok, "{:?}", stepped.error);
        let world = &owner.worlds[&id];
        let after = world.arena.capture_live_records(3).unwrap();
        assert!(
            after[2].position[0] > before[2].position[0] + 1e-5,
            "third sphere never received the newly formed contact: {before:?} -> {after:?}"
        );
        assert_eq!(world.clock.read().unwrap(), 1);
        assert_eq!(world.field_due_count, 1);
    }

    #[test]
    #[ignore = "requires real CUDA; run explicitly for acceptance"]
    fn ordinary_contact_step_velocity_matches_inelastic_stokes_oracle() {
        let mut owner = Owner::new().expect("CUDA device required");
        let mut config: Value =
            serde_json::from_str(include_str!("../../../experiments/phase1-aquatic.json")).unwrap();
        config["world"]["gravity_m_s2"] = json!([0, 0, 0]);
        config["clock"]["tick_duration_ns"] = json!("1000");
        let created = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"create-velocity-world","actor":"test","command":{"type":"create_particle_motion","mode":"stokes_position_contacts","config":config}})).unwrap());
        assert!(created.ok, "{:?}", created.error);
        let id = created.session_id.unwrap();
        let mut handles = Vec::new();
        for (rev, x, velocity) in [
            (1, 0.0008, [0.004, 0.001, 0.0]),
            (2, 0.000810001, [-0.004, 0.001, 0.0]),
        ] {
            let spawned = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":format!("velocity-spawn-{rev}"),"actor":"test","session_id":id,"expected_revision":rev,"command":{"type":"particle_spawn","position_m":[x,0.0008,0.0008],"velocity_m_s":velocity,"radius_m":0.000005,"mass_kg":1e-12}})).unwrap());
            assert!(spawned.ok, "{:?}", spawned.error);
            let entity_id = spawned.data.unwrap()["entity_id"]
                .as_str()
                .unwrap()
                .to_owned();
            let (slot, generation) = entity_id.split_once(':').unwrap();
            handles.push(crate::arena::Handle {
                slot: slot.parse().unwrap(),
                generation: generation.parse().unwrap(),
            });
        }
        let (dt_s, radius, mass, viscosity) = {
            let world = &owner.worlds[&id];
            (
                world.dt as f64 * 1e-9,
                world.config.particles.radius_m,
                1e-12,
                world.config.world.fluid.dynamic_viscosity_pa_s,
            )
        };
        let decay = (-6.0 * std::f64::consts::PI * viscosity * radius * dt_s / mass).exp();
        assert!(
            0.004 * decay > 0.003,
            "drag must not erase the incoming speed"
        );
        let expected_tangent = [0.001 * decay; 2];
        let expected_normal = 0.5 * (0.004 + -0.004) * decay;
        let stepped = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"velocity-step","actor":"test","session_id":id,"expected_revision":3,"command":{"type":"step","ticks":1}})).unwrap());
        assert!(stepped.ok, "{:?}", stepped.error);
        let world = &owner.worlds[&id];
        let velocities: Vec<_> = handles
            .iter()
            .map(|&handle| world.arena.read_velocity(handle).unwrap())
            .collect();
        for (index, velocity) in velocities.iter().enumerate() {
            let expected_y =
                expected_tangent[index] / (world.scales.length_m / world.scales.time_s);
            let expected_x = expected_normal / (world.scales.length_m / world.scales.time_s);
            assert!(
                (f64::from(velocity[1]) - expected_y).abs() < 2e-5,
                "tangential velocity[{index}]={}; expected {expected_y}",
                velocity[1]
            );
            assert!(
                (f64::from(velocity[0]) - expected_x).abs() < 2e-5,
                "normal velocity[{index}]={}; expected {expected_x}",
                velocity[0]
            );
        }
        let relative_normal_m_s = f64::from(velocities[1][0] - velocities[0][0])
            * world.scales.length_m
            / world.scales.time_s;
        assert!(
            relative_normal_m_s.abs() < 2e-7,
            "post-contact relative normal speed={relative_normal_m_s} m/s"
        );
    }

    #[test]
    #[ignore = "requires real CUDA; run explicitly for acceptance"]
    fn ordinary_step_commits_clock_and_particle_motion() {
        let mut owner = Owner::new().expect("CUDA device required");
        let config: Value =
            serde_json::from_str(include_str!("../../../experiments/phase1-aquatic.json")).unwrap();
        let created = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"create","actor":"test","command":{"type":"create_particle_motion","mode":"gravity_reflection","config":config}})).unwrap());
        assert!(created.ok, "{:?}", created.error);
        let id = created.session_id.unwrap();
        let spawned = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"spawn","actor":"test","session_id":id,"expected_revision":1,"command":{"type":"particle_spawn","position_m":[0.0008,0.0008,0.0008],"velocity_m_s":[0.0,0.0,0.0],"radius_m":0.000005,"mass_kg":1e-12}})).unwrap());
        assert!(spawned.ok, "{:?}", spawned.error);
        let spawn_data = spawned.data.unwrap();
        let handle: crate::arena::Handle = {
            let mut parts = spawn_data["entity_id"].as_str().unwrap().split(':');
            let h = crate::arena::Handle {
                slot: parts.next().unwrap().parse().unwrap(),
                generation: parts.next().unwrap().parse().unwrap(),
            };
            assert!(parts.next().is_none());
            h
        };
        let world = owner.worlds.get_mut(&id).unwrap();
        let before = world.arena.read_position(handle).unwrap();
        let dt_s = world.dt as f64 * 1e-9;
        let expected_dy_m = -4.905 * dt_s * dt_s;
        // A dropped staged motion must leave arena bytes unchanged.
        {
            let dt = world.scales.time(dt_s).unwrap();
            let acceleration = world
                .config
                .world
                .gravity_m_s2
                .map(|g| world.scales.acceleration(g).unwrap());
            let extent = world
                .extent_m
                .map(|e| [0.0, world.scales.length(e).unwrap()]);
            drop(
                world
                    .arena
                    .prepare_closed_box_motion(dt, acceleration, extent)
                    .unwrap(),
            );
        }
        assert_eq!(world.arena.read_position(handle).unwrap(), before);
        let stepped = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"step-motion","actor":"test","session_id":id,"expected_revision":2,"command":{"type":"step","ticks":1}})).unwrap());
        assert!(stepped.ok, "{:?}", stepped.error);
        let world = owner.worlds.get_mut(&id).unwrap();
        assert_eq!(world.tick, 1);
        assert_eq!(world.clock.read().unwrap(), 1);
        let after = world.arena.read_position(handle).unwrap();
        assert!(
            after[1] < before[1],
            "gravity did not move particle: {before:?} -> {after:?}"
        );
        let actual_dy_m = f64::from(after[1] - before[1]) * world.scales.length_m;
        assert!(
            (actual_dy_m - expected_dy_m).abs() <= expected_dy_m.abs() * 0.02 + 1e-12,
            "actual {actual_dy_m}, expected {expected_dy_m}"
        );
    }

    #[test]
    #[ignore = "requires real CUDA; run explicitly for acceptance"]
    fn diagnostic_gravity_tick_command_dispatches_through_owner() {
        let mut owner = Owner::new().expect("CUDA device required");
        let config: Value =
            serde_json::from_str(include_str!("../../../experiments/phase1-aquatic.json")).unwrap();
        let created = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"create","actor":"test","command":{"type":"create","config":config}})).unwrap());
        assert!(created.ok, "{:?}", created.error);
        let id = created.session_id.unwrap();
        let spawned = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"spawn","actor":"test","session_id":id,"expected_revision":1,"command":{"type":"particle_spawn","position_m":[0.0008,0.0008,0.0008],"velocity_m_s":[0.0,0.0,0.0],"radius_m":0.000005,"mass_kg":1e-12}})).unwrap());
        assert!(spawned.ok, "{:?}", spawned.error);
        let ticked = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"diagnostic-gravity-tick","actor":"test","session_id":id,"expected_revision":2,"command":{"type":"diagnostic_gravity_tick"}})).unwrap());
        assert!(ticked.ok, "{:?}", ticked.error);
        assert_eq!(ticked.tick, Some(DecimalTick(1)));
        assert_eq!(ticked.revision, Some(3));
    }

    #[test]
    #[ignore = "requires real CUDA; run explicitly for acceptance"]
    fn failed_growth_preserves_live_session_after_real_tick() {
        let mut owner = Owner::new().expect("CUDA device required");
        let config: Value =
            serde_json::from_str(include_str!("../../../experiments/phase1-aquatic.json"))
                .expect("fixture config");
        let create: Request<Command> = serde_json::from_value(json!({
            "schema_version": 1, "request_id": "create", "actor": "test",
            "command": {"type": "create", "config": config}
        }))
        .unwrap();
        let created = owner.apply(create);
        assert!(created.ok, "{:?}", created.error);
        let id = created.session_id.expect("created session id");
        assert_eq!(owner.worlds.get(&id).unwrap().arena.capacity(), 1);
        let first: Request<Command> = serde_json::from_value(json!({"schema_version":1,"request_id":"spawn-first","actor":"test","session_id":id,"expected_revision":1,"command":{"type":"particle_spawn","position_m":[0.0008,0.0008,0.0008],"velocity_m_s":[0.0,0.0,0.0],"radius_m":0.000005,"mass_kg":1e-12}})).unwrap();
        let first = owner.apply(first);
        assert!(first.ok, "{:?}", first.error);
        let handle_id = first.data.as_ref().unwrap()["entity_id"]
            .as_str()
            .unwrap()
            .to_owned();
        assert_eq!(first.revision, Some(2));
        let step: Request<Command> = serde_json::from_value(json!({
            "schema_version": 1, "request_id": "step", "actor": "test",
            "session_id": id, "expected_revision": 2, "command": {"type": "step", "ticks": 1}
        }))
        .unwrap();
        let stepped = owner.apply(step);
        assert!(stepped.ok, "{:?}", stepped.error);
        assert_eq!(stepped.tick, Some(DecimalTick(1)));
        assert_eq!(stepped.revision, Some(3));
        let (handle, before_position, before_metadata, before_telemetry) = {
            let world = owner.worlds.get_mut(&id).unwrap();
            let mut parts = handle_id.split(':');
            let handle = crate::arena::Handle {
                slot: parts.next().unwrap().parse().unwrap(),
                generation: parts.next().unwrap().parse().unwrap(),
            };
            assert!(parts.next().is_none());
            let position = world.arena.read_position(handle).unwrap();
            let metadata = world.arena.metadata(handle).unwrap();
            let telemetry = world.arena.telemetry();
            assert_eq!(telemetry.overlap_kernel_samples, 0);
            assert!(telemetry.overlap_kernel_ms.is_none());
            world.arena.fail_next_metadata_allocation();
            (handle, position, metadata, telemetry)
        };
        let audit_before_failure = owner.audit.clone();
        let failed: Request<Command> = serde_json::from_value(json!({"schema_version":1,"request_id":"spawn-fail","actor":"test","session_id":id,"expected_revision":3,"command":{"type":"particle_spawn","position_m":[0.0016,0.0016,0.0016],"velocity_m_s":[0.0,0.0,0.0],"radius_m":0.000005,"mass_kg":1e-12}})).unwrap();
        let failed = owner.apply(failed);
        assert!(!failed.ok);
        let error = failed.error.as_ref().unwrap();
        assert_eq!(error.code, "OUT_OF_MEMORY");
        assert!(
            error.message.starts_with("DEVICE_ALLOCATION_FAILED:"),
            "{}",
            error.message
        );
        assert_eq!(failed.revision, Some(3));
        assert_eq!(failed.tick, Some(DecimalTick(1)));
        assert_eq!(owner.audit, audit_before_failure);
        let after_failure = {
            let world = owner.worlds.get_mut(&id).unwrap();
            assert_eq!(world.rev, 3);
            assert_eq!(world.tick, 1);
            assert_eq!(world.arena.capacity(), 1);
            assert_eq!(world.arena.len(), 1);
            let after_overlap = world.arena.telemetry();
            assert_eq!(after_overlap.overlap_kernel_samples, 1);
            assert!(
                after_overlap
                    .overlap_kernel_ms
                    .is_some_and(|ms| ms.is_finite() && ms >= 0.0)
            );
            assert_eq!(world.arena.error_telemetry().failures, 1);
            assert_eq!(after_overlap.d2h_bytes, before_telemetry.d2h_bytes + 4);
            assert_eq!(after_overlap.h2d_bytes, before_telemetry.h2d_bytes);
            assert_eq!(world.arena.read_position(handle).unwrap(), before_position);
            assert_eq!(world.arena.metadata(handle).unwrap(), before_metadata);
            world.arena.telemetry()
        };
        let status: Request<Command> = serde_json::from_value(json!({
            "schema_version": 1, "request_id": "status", "actor": "test",
            "session_id": id, "command": {"type": "status"}
        }))
        .unwrap();
        let status = owner.apply(status);
        assert!(status.ok);
        assert_eq!(status.tick, Some(DecimalTick(1)));
        assert_eq!(status.revision, Some(3));
        assert_eq!(
            owner.worlds.get(&id).unwrap().arena.telemetry(),
            after_failure
        );
        let retry: Request<Command> = serde_json::from_value(json!({"schema_version":1,"request_id":"spawn-retry","actor":"test","session_id":id,"expected_revision":3,"command":{"type":"particle_spawn","position_m":[0.0016,0.0016,0.0016],"velocity_m_s":[0.0,0.0,0.0],"radius_m":0.000005,"mass_kg":1e-12}})).unwrap();
        let retry = owner.apply(retry);
        assert!(retry.ok, "{:?}", retry.error);
        assert_eq!(retry.revision, Some(4));
        assert_eq!(retry.tick, Some(DecimalTick(1)));
        let retry_id = retry.data.as_ref().unwrap()["entity_id"].as_str().unwrap();
        let mut parts = retry_id.split(':');
        let second = crate::arena::Handle {
            slot: parts.next().unwrap().parse().unwrap(),
            generation: parts.next().unwrap().parse().unwrap(),
        };
        assert_eq!(
            owner
                .worlds
                .get(&id)
                .unwrap()
                .arena
                .read_position(second)
                .unwrap(),
            [160.0, 160.0, 160.0]
        );
        let world = owner.worlds.get(&id).unwrap();
        assert_eq!(world.arena.len(), 2);
        assert_eq!(world.arena.read_position(handle).unwrap(), before_position);
        assert_eq!(world.arena.metadata(handle).unwrap(), before_metadata);
        assert!(world.arena.telemetry().d2h_bytes >= after_failure.d2h_bytes);
        assert_eq!(world.rev, 4);
        assert_eq!(world.tick, 1);
    }

    #[test]
    #[ignore = "requires real CUDA; run explicitly for acceptance"]
    fn audited_static_environment_updates_commit_without_advancing_tick() {
        let mut owner = Owner::new().expect("CUDA device required");
        let config: Value =
            serde_json::from_str(include_str!("../../../experiments/phase1-aquatic.json")).unwrap();
        let create: Request<Command> = serde_json::from_value(json!({"schema_version":1,"request_id":"create-env","actor":"integration-test","command":{"type":"create","config":config}})).unwrap();
        let created = owner.apply(create);
        assert!(created.ok, "{:?}", created.error);
        let id = created.session_id.unwrap();
        let apply = |owner: &mut Owner, rev, command, request_id: &str| {
            owner.apply(Request {
                schema_version: 1,
                request_id: request_id.into(),
                session_id: Some(id.clone()),
                expected_revision: Some(rev),
                actor: Some("integration-test".into()),
                command,
            })
        };
        let temperature = apply(
            &mut owner,
            1,
            Command::FieldSetTemperature {
                temperature_k: 310.0,
                reason: "controlled warming".into(),
            },
            "temperature",
        );
        assert!(temperature.ok, "{:?}", temperature.error);
        assert_eq!(temperature.tick, Some(DecimalTick(0)));
        assert_eq!(
            temperature.data.as_ref().unwrap()["actual_temperature_k"],
            310.0
        );
        assert_eq!(
            owner.audit.last().unwrap()["result"]["actual_temperature_k"],
            310.0
        );
        let light = apply(
            &mut owner,
            2,
            Command::FieldSetLight {
                surface_irradiance_w_m2: 250.0,
                attenuation_m_inv: 20.0,
                reason: "lamp change".into(),
            },
            "light",
        );
        assert!(light.ok, "{:?}", light.error);
        assert_eq!(light.tick, Some(DecimalTick(0)));
        let sample = owner.apply(Request {
            schema_version: 1,
            request_id: "read-env".into(),
            session_id: Some(id.clone()),
            expected_revision: None,
            actor: None,
            command: Command::FieldSample {
                field: "temperature".into(),
                positions_m: vec![[0.001, 0.001, 0.001]],
            },
        });
        assert!(sample.ok, "{:?}", sample.error);
        assert_eq!(sample.data.as_ref().unwrap()["values"][0], 310.0);
        let sample_light = owner.apply(Request {
            schema_version: 1,
            request_id: "read-light".into(),
            session_id: Some(id.clone()),
            expected_revision: None,
            actor: None,
            command: Command::FieldSample {
                field: "light".into(),
                positions_m: vec![[0.001, 0.001, 0.001]],
            },
        });
        assert!(sample_light.ok);
        let expected = 250.0 * (-20.0_f64 * (0.0032 - 0.001)).exp();
        assert!(
            (sample_light.data.as_ref().unwrap()["values"][0]
                .as_f64()
                .unwrap()
                - expected)
                .abs()
                < 1e-10
        );
        let before = owner.audit.len();
        let stale = apply(
            &mut owner,
            2,
            Command::FieldSetTemperature {
                temperature_k: 290.0,
                reason: "stale".into(),
            },
            "stale",
        );
        assert!(!stale.ok);
        assert_eq!(stale.error.as_ref().unwrap().code, "CONFLICT");
        let invalid = apply(
            &mut owner,
            3,
            Command::FieldSetTemperature {
                temperature_k: f64::NAN,
                reason: "invalid".into(),
            },
            "invalid",
        );
        assert!(!invalid.ok);
        assert_eq!(invalid.error.as_ref().unwrap().code, "INVALID_ARGUMENT");
        assert_eq!(owner.audit.len(), before);
        assert_eq!(
            owner.worlds.get(&id).unwrap().config.fields.temperature_k,
            310.0
        );
        assert_eq!(owner.worlds.get(&id).unwrap().tick, 0);
    }
}
