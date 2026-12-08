use ash::vk;
use cudarc::driver::{CudaContext, sys};
use genesis_engine::session::Owner;
use serde_json::{Value, json};
use std::{
    fs::File,
    os::windows::io::{AsRawHandle, BorrowedHandle, FromRawHandle},
    ptr,
    sync::Arc,
    time::Instant,
};

fn cuda(result: sys::CUresult) -> Result<(), String> {
    if result == sys::CUresult::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(format!("CUDA handoff: {result:?}"))
    }
}

struct VulkanSemaphore<'a>(&'a ash::Device, vk::Semaphore);
impl Drop for VulkanSemaphore<'_> {
    fn drop(&mut self) {
        unsafe { self.0.destroy_semaphore(self.1, None) };
    }
}
struct ImportedSemaphore {
    ctx: Arc<CudaContext>,
    semaphore: sys::CUexternalSemaphore,
    _handle: File,
}
impl Drop for ImportedSemaphore {
    fn drop(&mut self) {
        if self.ctx.bind_to_thread().is_ok() && cuda(unsafe { sys::cuCtxSynchronize() }).is_ok() {
            let _ = unsafe { sys::cuDestroyExternalSemaphore(self.semaphore) };
        }
    }
}
impl ImportedSemaphore {
    fn sync_operation(&self, wait: bool) -> Result<(), String> {
        self.ctx.bind_to_thread().map_err(|e| e.to_string())?;
        // The binary semaphore uses default flags and no timeline value.
        cuda(unsafe {
            if wait {
                sys::cuWaitExternalSemaphoresAsync(
                    &self.semaphore,
                    &std::mem::zeroed(),
                    1,
                    ptr::null_mut(),
                )
            } else {
                sys::cuSignalExternalSemaphoresAsync(
                    &self.semaphore,
                    &std::mem::zeroed(),
                    1,
                    ptr::null_mut(),
                )
            }
        })?;
        cuda(unsafe { sys::cuCtxSynchronize() })
    }
}

fn semaphore<'a>(
    instance: &ash::Instance,
    device: &'a ash::Device,
    ctx: &Arc<CudaContext>,
) -> Result<(VulkanSemaphore<'a>, ImportedSemaphore), String> {
    let kind = vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32;
    let mut export = vk::ExportSemaphoreCreateInfo::default().handle_types(kind);
    let sem = VulkanSemaphore(
        device,
        unsafe {
            device.create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut export),
                None,
            )
        }
        .map_err(|e| format!("create semaphore: {e:?}"))?,
    );
    let handle = unsafe {
        ash::khr::external_semaphore_win32::Device::new(instance, device)
            .get_semaphore_win32_handle(
                &vk::SemaphoreGetWin32HandleInfoKHR::default()
                    .semaphore(sem.1)
                    .handle_type(kind),
            )
    }
    .map_err(|e| format!("export semaphore: {e:?}"))?;
    if handle == 0 {
        return Err("null external semaphore handle".into());
    }
    let handle = unsafe { File::from_raw_handle(handle as _) };
    ctx.bind_to_thread().map_err(|e| e.to_string())?;
    let desc = sys::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC {
        type_: sys::CUexternalSemaphoreHandleType::CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32,
        handle: sys::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_st__bindgen_ty_1 {
            win32: sys::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_st__bindgen_ty_1__bindgen_ty_1 {
                handle: handle.as_raw_handle(),
                name: ptr::null(),
            },
        },
        flags: 0,
        reserved: [0; 16],
    };
    let mut imported = ptr::null_mut();
    cuda(unsafe { sys::cuImportExternalSemaphore(&mut imported, &desc) })?;
    Ok((
        sem,
        ImportedSemaphore {
            ctx: ctx.clone(),
            semaphore: imported,
            _handle: handle,
        },
    ))
}

pub unsafe fn run(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    device: &ash::Device,
    family: u32,
    buffer: vk::Buffer,
    bytes: u64,
    memory_handle: vk::HANDLE,
) -> Result<(), String> {
    let mut id = vk::PhysicalDeviceIDProperties::default();
    unsafe {
        instance.get_physical_device_properties2(
            physical,
            &mut vk::PhysicalDeviceProperties2::default().push_next(&mut id),
        );
    }
    let devices = CudaContext::device_count().map_err(|e| e.to_string())?;
    let mut matched = None;
    for ordinal in 0..devices {
        let ctx = CudaContext::new(ordinal as usize).map_err(|e| e.to_string())?;
        if ctx
            .uuid()
            .map_err(|e| e.to_string())?
            .bytes
            .map(|x| x as u8)
            == id.device_uuid
        {
            matched = Some(ctx);
            break;
        }
    }
    let ctx = matched.ok_or("no matching CUDA adapter for arena draw")?;
    let mut owner = Owner::with_cuda_context(ctx.clone());
    let handle = unsafe { BorrowedHandle::borrow_raw(memory_handle as _) }
        .try_clone_to_owned()
        .map_err(|e| e.to_string())?;
    let mut target = unsafe {
        owner.import_vulkan_render_target(handle.into(), id.device_uuid, bytes, 4096, false)
    }?;
    let (ready_vk, ready_cuda) = semaphore(instance, device, &ctx)?;
    let (release_vk, release_cuda) = semaphore(instance, device, &ctx)?;
    let mut config: Value = serde_json::from_str(include_str!("../../phase1-aquatic.json"))
        .map_err(|e| e.to_string())?;
    config["world"]["gravity_m_s2"] = json!([0, 0, 0]);
    let mut request = |command: Value,
                       session: Option<(&str, u64)>|
     -> Result<(String, u64), String> {
        let mut value =
            json!({"schema_version":1,"request_id":"m6-arena","actor":"m6-test","command":command});
        if let Some((sid, rev)) = session {
            value["session_id"] = json!(sid);
            value["expected_revision"] = json!(rev);
        }
        let response = owner.apply(serde_json::from_value(value).map_err(|e| e.to_string())?);
        if !response.ok {
            return Err(format!("session request: {:?}", response.error));
        }
        Ok((
            response.session_id.ok_or("missing session")?,
            response.revision.ok_or("missing revision")?,
        ))
    };
    let (sid, revision) = request(
        json!({"type":"create_particle_motion","mode":"gravity_reflection","config":config}),
        None,
    )?;
    let (_, revision) = request(
        json!({"type":"particle_spawn","position_m":[0.0008,0.0016,0.0016],"velocity_m_s":[1.6,0,0],"radius_m":0.0002,"mass_kg":1e-12}),
        Some((&sid, revision)),
    )?;
    let queue = unsafe { device.get_device_queue(family, 0) };
    let mut frame = |owner: &Owner,
                     revision,
                     expected_tick,
                     expected_pixels|
     -> Result<(), String> {
        let wall = Instant::now();
        if owner
            .validate_external_frame(&sid, revision + 1, &target)
            .is_ok()
        {
            return Err("external frame preflight accepted a stale/future revision".into());
        }
        let predicted = owner.validate_external_frame(&sid, revision, &target)?;
        let stamp = unsafe { owner.pack_committed_external_frame(&sid, revision, &mut target) }?;
        if stamp != predicted
            || stamp.tick != expected_tick
            || stamp.revision != revision
            || stamp.active_particles != 1
        {
            return Err(format!("frame stamp: {stamp:?}"));
        }
        ready_cuda.sync_operation(false)?;
        let result = unsafe {
            super::offscreen_draw::draw_offscreen_with_release_and_allocations(
                instance,
                physical,
                device,
                queue,
                family,
                buffer,
                ready_vk.1,
                Some(release_vk.1),
                Some(1),
            )
        }?;
        release_cuda.sync_operation(true)?;
        if result.pixels != expected_pixels {
            return Err(format!(
                "arena pixels at tick {expected_tick}: {:?}",
                result.pixels
            ));
        }
        println!(
            "ARENA_SHARED_DRAW tick={} revision={} particles={} allocation=arena-export-0 shared_allocation_bytes={bytes} particle_source=resident_cuda_to_imported_vulkan_buffer diagnostic_pixel_bytes=8 frame_path_wall_ns={} image_bytes={} readback_bytes={} pixels={:?}",
            stamp.tick,
            stamp.revision,
            stamp.active_particles,
            wall.elapsed().as_nanos(),
            result.owned_allocations.image,
            result.owned_allocations.readback,
            result.pixels
        );
        Ok(())
    };
    let orange = [255, 127, 0, 255];
    let black = [0, 0, 0, 255];
    frame(&owner, revision, 0, [orange, black])?;
    let step = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"m6-step","actor":"m6-test","session_id":sid,"expected_revision":revision,"command":{"type":"step","ticks":1}})).map_err(|e| e.to_string())?);
    if !step.ok {
        return Err(format!("Step: {:?}", step.error));
    }
    frame(
        &owner,
        step.revision.ok_or("Step revision missing")?,
        1,
        [black, orange],
    )?;
    Ok(())
}
