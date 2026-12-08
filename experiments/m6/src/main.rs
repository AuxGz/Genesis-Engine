use ash::vk;
use std::ffi::CStr;
#[cfg(windows)]
mod live_arena_draw;
#[cfg(windows)]
mod offscreen_draw;

mod semaphore_export;
#[cfg(windows)]
mod semaphore_import;
#[cfg(windows)]
unsafe fn main_import_semaphore(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    handle: vk::HANDLE,
) -> Result<(), String> {
    unsafe { semaphore_import::import_and_roundtrip(instance, physical, handle) }
}

fn main() {
    cuda_driver_probe();
    if let Err(error) = probe() {
        eprintln!("M6_BLOCKED: {error}");
        std::process::exit(2);
    }
}

#[cfg(windows)]
fn cuda_driver_probe() {
    use std::ffi::{c_char, c_int, c_void};
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    unsafe {
        let module = LoadLibraryA(c"nvcuda.dll".as_ptr());
        if module.is_null() {
            println!(
                "CUDA_DRIVER load=nvcuda.dll failed win32_error={}",
                std::io::Error::last_os_error()
            );
            return;
        }
        let symbols = [
            "cuInit",
            "cuDriverGetVersion",
            "cuDeviceGetCount",
            "cuDeviceGet",
            "cuDeviceGetUuid_v2",
            "cuDeviceGetUuid",
            "cuImportExternalMemory",
            "cuExternalMemoryGetMappedBuffer",
            "cuMemcpyHtoD_v2",
            "cuMemcpyDtoH_v2",
            "cuDestroyExternalMemory",
            "cuImportExternalSemaphore",
            "cuSignalExternalSemaphoresAsync",
            "cuWaitExternalSemaphoresAsync",
            "cuDestroyExternalSemaphore",
        ];
        println!("CUDA_DRIVER module=nvcuda.dll");
        for symbol in symbols {
            let name = std::ffi::CString::new(symbol).unwrap();
            let found = !GetProcAddress(module, name.as_ptr()).is_null();
            println!(
                " CUDA_SYMBOL {symbol}={}",
                if found { "available" } else { "missing" }
            );
        }
        type CuInit = unsafe extern "system" fn(u32) -> c_int;
        type CuVersion = unsafe extern "system" fn(*mut c_int) -> c_int;
        let init = GetProcAddress(module, c"cuInit".as_ptr());
        let version = GetProcAddress(module, c"cuDriverGetVersion".as_ptr());
        if !init.is_null() && !version.is_null() {
            let mut driver_version = 0;
            let init_rc = std::mem::transmute::<*mut c_void, CuInit>(init)(0);
            let version_rc =
                std::mem::transmute::<*mut c_void, CuVersion>(version)(&mut driver_version);
            println!(
                " CUDA_CALL cuInit={init_rc} cuDriverGetVersion_rc={version_rc} version={driver_version}"
            );
        }
    }
}

#[cfg(not(windows))]
fn cuda_driver_probe() {
    println!("CUDA_DRIVER probe requires Windows");
}

#[cfg(windows)]
fn export_win32_buffer(
    _entry: &ash::Entry,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
) -> Result<(), String> {
    let extensions = [
        ash::khr::external_memory_win32::NAME.as_ptr(),
        ash::khr::external_semaphore_win32::NAME.as_ptr(),
    ];
    let queue_index = unsafe { instance.get_physical_device_queue_family_properties(physical) }
        .iter()
        .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS))
        .ok_or("no graphics queue")? as u32;
    let priorities = [1.0_f32];
    let queue_info = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(queue_index)
        .queue_priorities(&priorities)];
    let device = unsafe {
        instance.create_device(
            physical,
            &vk::DeviceCreateInfo::default()
                .queue_create_infos(&queue_info)
                .enabled_extension_names(&extensions),
            None,
        )
    }
    .map_err(|e| format!("create export device: {e:?}"))?;
    let result = (|| {
        let mut ext_buffer = vk::ExternalMemoryBufferCreateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);
        let buffer_info = vk::BufferCreateInfo::default()
            .size(4096)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::VERTEX_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .push_next(&mut ext_buffer);
        let buffer = unsafe { device.create_buffer(&buffer_info, None) }
            .map_err(|e| format!("create external buffer: {e:?}"))?;
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
        let memory_props = unsafe { instance.get_physical_device_memory_properties(physical) };
        let memory_type = (0..memory_props.memory_type_count)
            .find(|&i| {
                requirements.memory_type_bits & (1 << i) != 0
                    && memory_props.memory_types[i as usize]
                        .property_flags
                        .contains(
                            vk::MemoryPropertyFlags::HOST_VISIBLE
                                | vk::MemoryPropertyFlags::HOST_COHERENT,
                        )
            })
            .ok_or("no compatible host-visible coherent memory type")?;
        let mut export_alloc = vk::ExportMemoryAllocateInfo::default()
            .handle_types(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type)
            .push_next(&mut export_alloc);
        let memory = unsafe { device.allocate_memory(&alloc, None) }
            .map_err(|e| format!("allocate export memory: {e:?}"))?;
        unsafe { device.bind_buffer_memory(buffer, memory, 0) }
            .map_err(|e| format!("bind export memory: {e:?}"))?;
        let win32 = ash::khr::external_memory_win32::Device::new(instance, &device);
        let handle = unsafe {
            win32.get_memory_win32_handle(
                &vk::MemoryGetWin32HandleInfoKHR::default()
                    .memory(memory)
                    .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32),
            )
        }
        .map_err(|e| format!("export Win32 handle: {e:?}"))?;
        if handle == 0 {
            return Err("export returned null HANDLE".into());
        }
        println!(
            "WIN32_EXPORT buffer_bytes=4096 allocation_bytes={} handle={handle:#x} valid=true",
            requirements.size
        );
        let sem_result = unsafe {
            export_win32_buffer_semaphore_handoff(
                instance,
                physical,
                &device,
                queue_index,
                buffer,
                memory,
                requirements.size,
                handle,
            )
        };
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn CloseHandle(handle: vk::HANDLE) -> i32;
        }
        let close_ok = unsafe { CloseHandle(handle) } != 0;
        if !close_ok {
            return Err(format!(
                "CloseHandle failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        println!("WIN32_EXPORT handle_closed=true");
        unsafe {
            device.destroy_buffer(buffer, None);
            device.free_memory(memory, None);
        }
        sem_result?;
        Ok(())
    })();
    unsafe {
        device.destroy_device(None);
    }
    result
}

#[cfg(windows)]
unsafe fn export_win32_buffer_semaphore_handoff(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    device: &ash::Device,
    queue_index: u32,
    source: vk::Buffer,
    _memory: vk::DeviceMemory,
    allocation_size: vk::DeviceSize,
    memory_handle: vk::HANDLE,
) -> Result<(), String> {
    if std::env::args().any(|arg| arg == "--draw-arena") {
        return unsafe {
            live_arena_draw::run(
                instance,
                physical,
                device,
                queue_index,
                source,
                allocation_size,
                memory_handle,
            )
        };
    }
    let result = (|| {
        let mut export = vk::ExportSemaphoreCreateInfo::default()
            .handle_types(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32);
        let semaphore = unsafe {
            device.create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut export),
                None,
            )
        }
        .map_err(|e| format!("create buffer handoff semaphore: {e:?}"))?;
        let win32 = ash::khr::external_semaphore_win32::Device::new(instance, device);
        let semaphore_handle = unsafe {
            win32.get_semaphore_win32_handle(
                &vk::SemaphoreGetWin32HandleInfoKHR::default()
                    .semaphore(semaphore)
                    .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32),
            )
        }
        .map_err(|e| format!("export buffer handoff semaphore: {e:?}"))?;
        if semaphore_handle == 0 {
            unsafe { device.destroy_semaphore(semaphore, None) };
            return Err("buffer handoff semaphore handle is null".into());
        }
        let draw = std::env::args().any(|arg| arg == "--draw");
        let cuda = unsafe {
            import_and_map_cuda(
                instance,
                physical,
                memory_handle,
                allocation_size,
                semaphore_handle,
                draw,
                None,
            )
        };
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn CloseHandle(handle: vk::HANDLE) -> i32;
        }
        let closed = unsafe { CloseHandle(semaphore_handle) } != 0;
        if let Err(e) = cuda {
            unsafe { device.destroy_semaphore(semaphore, None) };
            return Err(e);
        }
        if !closed {
            unsafe { device.destroy_semaphore(semaphore, None) };
            return Err("semaphore export handle close failed".into());
        }
        if draw {
            let queue = unsafe { device.get_device_queue(queue_index, 0) };
            let mut export = vk::ExportSemaphoreCreateInfo::default()
                .handle_types(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32);
            let release = match unsafe {
                device.create_semaphore(
                    &vk::SemaphoreCreateInfo::default().push_next(&mut export),
                    None,
                )
            } {
                Ok(release) => release,
                Err(e) => {
                    unsafe { device.destroy_semaphore(semaphore, None) };
                    return Err(format!("create draw release semaphore: {e:?}"));
                }
            };
            let mut next_export = vk::ExportSemaphoreCreateInfo::default()
                .handle_types(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32);
            let next_signal = match unsafe {
                device.create_semaphore(
                    &vk::SemaphoreCreateInfo::default().push_next(&mut next_export),
                    None,
                )
            } {
                Ok(s) => s,
                Err(e) => {
                    unsafe {
                        device.destroy_semaphore(release, None);
                        device.destroy_semaphore(semaphore, None);
                    }
                    return Err(format!("create second draw signal: {e:?}"));
                }
            };
            let results = (|| {
                let first = unsafe {
                    offscreen_draw::draw_offscreen_with_release_and_allocations(
                        instance,
                        physical,
                        device,
                        queue,
                        queue_index,
                        source,
                        semaphore,
                        Some(release),
                        None,
                    )
                }?;
                let export_handle = |s| {
                    unsafe {
                        win32.get_semaphore_win32_handle(
                            &vk::SemaphoreGetWin32HandleInfoKHR::default()
                                .semaphore(s)
                                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32),
                        )
                    }
                    .map_err(|e| format!("export draw semaphore: {e:?}"))
                };
                let waited = export_handle(release)?;
                let signal = match export_handle(next_signal) {
                    Ok(handle) => handle,
                    Err(e) => {
                        unsafe { CloseHandle(waited) };
                        return Err(e);
                    }
                };
                let rewritten = unsafe {
                    import_and_map_cuda(
                        instance,
                        physical,
                        memory_handle,
                        allocation_size,
                        signal,
                        true,
                        Some(waited),
                    )
                };
                let a = unsafe { CloseHandle(waited) };
                let b = unsafe { CloseHandle(signal) };
                rewritten?;
                if a == 0 || b == 0 {
                    return Err("draw semaphore handle close failed".into());
                }
                let second = unsafe {
                    offscreen_draw::draw_offscreen(
                        instance,
                        physical,
                        device,
                        queue,
                        queue_index,
                        source,
                        next_signal,
                    )
                }?;
                Ok::<_, String>((first, second))
            })();
            unsafe {
                device.destroy_semaphore(next_signal, None);
                device.destroy_semaphore(release, None);
                device.destroy_semaphore(semaphore, None);
            }
            let (first, second) = results?;
            let [foreground, background] = first.pixels;
            let owned = first.owned_allocations;
            if owned.image == 0 || owned.readback == 0 {
                return Err("missing owned allocation sizes".into());
            }
            println!(
                "VULKAN_OWNED_DRAW_ALLOC image_bytes={} readback_bytes={} total_bytes={} shared_vertex_backing_excluded=true",
                owned.image,
                owned.readback,
                owned.total()
            );
            if !(foreground[0] == 255
                && (127..=128).contains(&foreground[1])
                && foreground[2..] == [0, 255]
                && background == [0, 0, 0, 255]
                && second == [background, foreground])
            {
                return Err(format!(
                    "offscreen output mismatch: {foreground:?} {background:?}, second={second:?}"
                ));
            }
            println!(
                "VULKAN_DRAW_VERIFY source=shared_cuda_vertex_buffer foreground={foreground:?} background={background:?} second={second:?} roundtrip=ok result=ok"
            );
            return Ok(());
        }
        let staging_info = vk::BufferCreateInfo::default()
            .size(64)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let staging = unsafe { device.create_buffer(&staging_info, None) }
            .map_err(|e| format!("create bounded diagnostic buffer: {e:?}"))?;
        let req = unsafe { device.get_buffer_memory_requirements(staging) };
        let props = unsafe { instance.get_physical_device_memory_properties(physical) };
        let mt = (0..props.memory_type_count)
            .find(|&i| {
                req.memory_type_bits & (1 << i) != 0
                    && props.memory_types[i as usize].property_flags.contains(
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )
            })
            .ok_or("no host-visible coherent diagnostic memory")?;
        let staging_memory = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(mt),
                None,
            )
        }
        .map_err(|e| format!("allocate diagnostic memory: {e:?}"))?;
        unsafe { device.bind_buffer_memory(staging, staging_memory, 0) }
            .map_err(|e| format!("bind diagnostic memory: {e:?}"))?;
        let cmd_pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(queue_index),
                None,
            )
        }
        .map_err(|e| format!("create handoff command pool: {e:?}"))?;
        let cmds = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| format!("allocate handoff command buffer: {e:?}"))?;
        let cmd = cmds[0];
        unsafe { device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()) }
            .map_err(|e| format!("begin handoff command buffer: {e:?}"))?;
        let acquire = [vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
            .dst_queue_family_index(queue_index)
            .buffer(source)
            .offset(0)
            .size(64)];
        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &acquire,
                &[],
            );
            device.cmd_copy_buffer(cmd, source, staging, &[vk::BufferCopy::default().size(64)]);
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[],
                &[vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(staging)
                    .offset(0)
                    .size(64)],
                &[],
            );
            device.end_command_buffer(cmd)
        }
        .map_err(|e| format!("end handoff command buffer: {e:?}"))?;
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| format!("create diagnostic fence: {e:?}"))?;
        let wait_stages = [vk::PipelineStageFlags::TRANSFER];
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(std::slice::from_ref(&semaphore))
            .wait_dst_stage_mask(&wait_stages)
            .command_buffers(&cmds);
        let queue = unsafe { device.get_device_queue(queue_index, 0) };
        let submitted = unsafe { device.queue_submit(queue, &[submit], fence) }
            .map_err(|e| format!("submit Vulkan CUDA-wait/copy transaction: {e:?}"));
        let copy_result = match submitted {
            Err(error) => Err(error),
            Ok(()) => match unsafe { device.wait_for_fences(&[fence], true, 5_000_000_000) } {
                Ok(()) => {
                    let mapped = unsafe {
                        device.map_memory(staging_memory, 0, 64, vk::MemoryMapFlags::empty())
                    }
                    .map_err(|e| format!("map diagnostic result: {e:?}"))?;
                    let actual = unsafe { std::slice::from_raw_parts(mapped.cast::<u32>(), 16) };
                    let expected: [u32; 16] = std::array::from_fn(|i| 0x4d36_0000_u32 | i as u32);
                    let mismatch = actual.iter().zip(expected).position(|(a, e)| *a != e);
                    let actual_mismatch = mismatch.map(|i| (i, actual[i]));
                    unsafe { device.unmap_memory(staging_memory) };
                    if let Some((i, actual)) = actual_mismatch {
                        Err(format!(
                            "VULKAN_COPY_VERIFY mismatch index={i} expected={:#010x} actual={actual:#010x}",
                            expected[i]
                        ))
                    } else {
                        println!(
                            "VULKAN_COPY_VERIFY bytes=64 pattern=u32 result=ok; bounded host diagnostic only (not a draw or zero-copy claim)"
                        );
                        Ok(())
                    }
                }
                Err(error) => {
                    let idle = unsafe { device.queue_wait_idle(queue) };
                    if let Err(idle_error) = idle {
                        Err(format!(
                            "wait Vulkan copy fence (5s): {error:?}; queue drain failed: {idle_error:?}"
                        ))
                    } else {
                        Err(format!("wait Vulkan copy fence (5s): {error:?}"))
                    }
                }
            },
        };
        unsafe {
            device.destroy_fence(fence, None);
            device.free_command_buffers(cmd_pool, &cmds);
            device.destroy_command_pool(cmd_pool, None);
            device.destroy_buffer(staging, None);
            device.free_memory(staging_memory, None);
            device.destroy_semaphore(semaphore, None);
        }
        copy_result?;
        Ok(())
    })();
    result
}

#[cfg(windows)]
unsafe fn import_and_map_cuda(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    handle: vk::HANDLE,
    allocation_size: vk::DeviceSize,
    semaphore_handle: vk::HANDLE,
    draw: bool,
    wait_handle: Option<vk::HANDLE>,
) -> Result<(), String> {
    use cudarc::driver::{self, sys};
    let mut id = vk::PhysicalDeviceIDProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
    unsafe { instance.get_physical_device_properties2(physical, &mut props2) };
    // Require exact device UUID match before creating context or importing allocation.
    // Ash queried this UUID from same VkPhysicalDevice being exported.
    driver::result::init().map_err(|e| format!("CUDA init: {e}"))?;
    let count =
        driver::result::device::get_count().map_err(|e| format!("CUDA device count: {e}"))?;
    for ordinal in 0..count {
        let dev = driver::result::device::get(ordinal)
            .map_err(|e| format!("CUDA device {ordinal}: {e}"))?;
        let uuid = driver::result::device::get_uuid(dev).map_err(|e| format!("CUDA UUID: {e}"))?;
        let cuda_uuid = unsafe { std::slice::from_raw_parts(uuid.bytes.as_ptr(), 16) };
        if cuda_uuid.iter().map(|&byte| byte as u8).eq(id.device_uuid) {
            println!("CUDA_MATCH ordinal={ordinal} uuid={:02x?}", id.device_uuid);
            let mut ctx = std::ptr::null_mut();
            let ctx_create = unsafe { sys::cuCtxCreate_v4(&mut ctx, std::ptr::null_mut(), 0, dev) };
            if ctx_create != sys::CUresult::CUDA_SUCCESS {
                return Err(format!("CUDA context create: {ctx_create:?}"));
            }
            let raw = handle as *mut std::ffi::c_void;
            let sem_desc = sys::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_st {
                type_: sys::CUexternalSemaphoreHandleType_enum::CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32,
                handle: sys::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_st__bindgen_ty_1 {
                    win32: sys::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_st__bindgen_ty_1__bindgen_ty_1 {
                        handle: semaphore_handle as *mut std::ffi::c_void,
                        name: std::ptr::null(),
                    },
                }, flags: 0, reserved: [0; 16],
            };
            let mut cuda_sem = std::ptr::null_mut();
            let sem_import_rc = unsafe { sys::cuImportExternalSemaphore(&mut cuda_sem, &sem_desc) };
            if sem_import_rc != sys::CUresult::CUDA_SUCCESS {
                let _ = unsafe { sys::cuCtxDestroy_v2(ctx) };
                return Err(format!("CUDA import external semaphore: {sem_import_rc:?}"));
            }
            if let Some(handle) = wait_handle {
                let mut wait_desc = sem_desc;
                wait_desc.handle = sys::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_st__bindgen_ty_1 {
                    win32:
                        sys::CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC_st__bindgen_ty_1__bindgen_ty_1 {
                            handle: handle as *mut std::ffi::c_void,
                            name: std::ptr::null(),
                        },
                };
                let mut wait_sem = std::ptr::null_mut();
                let waited = (|| {
                    let rc = unsafe { sys::cuImportExternalSemaphore(&mut wait_sem, &wait_desc) };
                    if rc != sys::CUresult::CUDA_SUCCESS {
                        return Err(format!("CUDA import draw-release semaphore: {rc:?}"));
                    }
                    let params: sys::CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS =
                        unsafe { std::mem::zeroed() };
                    let rc = unsafe {
                        sys::cuWaitExternalSemaphoresAsync(
                            &wait_sem,
                            &params,
                            1,
                            std::ptr::null_mut(),
                        )
                    };
                    if rc != sys::CUresult::CUDA_SUCCESS {
                        return Err(format!("CUDA wait draw release: {rc:?}"));
                    }
                    let rc = unsafe { sys::cuCtxSynchronize() };
                    if rc != sys::CUresult::CUDA_SUCCESS {
                        return Err(format!("CUDA synchronize draw release: {rc:?}"));
                    }
                    Ok(())
                })();
                if !wait_sem.is_null() {
                    let _ = unsafe { sys::cuDestroyExternalSemaphore(wait_sem) };
                }
                if let Err(e) = waited {
                    let _ = unsafe { sys::cuDestroyExternalSemaphore(cuda_sem) };
                    let _ = unsafe { sys::cuCtxDestroy_v2(ctx) };
                    return Err(e);
                }
                println!("CUDA_WAIT_DRAW_RELEASE result=ok");
            }
            let imported = unsafe {
                driver::result::external_memory::import_external_memory_opaque_win32(
                    raw,
                    allocation_size,
                )
            };
            let outcome = match imported {
                Ok(ext) => {
                    println!("CUDA_IMPORT allocation_bytes={allocation_size} result=ok");
                    let mapped =
                        unsafe { driver::result::external_memory::get_mapped_buffer(ext, 0, 4096) };
                    match mapped {
                        Ok(ptr) => {
                            println!("CUDA_MAP offset=0 bytes=4096 result=ok device_ptr={ptr:#x}");
                            let write = (|| {
                                let (source, entry, threads) = if draw {
                                    (
                                        include_bytes!("../triangle.ptx").as_slice(),
                                        c"write_triangle_xy",
                                        3,
                                    )
                                } else {
                                    (
                                        include_bytes!("../pattern.ptx").as_slice(),
                                        c"write_pattern",
                                        16,
                                    )
                                };
                                let ptx = std::ffi::CString::new(source)
                                    .map_err(|e| format!("CUDA PTX fixture: {e}"))?;
                                // This module is owned by the temporary CUDA context. Keep it alive
                                // through the ordered signal and release it on context destruction.
                                let module = unsafe {
                                    driver::result::module::load_data(ptx.as_ptr().cast())
                                }
                                .map_err(|e| format!("CUDA load pattern kernel: {e}"))?;
                                let function = unsafe {
                                    driver::result::module::get_function(module, entry.to_owned())
                                }
                                .map_err(|e| format!("CUDA get pattern kernel: {e}"))?;
                                let mut device_ptr = ptr;
                                let mut flip = if wait_handle.is_some() {
                                    0x8000_0000u32
                                } else {
                                    0
                                };
                                let mut args = [
                                    std::ptr::from_mut(&mut device_ptr).cast(),
                                    std::ptr::from_mut(&mut flip).cast(),
                                ];
                                unsafe {
                                    driver::result::launch_kernel(
                                        function,
                                        (1, 1, 1),
                                        (threads, 1, 1),
                                        0,
                                        std::ptr::null_mut(),
                                        &mut args[..if draw { 2 } else { 1 }],
                                    )
                                }
                                .map_err(|e| format!("CUDA mapped buffer kernel launch: {e}"))
                            })();
                            let signal_params: sys::CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS =
                                unsafe { std::mem::zeroed() };
                            let signal_rc = if write.is_ok() {
                                unsafe {
                                    sys::cuSignalExternalSemaphoresAsync(
                                        [cuda_sem].as_ptr(),
                                        &signal_params,
                                        1,
                                        std::ptr::null_mut(),
                                    )
                                }
                            } else {
                                sys::CUresult::CUDA_ERROR_UNKNOWN
                            };
                            let signal_sync = if signal_rc == sys::CUresult::CUDA_SUCCESS {
                                unsafe { sys::cuCtxSynchronize() }
                            } else {
                                signal_rc
                            };
                            let verification = write.and_then(|()| {
                                if signal_rc != sys::CUresult::CUDA_SUCCESS || signal_sync != sys::CUresult::CUDA_SUCCESS {
                                    return Err(format!("CUDA write/signal before Vulkan wait failed signal={signal_rc:?} sync={signal_sync:?}"));
                                }
                                println!("CUDA_WRITE_SIGNAL bytes={} source=kernel result=ok", if draw {24} else {64});
                                Ok(())
                            });
                            let destroy_sem = unsafe { sys::cuDestroyExternalSemaphore(cuda_sem) };
                            let freed = unsafe { driver::result::memory_free(ptr) }
                                .map_err(|e| format!("CUDA mapped pointer free: {e}"));
                            let destroyed = unsafe {
                                driver::result::external_memory::destroy_external_memory(ext)
                            }
                            .map_err(|e| format!("CUDA external memory destroy: {e}"));
                            verification.and_then(|()| {
                                if destroy_sem != sys::CUresult::CUDA_SUCCESS {
                                    return Err(format!(
                                        "CUDA external semaphore destroy: {destroy_sem:?}"
                                    ));
                                }
                                freed?;
                                destroyed
                            })
                        }
                        Err(e) => {
                            let _ = unsafe {
                                driver::result::external_memory::destroy_external_memory(ext)
                            };
                            Err(format!("CUDA map: {e}"))
                        }
                    }
                }
                Err(e) => Err(format!("CUDA import: {e}")),
            };
            let ctx_destroy = unsafe { sys::cuCtxDestroy_v2(ctx) };
            if ctx_destroy != sys::CUresult::CUDA_SUCCESS {
                return Err(format!("CUDA context destroy: {ctx_destroy:?}"));
            }
            return outcome;
        }
    }

    Err("no CUDA device UUID matches Vulkan physical device".into())
}

#[cfg(not(windows))]
unsafe fn export_win32_buffer_semaphore_handoff(
    _: &ash::Instance,
    _: vk::PhysicalDevice,
    _: vk::Buffer,
    _: vk::DeviceMemory,
    _: vk::DeviceSize,
    _: vk::HANDLE,
) -> Result<(), String> {
    Ok(())
}

#[cfg(not(windows))]
fn export_win32_buffer(
    _: &ash::Entry,
    _: &ash::Instance,
    _: vk::PhysicalDevice,
) -> Result<(), String> {
    Ok(())
}

fn probe() -> Result<(), String> {
    let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("load Vulkan loader: {e}"))?;
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_2);
    let instance = unsafe {
        entry.create_instance(
            &vk::InstanceCreateInfo::default().application_info(&app),
            None,
        )
    }
    .map_err(|e| format!("vkCreateInstance: {e:?}"))?;
    let result = (|| {
        for physical in unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| format!("enumerate: {e:?}"))?
        {
            let props = unsafe { instance.get_physical_device_properties(physical) };
            let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy();
            let mut id = vk::PhysicalDeviceIDProperties::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
            unsafe { instance.get_physical_device_properties2(physical, &mut props2) };
            println!(
                "DEVICE {name} vendor={:#x} id={:#x} api={}.{}.{} uuid={:02x?}",
                props.vendor_id,
                props.device_id,
                vk::api_version_major(props.api_version),
                vk::api_version_minor(props.api_version),
                vk::api_version_patch(props.api_version),
                id.device_uuid
            );
            let exts = unsafe { instance.enumerate_device_extension_properties(physical) }
                .map_err(|e| format!("extensions {name}: {e:?}"))?;
            for ext in exts {
                let ext_name =
                    unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) }.to_string_lossy();
                if ext_name.contains("external_memory")
                    || ext_name.contains("external_semaphore")
                    || ext_name.contains("timeline")
                {
                    println!(" EXT {ext_name}");
                }
            }
            let queues = unsafe { instance.get_physical_device_queue_family_properties(physical) };
            println!(" QUEUES={queues:?}");
            let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
            println!(" MEMORY_TYPES={}", memory.memory_type_count);
            if cfg!(windows) && name.contains("NVIDIA") {
                semaphore_export::export_win32_semaphore(&instance, physical)?;
                export_win32_buffer(&entry, &instance, physical)?;
            }
            let buffer_info = vk::PhysicalDeviceExternalBufferInfo::default()
                .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_WIN32);
            let mut buffer_out = vk::ExternalBufferProperties::default();
            unsafe {
                instance.get_physical_device_external_buffer_properties(
                    physical,
                    &buffer_info,
                    &mut buffer_out,
                )
            };
            println!(
                " memory opaque_win32: features={:?}",
                buffer_out
                    .external_memory_properties
                    .external_memory_features
            );
            let sem_info = vk::PhysicalDeviceExternalSemaphoreInfo::default()
                .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32);
            let mut sem_out = vk::ExternalSemaphoreProperties::default();
            unsafe {
                instance.get_physical_device_external_semaphore_properties(
                    physical,
                    &sem_info,
                    &mut sem_out,
                )
            };
            println!(
                " semaphore opaque_win32: features={:?}",
                sem_out.external_semaphore_features
            );
        }
        Ok(())
    })();
    unsafe { instance.destroy_instance(None) };
    result
}
