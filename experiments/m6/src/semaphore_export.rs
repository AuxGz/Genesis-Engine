use ash::vk;

#[cfg(windows)]
pub fn export_win32_semaphore(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
) -> Result<(), String> {
    let extensions = [ash::khr::external_semaphore_win32::NAME.as_ptr()];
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
    .map_err(|e| format!("create semaphore export device: {e:?}"))?;

    let queue = unsafe { device.get_device_queue(queue_index, 0) };
    let result = (|| {
        let mut export_info = vk::ExportSemaphoreCreateInfo::default()
            .handle_types(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32);
        let semaphore_info = vk::SemaphoreCreateInfo::default().push_next(&mut export_info);
        let semaphore = unsafe { device.create_semaphore(&semaphore_info, None) }
            .map_err(|e| format!("create exportable semaphore: {e:?}"))?;
        let win32 = ash::khr::external_semaphore_win32::Device::new(instance, &device);
        let handle = unsafe {
            win32.get_semaphore_win32_handle(
                &vk::SemaphoreGetWin32HandleInfoKHR::default()
                    .semaphore(semaphore)
                    .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_WIN32),
            )
        }
        .map_err(|e| {
            unsafe { device.destroy_semaphore(semaphore, None) };
            format!("export semaphore Win32 handle: {e:?}")
        })?;
        if handle == 0 {
            unsafe { device.destroy_semaphore(semaphore, None) };
            return Err("semaphore export returned null HANDLE".into());
        }
        println!("WIN32_EXPORT semaphore handle={handle:#x} valid=true");
        let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| format!("create Vulkan semaphore signal fence: {e:?}"))?;
        let submit = vk::SubmitInfo::default().signal_semaphores(std::slice::from_ref(&semaphore));
        let signal_result = unsafe { device.queue_submit(queue, &[submit], fence) }
            .map_err(|e| format!("Vulkan queue signal submit: {e:?}"));
        let fence_result = if signal_result.is_ok() {
            unsafe { device.wait_for_fences(&[fence], true, 5_000_000_000) }
                .map_err(|e| format!("Vulkan semaphore signal fence wait (5s): {e:?}"))
        } else {
            Ok(())
        };
        unsafe { device.destroy_fence(fence, None) };
        signal_result?;
        fence_result?;
        println!("VULKAN_SEMAPHORE_SIGNAL queue_submit=ok fence=signaled timeout_ns=5000000000");
        let cuda_result = unsafe { crate::main_import_semaphore(instance, physical, handle) };
        let wait_fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| format!("create Vulkan semaphore wait fence: {e:?}"))?;
        let wait_submit = vk::SubmitInfo::default().wait_semaphores(std::slice::from_ref(&semaphore));
        let wait_result = unsafe { device.queue_submit(queue, &[wait_submit], wait_fence) }
            .map_err(|e| format!("Vulkan CUDA semaphore wait submit: {e:?}"));
        let wait_fence_result = if wait_result.is_ok() {
            unsafe { device.wait_for_fences(&[wait_fence], true, 5_000_000_000) }
                .map_err(|e| format!("Vulkan CUDA semaphore wait fence (5s): {e:?}"))
        } else {
            Ok(())
        };
        unsafe { device.destroy_fence(wait_fence, None) };
        wait_result?;
        wait_fence_result?;
        println!("VULKAN_SEMAPHORE_CUDA_HANDOFF wait=consumed fence=signaled timeout_ns=5000000000");
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn CloseHandle(handle: vk::HANDLE) -> i32;
        }
        let close_ok = unsafe { CloseHandle(handle) } != 0;
        unsafe { device.destroy_semaphore(semaphore, None) };
        if !close_ok {
            return Err(format!(
                "semaphore CloseHandle failed: {}",
                std::io::Error::last_os_error()
            ));
        }
        println!("WIN32_EXPORT semaphore_handle_closed=true semaphore_destroyed=true");
        cuda_result?;
        Ok(())
    })();
    unsafe { device.destroy_device(None) };
    result
}

#[cfg(not(windows))]
pub fn export_win32_semaphore(_: &ash::Instance, _: vk::PhysicalDevice) -> Result<(), String> {
    Ok(())
}
