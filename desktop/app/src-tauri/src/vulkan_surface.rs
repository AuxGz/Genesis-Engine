//! Vulkan surface adapter for a Tauri-owned Win32 child window.
//!
//! This module borrows the HWND, HINSTANCE, and ash instance. It never creates
//! or owns a native window or Vulkan instance.

use ash::{khr, vk, Entry, Instance};
use std::{ffi::CStr, marker::PhantomData};

/// Borrowed Win32 handles belonging to the host application's child window.
#[derive(Clone, Copy, Debug)]
pub struct BorrowedWin32Window {
    pub hwnd: isize,
    pub hinstance: isize,
}

/// Created surface; destruction uses the exact borrowed instance used at creation.
/// The lifetime prevents the instance from being dropped before this guard.
pub struct VulkanSurface<'instance> {
    surface: vk::SurfaceKHR,
    surface_loader: khr::surface::Instance,
    instance: PhantomData<&'instance Instance>,
}

impl VulkanSurface<'_> {
    /// Find a queue family on `physical_device` that supports presentation.
    pub fn present_queue_family(
        &self,
        instance: &Instance,
        physical_device: vk::PhysicalDevice,
    ) -> Result<Option<u32>, vk::Result> {
        let properties =
            unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
        for (index, family) in properties.iter().enumerate() {
            if family.queue_count == 0 || !family.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
                continue;
            }
            if unsafe {
                self.surface_loader.get_physical_device_surface_support(
                    physical_device,
                    index as u32,
                    self.surface,
                )?
            } {
                let formats = unsafe {
                    self.surface_loader
                        .get_physical_device_surface_formats(physical_device, self.surface)
                }?;
                if !formats.is_empty() {
                    return Ok(Some(index as u32));
                }
            }
        }
        Ok(None)
    }
}

impl Drop for VulkanSurface<'_> {
    fn drop(&mut self) {
        unsafe { self.surface_loader.destroy_surface(self.surface, None) };
    }
}

/// Create surface from borrowed handles. Caller must have enabled
/// `VK_KHR_surface` and `VK_KHR_win32_surface` when creating `instance`.
unsafe fn create_win32_surface<'instance>(
    entry: &Entry,
    instance: &'instance Instance,
    window: BorrowedWin32Window,
) -> Result<VulkanSurface<'instance>, vk::Result> {
    let win32 = khr::win32_surface::Instance::new(entry, instance);
    let create_info = vk::Win32SurfaceCreateInfoKHR::default()
        .hwnd(window.hwnd)
        .hinstance(window.hinstance);
    let surface = unsafe { win32.create_win32_surface(&create_info, None)? };

    Ok(VulkanSurface {
        surface,
        surface_loader: khr::surface::Instance::new(entry, instance),
        instance: PhantomData,
    })
}

pub(crate) unsafe fn probe(window: BorrowedWin32Window) -> Result<u32, String> {
    struct Scope(Instance);
    impl Drop for Scope {
        fn drop(&mut self) {
            unsafe { self.0.destroy_instance(None) };
        }
    }
    let entry = unsafe { Entry::load() }.map_err(|e| format!("load Vulkan: {e}"))?;
    let available = unsafe { entry.enumerate_instance_extension_properties(None) }
        .map_err(|e| format!("enumerate Vulkan extensions: {e:?}"))?;
    let required = [khr::surface::NAME, khr::win32_surface::NAME];
    for name in required {
        if !available
            .iter()
            .any(|ext| unsafe { CStr::from_ptr(ext.extension_name.as_ptr()) } == name)
        {
            return Err(format!(
                "missing Vulkan extension {}",
                name.to_string_lossy()
            ));
        }
    }
    let pointers = required.map(CStr::as_ptr);
    let info = vk::InstanceCreateInfo::default().enabled_extension_names(&pointers);
    let instance = Scope(
        unsafe { entry.create_instance(&info, None) }
            .map_err(|e| format!("create Vulkan instance: {e:?}"))?,
    );
    let surface = unsafe { create_win32_surface(&entry, &instance.0, window) }
        .map_err(|e| format!("create child Vulkan surface: {e:?}"))?;
    for adapter in unsafe { instance.0.enumerate_physical_devices() }
        .map_err(|e| format!("enumerate Vulkan adapters: {e:?}"))?
    {
        if let Some(family) = surface
            .present_queue_family(&instance.0, adapter)
            .map_err(|e| format!("query child surface support: {e:?}"))?
        {
            if std::env::var_os("GENESIS_VULKAN_PRESENT_PROBE").is_some_and(|value| value == "1") {
                unsafe {
                    super::vulkan_present_probe::run(
                        &entry,
                        &instance.0,
                        adapter,
                        family,
                        surface.surface,
                    )
                }
                .map_err(|e| format!("child Vulkan present probe: {e:?}"))?;
            }
            return Ok(family);
        }
    }
    Err("no graphics queue can present to the child HWND".into())
}
