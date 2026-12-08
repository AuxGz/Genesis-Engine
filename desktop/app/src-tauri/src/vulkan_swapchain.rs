//! Minimal FIFO swapchain resource for a borrowed Win32 child surface.
//!
//! This module owns only the swapchain. The instance, device, and surface
//! remain owned by their caller and must outlive this resource.

use ash::{khr, vk, Device, Instance};
use std::marker::PhantomData;

/// Swapchain and its images. Images remain owned by Vulkan; this guard only
/// destroys the swapchain using the borrowed device.
pub struct VulkanSwapchain<'device> {
    handle: vk::SwapchainKHR,
    loader: khr::swapchain::Device,
    images: Vec<vk::Image>,
    format: vk::Format,
    extent: vk::Extent2D,
    _device: PhantomData<&'device Device>,
}

impl VulkanSwapchain<'_> {
    /// Create FIFO swapchain with the Vulkan entry used to create `instance`.
    pub unsafe fn new_with_entry<'device>(
        entry: &ash::Entry,
        instance: &Instance,
        physical_device: vk::PhysicalDevice,
        device: &'device Device,
        surface: vk::SurfaceKHR,
        requested_extent: vk::Extent2D,
    ) -> Result<VulkanSwapchain<'device>, vk::Result> {
        let surface_loader = khr::surface::Instance::new(entry, instance);
        let caps = unsafe {
            surface_loader.get_physical_device_surface_capabilities(physical_device, surface)?
        };
        if !caps
            .supported_usage_flags
            .contains(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST)
        {
            return Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED);
        }

        let formats = unsafe {
            surface_loader.get_physical_device_surface_formats(physical_device, surface)?
        };
        let mut format = formats
            .iter()
            .find(|f| {
                f.format == vk::Format::B8G8R8A8_SRGB
                    && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR
            })
            .or_else(|| formats.iter().find(|f| f.format != vk::Format::UNDEFINED))
            .or_else(|| formats.first())
            .copied()
            .ok_or(vk::Result::ERROR_FORMAT_NOT_SUPPORTED)?;
        if format.format == vk::Format::UNDEFINED {
            format.format = vk::Format::B8G8R8A8_SRGB;
        }

        let alpha = [
            vk::CompositeAlphaFlagsKHR::OPAQUE,
            vk::CompositeAlphaFlagsKHR::PRE_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::POST_MULTIPLIED,
            vk::CompositeAlphaFlagsKHR::INHERIT,
        ]
        .into_iter()
        .find(|flag| caps.supported_composite_alpha.contains(*flag))
        .ok_or(vk::Result::ERROR_INITIALIZATION_FAILED)?;

        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: requested_extent
                    .width
                    .clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: requested_extent
                    .height
                    .clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };
        if extent.width == 0 || extent.height == 0 {
            return Err(vk::Result::ERROR_OUT_OF_DATE_KHR);
        }

        let mut image_count = caps.min_image_count.saturating_add(1);
        if caps.max_image_count != 0 {
            image_count = image_count.min(caps.max_image_count);
        }
        let create_info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(image_count)
            .image_format(format.format)
            .image_color_space(format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(alpha)
            .present_mode(vk::PresentModeKHR::FIFO)
            .clipped(true);
        let loader = khr::swapchain::Device::new(instance, device);
        let handle = unsafe { loader.create_swapchain(&create_info, None)? };
        let images = match unsafe { loader.get_swapchain_images(handle) } {
            Ok(images) => images,
            Err(error) => {
                unsafe { loader.destroy_swapchain(handle, None) };
                return Err(error);
            }
        };
        Ok(VulkanSwapchain {
            handle,
            loader,
            images,
            format: format.format,
            extent,
            _device: PhantomData,
        })
    }

    pub fn handle(&self) -> vk::SwapchainKHR {
        self.handle
    }
    pub fn images(&self) -> &[vk::Image] {
        &self.images
    }
    pub fn format(&self) -> vk::Format {
        self.format
    }
    pub fn extent(&self) -> vk::Extent2D {
        self.extent
    }
    pub fn loader(&self) -> &khr::swapchain::Device {
        &self.loader
    }
}

impl Drop for VulkanSwapchain<'_> {
    fn drop(&mut self) {
        unsafe { self.loader.destroy_swapchain(self.handle, None) };
    }
}
