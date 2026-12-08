//! Diagnostic WSI path: clears swapchain images; does not render particles.
use super::vulkan_particle_pipeline::VulkanParticlePipeline;
use super::vulkan_swapchain::VulkanSwapchain;
use ash::{khr, vk, Entry, Instance};

struct Device(ash::Device);
impl Drop for Device {
    fn drop(&mut self) {
        unsafe { self.0.destroy_device(None) };
    }
}
struct Commands<'a>(&'a ash::Device, vk::CommandPool);
impl Drop for Commands<'_> {
    fn drop(&mut self) {
        unsafe { self.0.destroy_command_pool(self.1, None) };
    }
}
struct Fence<'a>(&'a ash::Device, vk::Fence);

struct Target<'a> {
    device: &'a ash::Device,
    view: vk::ImageView,
    framebuffer: vk::Framebuffer,
}
impl<'a> Target<'a> {
    fn new(
        device: &'a ash::Device,
        pipeline: &VulkanParticlePipeline<'_>,
        image: vk::Image,
        format: vk::Format,
    ) -> Result<Self, vk::Result> {
        let info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .level_count(1)
                    .layer_count(1),
            );
        let mut target = Self {
            device,
            view: unsafe { device.create_image_view(&info, None)? },
            framebuffer: vk::Framebuffer::null(),
        };
        target.framebuffer = unsafe { pipeline.create_framebuffer(target.view)? };
        Ok(target)
    }
}
impl Drop for Target<'_> {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_framebuffer(self.framebuffer, None);
            self.device.destroy_image_view(self.view, None);
        }
    }
}
impl Drop for Fence<'_> {
    fn drop(&mut self) {
        unsafe { self.0.destroy_fence(self.1, None) };
    }
}

pub(super) unsafe fn run(
    entry: &Entry,
    instance: &Instance,
    physical: vk::PhysicalDevice,
    family: u32,
    surface: vk::SurfaceKHR,
) -> Result<(), vk::Result> {
    let priorities = [1.0];
    let queues = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(family)
        .queue_priorities(&priorities)];
    let extensions = [khr::swapchain::NAME.as_ptr()];
    let device = Device(unsafe {
        instance.create_device(
            physical,
            &vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_extension_names(&extensions),
            None,
        )?
    });
    let d = &device.0;
    let queue = unsafe { d.get_device_queue(family, 0) };
    let swap = unsafe {
        VulkanSwapchain::new_with_entry(
            entry,
            instance,
            physical,
            d,
            surface,
            vk::Extent2D {
                width: 1,
                height: 1,
            },
        )?
    };
    let pipeline = unsafe { VulkanParticlePipeline::new(d, swap.format(), swap.extent())? };
    let commands = Commands(d, unsafe {
        d.create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .queue_family_index(family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
            None,
        )?
    });
    let cmd = unsafe {
        d.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(commands.1)
                .command_buffer_count(1),
        )?
    }[0];
    for color in [[0.04, 0.12, 0.08, 1.0], [0.08, 0.16, 0.12, 1.0]] {
        let fence = Fence(d, unsafe {
            d.create_fence(&vk::FenceCreateInfo::default(), None)?
        });
        let (index, _) = unsafe {
            swap.loader().acquire_next_image(
                swap.handle(),
                2_000_000_000,
                vk::Semaphore::null(),
                fence.1,
            )?
        };
        if let Err(error) = unsafe { d.wait_for_fences(&[fence.1], true, 2_000_000_000) } {
            let _ = unsafe { d.device_wait_idle() };
            return Err(error);
        }
        let image = swap.images()[index as usize];
        let target = Target::new(d, &pipeline, image, swap.format())?;
        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            pipeline.cmd_draw(cmd, target.framebuffer, vk::Buffer::null(), 0, color);
            d.end_command_buffer(cmd)?;
            d.queue_submit(
                queue,
                &[vk::SubmitInfo::default().command_buffers(&[cmd])],
                vk::Fence::null(),
            )?;
            d.queue_wait_idle(queue)?;
            let present = swap.loader().queue_present(
                queue,
                &vk::PresentInfoKHR::default()
                    .swapchains(&[swap.handle()])
                    .image_indices(&[index]),
            );
            let drained = d.queue_wait_idle(queue);
            present?;
            drained?;
        }
    }
    let extent = swap.extent();
    eprintln!(
        "GENESIS Vulkan particle render pass probe: frames=2 instances=0 extent={}x{} format={:?} images={}",
        extent.width,
        extent.height,
        swap.format(),
        swap.images().len()
    );
    Ok(())
}
