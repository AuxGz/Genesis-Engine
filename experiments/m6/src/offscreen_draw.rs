//! Minimal Vulkan offscreen consumer for externally produced vertex data.
//!
//! Call signature:
//! ```ignore
//! unsafe fn draw_offscreen(
//!     instance: &ash::Instance,
//!     physical: vk::PhysicalDevice,
//!     device: &ash::Device,
//!     queue: vk::Queue,                 // graphics queue
//!     queue_family_index: u32,
//!     vertex_buffer: vk::Buffer,        // 3 tightly packed [f32; 2] vertices
//!     wait_semaphore: vk::Semaphore,    // signaled by producer
//! ) -> Result<[[u8; 4]; 2], String>
//! ```
//! Caller keeps device, queue, vertex buffer and semaphore alive for duration.
//! Wait semaphore is consumed by this submission. Returned pixels are RGBA8
//! samples from framebuffer row 0, columns 0 and 1.

use ash::vk;
use std::mem::size_of;

const WIDTH: u32 = 2;
const HEIGHT: u32 = 1;
const VERTEX_BYTES: u64 = 3 * 2 * size_of::<f32>() as u64;
const INSTANCE_BYTES: u64 = size_of::<[f32; 4]>() as u64;

/// Per-call Vulkan memory owned by this draw. Supplied vertex memory excluded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OwnedAllocationBytes {
    pub image: u64,
    pub readback: u64,
}
impl OwnedAllocationBytes {
    pub fn total(self) -> u64 {
        self.image + self.readback
    }
}

/// Draw pixels plus actual sizes of successful owned vkAllocateMemory calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OffscreenDrawOutput {
    pub pixels: [[u8; 4]; 2],
    pub owned_allocations: OwnedAllocationBytes,
}

/// Draws three supplied vec2 vertices into a 2x1 RGBA8 image and reads it back.
/// `queue` must be the graphics queue for `queue_family_index`; producer must
/// signal `wait_semaphore` after writing the first 24 bytes of `vertex_buffer`.
pub unsafe fn draw_offscreen(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    device: &ash::Device,
    queue: vk::Queue,
    queue_family_index: u32,
    vertex_buffer: vk::Buffer,
    wait_semaphore: vk::Semaphore,
) -> Result<[[u8; 4]; 2], String> {
    unsafe {
        draw_offscreen_with_release_and_allocations(
            instance,
            physical,
            device,
            queue,
            queue_family_index,
            vertex_buffer,
            wait_semaphore,
            None,
            None,
        )
    }
    .map(|output| output.pixels)
}

/// Same draw, returning per-call sizes from successful owned allocations.
pub unsafe fn draw_offscreen_with_release_and_allocations(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    device: &ash::Device,
    queue: vk::Queue,
    queue_family_index: u32,
    vertex_buffer: vk::Buffer,
    wait_semaphore: vk::Semaphore,
    release_semaphore: Option<vk::Semaphore>,
    particles: Option<u32>,
) -> Result<OffscreenDrawOutput, String> {
    let mut resources = Resources::new(device);
    let result = unsafe {
        resources.run(
            instance,
            physical,
            device,
            queue,
            queue_family_index,
            vertex_buffer,
            wait_semaphore,
            release_semaphore,
            particles,
        )
    };
    let output = result.map(|pixels| OffscreenDrawOutput {
        pixels,
        owned_allocations: OwnedAllocationBytes {
            image: resources.image_allocation_bytes,
            readback: resources.readback_allocation_bytes,
        },
    });
    unsafe { resources.destroy(device) };
    output
}

struct Resources {
    image: vk::Image,
    image_memory: vk::DeviceMemory,
    image_allocation_bytes: u64,
    view: vk::ImageView,
    render_pass: vk::RenderPass,
    framebuffer: vk::Framebuffer,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    readback: vk::Buffer,
    readback_memory: vk::DeviceMemory,
    readback_allocation_bytes: u64,
    pool: vk::CommandPool,
    fence: vk::Fence,
}
impl Resources {
    fn new(_: &ash::Device) -> Self {
        Self {
            image: vk::Image::null(),
            image_memory: vk::DeviceMemory::null(),
            image_allocation_bytes: 0,
            view: vk::ImageView::null(),
            render_pass: vk::RenderPass::null(),
            framebuffer: vk::Framebuffer::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            readback: vk::Buffer::null(),
            readback_memory: vk::DeviceMemory::null(),
            readback_allocation_bytes: 0,
            pool: vk::CommandPool::null(),
            fence: vk::Fence::null(),
        }
    }
    unsafe fn run(
        &mut self,
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        device: &ash::Device,
        queue: vk::Queue,
        family: u32,
        vertices: vk::Buffer,
        semaphore: vk::Semaphore,
        release_semaphore: Option<vk::Semaphore>,
        particles: Option<u32>,
    ) -> Result<[[u8; 4]; 2], String> {
        if particles == Some(0) {
            return Err("invalid empty particle draw".into());
        }
        let vertex_bytes =
            particles.map_or(VERTEX_BYTES, |count| u64::from(count) * INSTANCE_BYTES);
        let props = unsafe {
            instance.get_physical_device_format_properties(physical, vk::Format::R8G8B8A8_UNORM)
        };
        if !props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT)
        {
            return Err("R8G8B8A8_UNORM lacks color attachment support".into());
        }
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: WIDTH,
                height: HEIGHT,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        self.image = unsafe { device.create_image(&image_info, None) }
            .map_err(|e| format!("create offscreen image: {e:?}"))?;
        let req = unsafe { device.get_image_memory_requirements(self.image) };
        self.image_memory = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(memory_type(
                        instance,
                        physical,
                        req.memory_type_bits,
                        vk::MemoryPropertyFlags::empty(),
                    )?),
                None,
            )
        }
        .map_err(|e| format!("allocate image memory: {e:?}"))?;
        self.image_allocation_bytes = req.size;
        unsafe { device.bind_image_memory(self.image, self.image_memory, 0) }
            .map_err(|e| format!("bind image memory: {e:?}"))?;
        self.view = unsafe {
            device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(self.image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        base_mip_level: 0,
                        level_count: 1,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )
        }
        .map_err(|e| format!("create image view: {e:?}"))?;
        let attachment = [vk::AttachmentDescription::default()
            .format(vk::Format::R8G8B8A8_UNORM)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)];
        let color_ref = [vk::AttachmentReference {
            attachment: 0,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        }];
        let subpass = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)];
        let deps = [vk::SubpassDependency::default()
            .src_subpass(0)
            .dst_subpass(vk::SUBPASS_EXTERNAL)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::TRANSFER)
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
        self.render_pass = unsafe {
            device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&attachment)
                    .subpasses(&subpass)
                    .dependencies(&deps),
                None,
            )
        }
        .map_err(|e| format!("create render pass: {e:?}"))?;
        self.framebuffer = unsafe {
            device.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(self.render_pass)
                    .attachments(std::slice::from_ref(&self.view))
                    .width(WIDTH)
                    .height(HEIGHT)
                    .layers(1),
                None,
            )
        }
        .map_err(|e| format!("create framebuffer: {e:?}"))?;
        let (vertex, fragment, vertex_entry, fragment_entry, stride, rate, format): (
            &[u8],
            &[u8],
            &std::ffi::CStr,
            &std::ffi::CStr,
            u32,
            vk::VertexInputRate,
            vk::Format,
        ) = if particles.is_some() {
            (
                include_bytes!("../shaders/particle_vertex.spv"),
                include_bytes!("../shaders/particle_fragment.spv"),
                c"vs_particle",
                c"fs_particle",
                16,
                vk::VertexInputRate::INSTANCE,
                vk::Format::R32G32B32A32_SFLOAT,
            )
        } else {
            (
                include_bytes!("../shaders/vertex.spv"),
                include_bytes!("../shaders/fragment.spv"),
                c"vs_main",
                c"fs_main",
                8,
                vk::VertexInputRate::VERTEX,
                vk::Format::R32G32_SFLOAT,
            )
        };
        let vert = shader_words(vertex)?;
        let frag = shader_words(fragment)?;
        let vs = unsafe {
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vert), None)
        }
        .map_err(|e| format!("create vertex shader module: {e:?}"))?;
        let fs = match unsafe {
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&frag), None)
        } {
            Ok(x) => x,
            Err(e) => {
                unsafe { device.destroy_shader_module(vs, None) };
                return Err(format!("create fragment shader module: {e:?}"));
            }
        };
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs)
                .name(vertex_entry),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fs)
                .name(fragment_entry),
        ];
        let binding = [vk::VertexInputBindingDescription {
            binding: 0,
            stride,
            input_rate: rate,
        }];
        let attrs = [vk::VertexInputAttributeDescription {
            location: 0,
            binding: 0,
            format,
            offset: 0,
        }];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&binding)
            .vertex_attribute_descriptions(&attrs);
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport = [vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: WIDTH as f32,
            height: HEIGHT as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }];
        let scissor = [vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: WIDTH,
                height: HEIGHT,
            },
        }];
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewports(&viewport)
            .scissors(&scissor);
        let raster = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend_attachment = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachment);
        self.pipeline_layout = unsafe {
            device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
        }
        .map_err(|e| format!("create pipeline layout: {e:?}"))?;
        let pipeline_info = [vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&assembly)
            .viewport_state(&vp)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .color_blend_state(&blend)
            .layout(self.pipeline_layout)
            .render_pass(self.render_pass)
            .subpass(0)];
        let pipeline_result = unsafe {
            device.create_graphics_pipelines(vk::PipelineCache::null(), &pipeline_info, None)
        };
        unsafe {
            device.destroy_shader_module(vs, None);
            device.destroy_shader_module(fs, None);
        }
        self.pipeline =
            pipeline_result.map_err(|(_, e)| format!("create graphics pipeline: {e:?}"))?[0];
        self.readback = unsafe {
            device.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(8)
                    .usage(vk::BufferUsageFlags::TRANSFER_DST)
                    .sharing_mode(vk::SharingMode::EXCLUSIVE),
                None,
            )
        }
        .map_err(|e| format!("create readback buffer: {e:?}"))?;
        let br = unsafe { device.get_buffer_memory_requirements(self.readback) };
        self.readback_memory = unsafe {
            device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(br.size)
                    .memory_type_index(memory_type(
                        instance,
                        physical,
                        br.memory_type_bits,
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )?),
                None,
            )
        }
        .map_err(|e| format!("allocate readback memory: {e:?}"))?;
        self.readback_allocation_bytes = br.size;
        unsafe { device.bind_buffer_memory(self.readback, self.readback_memory, 0) }
            .map_err(|e| format!("bind readback memory: {e:?}"))?;
        self.pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(family),
                None,
            )
        }
        .map_err(|e| format!("create command pool: {e:?}"))?;
        let cmds = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| format!("allocate command buffer: {e:?}"))?;
        let cmd = cmds[0];
        unsafe { device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()) }
            .map_err(|e| format!("begin command buffer: {e:?}"))?;
        let clear = [vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [0.0, 0.0, 0.0, 1.0],
            },
        }];
        unsafe {
            device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::VERTEX_INPUT,
                vk::DependencyFlags::empty(),
                &[],
                &[vk::BufferMemoryBarrier::default()
                    .dst_access_mask(vk::AccessFlags::VERTEX_ATTRIBUTE_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                    .dst_queue_family_index(family)
                    .buffer(vertices)
                    .offset(0)
                    .size(vertex_bytes)],
                &[],
            );
            device.cmd_begin_render_pass(
                cmd,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(self.render_pass)
                    .framebuffer(self.framebuffer)
                    .render_area(vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: WIDTH,
                            height: HEIGHT,
                        },
                    })
                    .clear_values(&clear),
                vk::SubpassContents::INLINE,
            );
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
            device.cmd_bind_vertex_buffers(cmd, 0, &[vertices], &[0]);
            device.cmd_draw(
                cmd,
                if particles.is_some() { 6 } else { 3 },
                particles.unwrap_or(1),
                0,
                0,
            );
            device.cmd_end_render_pass(cmd);
            if release_semaphore.is_some() {
                // Queue-family release pairs with the external-side acquire.
                // Same offset/size as the initial external-to-Vulkan acquire.
                device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::VERTEX_INPUT,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::VERTEX_ATTRIBUTE_READ)
                        .dst_access_mask(vk::AccessFlags::empty())
                        .src_queue_family_index(family)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_EXTERNAL)
                        .buffer(vertices)
                        .offset(0)
                        .size(vertex_bytes)],
                    &[],
                );
            }
            device.cmd_copy_image_to_buffer(
                cmd,
                self.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                self.readback,
                &[vk::BufferImageCopy::default()
                    .buffer_offset(0)
                    .buffer_row_length(0)
                    .buffer_image_height(0)
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                    .image_extent(vk::Extent3D {
                        width: WIDTH,
                        height: HEIGHT,
                        depth: 1,
                    })],
            );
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
                    .buffer(self.readback)
                    .offset(0)
                    .size(8)],
                &[],
            );
            device.end_command_buffer(cmd)
        }
        .map_err(|e| format!("record draw/readback commands: {e:?}"))?;
        self.fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|e| format!("create fence: {e:?}"))?;
        let signals = release_semaphore.into_iter().collect::<Vec<_>>();
        let submit = [vk::SubmitInfo::default()
            .wait_semaphores(std::slice::from_ref(&semaphore))
            .wait_dst_stage_mask(&[vk::PipelineStageFlags::VERTEX_INPUT])
            .command_buffers(&cmds)
            .signal_semaphores(&signals)];
        unsafe { device.queue_submit(queue, &submit, self.fence) }
            .map_err(|e| format!("submit offscreen draw: {e:?}"))?;
        unsafe { device.wait_for_fences(&[self.fence], true, 5_000_000_000) }.map_err(|e| {
            let _ = unsafe { device.queue_wait_idle(queue) };
            format!("wait offscreen draw fence: {e:?}")
        })?;
        let mapped =
            unsafe { device.map_memory(self.readback_memory, 0, 8, vk::MemoryMapFlags::empty()) }
                .map_err(|e| format!("map pixel readback: {e:?}"))?;
        let bytes = unsafe { std::slice::from_raw_parts(mapped.cast::<u8>(), 8) };
        let pixels = [
            [bytes[0], bytes[1], bytes[2], bytes[3]],
            [bytes[4], bytes[5], bytes[6], bytes[7]],
        ];
        unsafe { device.unmap_memory(self.readback_memory) };
        Ok(pixels)
    }
    unsafe fn destroy(&mut self, d: &ash::Device) {
        unsafe {
            if self.fence != vk::Fence::null() {
                d.destroy_fence(self.fence, None);
            }
            if self.pool != vk::CommandPool::null() {
                d.destroy_command_pool(self.pool, None);
            }
            if self.pipeline != vk::Pipeline::null() {
                d.destroy_pipeline(self.pipeline, None);
            }
            if self.pipeline_layout != vk::PipelineLayout::null() {
                d.destroy_pipeline_layout(self.pipeline_layout, None);
            }
            if self.framebuffer != vk::Framebuffer::null() {
                d.destroy_framebuffer(self.framebuffer, None);
            }
            if self.render_pass != vk::RenderPass::null() {
                d.destroy_render_pass(self.render_pass, None);
            }
            if self.view != vk::ImageView::null() {
                d.destroy_image_view(self.view, None);
            }
            if self.image != vk::Image::null() {
                d.destroy_image(self.image, None);
            }
            if self.image_memory != vk::DeviceMemory::null() {
                d.free_memory(self.image_memory, None);
            }
            if self.readback != vk::Buffer::null() {
                d.destroy_buffer(self.readback, None);
            }
            if self.readback_memory != vk::DeviceMemory::null() {
                d.free_memory(self.readback_memory, None);
            }
        }
    }
}

fn memory_type(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Result<u32, String> {
    let props = unsafe { instance.get_physical_device_memory_properties(physical) };
    (0..props.memory_type_count)
        .find(|&i| {
            bits & (1 << i) != 0
                && props.memory_types[i as usize]
                    .property_flags
                    .contains(required)
        })
        .ok_or_else(|| format!("no compatible memory type (required {required:?})"))
}
fn shader_words(bytes: &[u8]) -> Result<Vec<u32>, String> {
    if bytes.len() % 4 != 0 {
        return Err("SPIR-V byte length is not divisible by 4".into());
    }
    let words = bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect::<Vec<_>>();
    if words.first() != Some(&0x0723_0203) {
        return Err("invalid SPIR-V magic number".into());
    }
    Ok(words)
}
