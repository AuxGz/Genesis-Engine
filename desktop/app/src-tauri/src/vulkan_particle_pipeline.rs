//! Shared-buffer particle graphics pipeline for an acquired swapchain image.
//!
//! The caller owns the device, swapchain image views/framebuffers, command buffer,
//! and instance buffer. Keep this pipeline alive until all submitted commands using
//! it have completed. Destroy image framebuffers before dropping this pipeline.
//! The instance buffer must remain alive, GPU-visible, and contain `instance_count`
//! tightly packed `[f32; 4]` values until execution completes. Synchronize prior
//! writes to the buffer for vertex-attribute reads, and synchronize image acquisition
//! and presentation using the caller's semaphores/layout transitions. This module
//! neither uploads nor constructs CPU geometry.

use ash::{vk, Device};
use std::marker::PhantomData;

const VERTEX_SPV: &[u8] = include_bytes!("../../../../experiments/m6/shaders/particle_vertex.spv");
const FRAGMENT_SPV: &[u8] =
    include_bytes!("../../../../experiments/m6/shaders/particle_fragment.spv");

/// Render pass and graphics pipeline for caller-owned swapchain framebuffers.
pub struct VulkanParticlePipeline<'device> {
    device: &'device Device,
    render_pass: vk::RenderPass,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    extent: vk::Extent2D,
    _borrow: PhantomData<&'device Device>,
}

impl<'device> VulkanParticlePipeline<'device> {
    /// Build pipeline matching swapchain color format and extent.
    /// Caller must ensure selected format supports color attachments.
    pub unsafe fn new(
        device: &'device Device,
        format: vk::Format,
        extent: vk::Extent2D,
    ) -> Result<Self, vk::Result> {
        let attachments = [vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::PRESENT_SRC_KHR)];
        let refs = [vk::AttachmentReference::default()
            .attachment(0)
            .layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
        let subpasses = [vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&refs)];
        let dependency = [vk::SubpassDependency::default()
            .src_subpass(vk::SUBPASS_EXTERNAL)
            .dst_subpass(0)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)];
        let render_pass = unsafe {
            device.create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&attachments)
                    .subpasses(&subpasses)
                    .dependencies(&dependency),
                None,
            )?
        };
        let result = (|| {
            let vert_words = words(VERTEX_SPV)?;
            let frag_words = words(FRAGMENT_SPV)?;
            let vert = unsafe {
                device.create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(&vert_words),
                    None,
                )?
            };
            let frag = match unsafe {
                device.create_shader_module(
                    &vk::ShaderModuleCreateInfo::default().code(&frag_words),
                    None,
                )
            } {
                Ok(m) => m,
                Err(e) => {
                    unsafe { device.destroy_shader_module(vert, None) };
                    return Err(e);
                }
            };
            let stages = [
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::VERTEX)
                    .module(vert)
                    .name(c"vs_particle"),
                vk::PipelineShaderStageCreateInfo::default()
                    .stage(vk::ShaderStageFlags::FRAGMENT)
                    .module(frag)
                    .name(c"fs_particle"),
            ];
            let binding = [vk::VertexInputBindingDescription::default()
                .binding(0)
                .stride(16)
                .input_rate(vk::VertexInputRate::INSTANCE)];
            let attrs = [vk::VertexInputAttributeDescription::default()
                .location(0)
                .binding(0)
                .format(vk::Format::R32G32B32A32_SFLOAT)
                .offset(0)];
            let vertex = vk::PipelineVertexInputStateCreateInfo::default()
                .vertex_binding_descriptions(&binding)
                .vertex_attribute_descriptions(&attrs);
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
                .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewport = [vk::Viewport::default()
                .x(0.0)
                .y(0.0)
                .width(extent.width as f32)
                .height(extent.height as f32)
                .min_depth(0.0)
                .max_depth(1.0)];
            let scissors = [vk::Rect2D::default()
                .offset(vk::Offset2D::default())
                .extent(extent)];
            let view = vk::PipelineViewportStateCreateInfo::default()
                .viewports(&viewport)
                .scissors(&scissors);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(vk::PolygonMode::FILL)
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .line_width(1.0);
            let multisample = vk::PipelineMultisampleStateCreateInfo::default()
                .rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let blend_attachment = [vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(false)
                .color_write_mask(vk::ColorComponentFlags::RGBA)];
            let blend =
                vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachment);
            let layout = match unsafe {
                device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None)
            } {
                Ok(layout) => layout,
                Err(e) => {
                    unsafe {
                        device.destroy_shader_module(vert, None);
                        device.destroy_shader_module(frag, None);
                    }
                    return Err(e);
                }
            };
            let info = [vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex)
                .input_assembly_state(&assembly)
                .viewport_state(&view)
                .rasterization_state(&raster)
                .multisample_state(&multisample)
                .color_blend_state(&blend)
                .layout(layout)
                .render_pass(render_pass)
                .subpass(0)];
            let pipeline = match unsafe {
                device.create_graphics_pipelines(vk::PipelineCache::null(), &info, None)
            } {
                Ok(p) => p[0],
                Err((partial, e)) => {
                    unsafe {
                        for pipeline in partial {
                            if pipeline != vk::Pipeline::null() {
                                device.destroy_pipeline(pipeline, None);
                            }
                        }
                        device.destroy_pipeline_layout(layout, None);
                        device.destroy_shader_module(vert, None);
                        device.destroy_shader_module(frag, None);
                    }
                    return Err(e);
                }
            };
            unsafe {
                device.destroy_shader_module(vert, None);
                device.destroy_shader_module(frag, None);
            }
            Ok((layout, pipeline))
        })();
        match result {
            Ok((pipeline_layout, pipeline)) => Ok(Self {
                device,
                render_pass,
                pipeline_layout,
                pipeline,
                extent,
                _borrow: PhantomData,
            }),
            Err(e) => {
                unsafe { device.destroy_render_pass(render_pass, None) };
                Err(e)
            }
        }
    }

    /// Create framebuffer for one caller-owned acquired swapchain image view.
    pub unsafe fn create_framebuffer(
        &self,
        image_view: vk::ImageView,
    ) -> Result<vk::Framebuffer, vk::Result> {
        unsafe {
            self.device.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(self.render_pass)
                    .attachments(&[image_view])
                    .width(self.extent.width)
                    .height(self.extent.height)
                    .layers(1),
                None,
            )
        }
    }

    /// Record indexed-free instanced quad draw into acquired image framebuffer.
    /// `instance_count` is actual number of float4 records; zero only clears.
    /// Caller must submit with acquisition wait and present only after render completion.
    pub unsafe fn cmd_draw(
        &self,
        cmd: vk::CommandBuffer,
        framebuffer: vk::Framebuffer,
        instance_buffer: vk::Buffer,
        instance_count: u32,
        clear: [f32; 4],
    ) {
        let clear_values = [vk::ClearValue {
            color: vk::ClearColorValue { float32: clear },
        }];
        unsafe {
            self.device.cmd_begin_render_pass(
                cmd,
                &vk::RenderPassBeginInfo::default()
                    .render_pass(self.render_pass)
                    .framebuffer(framebuffer)
                    .render_area(vk::Rect2D::default().extent(self.extent))
                    .clear_values(&clear_values),
                vk::SubpassContents::INLINE,
            );
            if instance_count != 0 {
                self.device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline);
                self.device
                    .cmd_bind_vertex_buffers(cmd, 0, &[instance_buffer], &[0]);
                self.device.cmd_draw(cmd, 6, instance_count, 0, 0);
            }
            self.device.cmd_end_render_pass(cmd);
        }
    }
}

fn words(bytes: &[u8]) -> Result<Vec<u32>, vk::Result> {
    if bytes.len() % 4 != 0 {
        return Err(vk::Result::ERROR_INVALID_SHADER_NV);
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

impl Drop for VulkanParticlePipeline<'_> {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_pipeline(self.pipeline, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device.destroy_render_pass(self.render_pass, None);
        }
    }
}
