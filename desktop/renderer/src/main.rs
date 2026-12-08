mod camera;
mod snapshot;

/// Read u32-big-endian length-prefixed snapshots. Each payload remains bounded
/// by the same limit as the existing single-snapshot parser.
fn read_snapshot_stream<R: Read>(
    mut input: R,
    mut consume: impl FnMut(snapshot::Snapshot) -> Result<(), String>,
) -> Result<(), String> {
    let mut previous_tick: Option<u64> = None;
    let mut previous_revision: Option<u64> = None;
    loop {
        let mut header = [0u8; 4];
        let mut count = 0;
        while count < header.len() {
            match input.read(&mut header[count..]) {
                Ok(0) if count == 0 => {
                    return if previous_tick.is_none() {
                        Err("empty snapshot stream".into())
                    } else {
                        Ok(())
                    };
                }
                Ok(0) => return Err("truncated snapshot frame header".into()),
                Ok(n) => count += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.to_string()),
            }
        }
        let len = u32::from_be_bytes(header) as usize;
        if len == 0 || len > snapshot::MAX_SNAPSHOT_BYTES {
            return Err(format!("invalid snapshot frame length {len}"));
        }
        let mut bytes = vec![0; len];
        input
            .read_exact(&mut bytes)
            .map_err(|e| format!("truncated snapshot frame: {e}"))?;
        let parsed =
            snapshot::parse_snapshot(&bytes).map_err(|e| format!("snapshot error: {e:?}"))?;
        let tick: u64 = parsed
            .tick
            .parse()
            .map_err(|_| "snapshot tick exceeds u64")?;
        if tick.to_string() != parsed.tick {
            return Err("snapshot tick must be canonical decimal".into());
        }
        if previous_tick.is_some_and(|old| tick <= old)
            || previous_revision.is_some_and(|old| parsed.revision <= old)
        {
            return Err("snapshot tick and revision must increase".into());
        }
        previous_tick = Some(tick);
        previous_revision = Some(parsed.revision);
        consume(parsed)?;
    }
}

#[cfg(test)]
mod stream_tests {
    use super::*;
    fn frame(json: &[u8], out: &mut Vec<u8>) {
        out.extend_from_slice(&(json.len() as u32).to_be_bytes());
        out.extend_from_slice(json);
    }
    #[test]
    fn reads_multiple_bounded_actual_shape_snapshots() {
        let mut bytes = Vec::new();
        frame(br#"{"tick":"1","revision":1,"selection":null,"truncated":false,"particles":[{"id":"p","position_m":[1,2,3],"radius_m":0.5}]}"#, &mut bytes);
        frame(br#"{"tick":"2","revision":2,"selection":null,"truncated":false,"particles":[{"id":"p","position_m":[2,2,3],"radius_m":0.5}]}"#, &mut bytes);
        let mut result = Vec::new();
        read_snapshot_stream(bytes.as_slice(), |frame| {
            result.push(frame);
            Ok(())
        })
        .unwrap();
        assert_eq!(result.len(), 2);
        assert_eq!(result[1].tick, "2");
    }
    #[test]
    fn rejects_oversized_and_invalid_step_or_revision() {
        let oversized = ((snapshot::MAX_SNAPSHOT_BYTES as u32) + 1)
            .to_be_bytes()
            .to_vec();
        assert!(read_snapshot_stream(oversized.as_slice(), |_| Ok(())).is_err());
        let mut invalid = Vec::new();
        frame(
            br#"{"tick":"1","revision":2,"selection":null,"truncated":false,"particles":[]}"#,
            &mut invalid,
        );
        frame(
            br#"{"tick":"2","revision":2,"selection":null,"truncated":false,"particles":[]}"#,
            &mut invalid,
        );
        assert!(read_snapshot_stream(invalid.as_slice(), |_| Ok(())).is_err());
        let mut overflow = Vec::new();
        frame(br#"{"tick":"18446744073709551616","revision":1,"selection":null,"truncated":false,"particles":[]}"#, &mut overflow);
        assert!(
            read_snapshot_stream(overflow.as_slice(), |_| panic!(
                "invalid tick reached consumer"
            ))
            .is_err()
        );
    }
}

use std::{
    env, fs,
    io::{self, Read, Write},
    process,
    sync::{Arc, mpsc},
};
use wgpu::util::DeviceExt;
use winit::{
    application::ApplicationHandler,
    event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    window::{Window, WindowId},
};

const SHADER: &str = r#"
struct VertexOut { @builtin(position) position: vec4<f32>, @location(0) color: vec4<f32> };
@vertex fn vs_main(@location(0) position: vec3<f32>, @location(1) color: vec4<f32>) -> VertexOut {
    var out: VertexOut;
    out.position = vec4<f32>(position, 1.0);
    out.color = color;
    return out;
}
@fragment fn fs_main(in: VertexOut) -> @location(0) vec4<f32> { return in.color; }
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    position: [f32; 3],
    color: [f32; 4],
}

const ATTRS: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x4];
impl Vertex {
    fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &ATTRS,
        }
    }
}

struct App {
    points: Vec<([f32; 3], f32)>,
    pick_ids: Vec<String>,
    selected_id: Option<String>,
    camera: camera::Camera,
    cursor: Option<[f64; 2]>,
    dragging: bool,
    window: Option<Arc<Window>>,
    state: Option<GpuState>,
    frames: Option<u64>,
    drawn: u64,
    stream: Option<mpsc::Receiver<Result<snapshot::Snapshot, String>>>,
    pending: Option<(String, u64)>,
    stream_error: Option<String>,
}
struct GpuState {
    _instance: wgpu::Instance,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::RenderPipeline,
    vertex_buffer: wgpu::Buffer,
    vertex_count: u32,
    config: wgpu::SurfaceConfiguration,
}

impl App {
    fn new(points: Vec<([f32; 3], f32)>, frames: Option<u64>) -> Self {
        Self {
            points,
            pick_ids: Vec::new(),
            selected_id: None,
            camera: camera::Camera::new([0.0, 0.0], 1.0).unwrap(),
            cursor: None,
            dragging: false,
            window: None,
            state: None,
            frames,
            drawn: 0,
            stream: None,
            pending: None,
            stream_error: None,
        }
    }
    fn init_gpu(&mut self, window: Arc<Window>) -> Result<(), String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| e.to_string())?;
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .ok_or_else(|| "no compatible graphics adapter found".to_owned())?;
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("genesis native viewport"),
                ..Default::default()
            },
            None,
        ))
        .map_err(|e| e.to_string())?;
        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(wgpu::TextureFormat::is_srgb)
            .or_else(|| caps.formats.first().copied())
            .ok_or("surface has no formats")?;
        let size = window.inner_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            present_mode: caps
                .present_modes
                .first()
                .copied()
                .unwrap_or(wgpu::PresentMode::Fifo),
            alpha_mode: caps
                .alpha_modes
                .first()
                .copied()
                .unwrap_or(wgpu::CompositeAlphaMode::Auto),
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &config);
        let vertices = tessellate(&project_camera_mesh(
            &self.points,
            self.camera,
            [config.width, config.height],
        ));
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("snapshot particle geometry"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("native viewport shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("viewport pipeline layout"),
            bind_group_layouts: &[],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("actual-state particle pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Vertex::layout()],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview: None,
            cache: None,
        });
        self.window = Some(window.clone());
        self.state = Some(GpuState {
            _instance: instance,
            surface,
            device,
            queue,
            pipeline,
            vertex_buffer,
            vertex_count: vertices.len() as u32,
            config,
        });
        Ok(())
    }
    fn sync_selection_title(&self) {
        if let Some(window) = &self.window {
            if let Some(id) = &self.selected_id {
                window.set_title(&format!("Genesis — particle {id}"));
            } else {
                window.set_title("Genesis — bounded snapshot viewport");
            }
        }
    }

    fn update_mesh(&mut self) {
        if let Some(gpu) = &mut self.state {
            let vertices = tessellate(&project_camera_mesh(
                &self.points,
                self.camera,
                [gpu.config.width, gpu.config.height],
            ));
            gpu.vertex_buffer = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("camera-projected particle geometry"),
                    contents: bytemuck::cast_slice(&vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                });
            gpu.vertex_count = vertices.len() as u32;
        }
    }
    fn draw(&mut self) {
        let (Some(window), Some(gpu)) = (&self.window, &mut self.state) else {
            return;
        };
        let frame = match gpu.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                gpu.surface.configure(&gpu.device, &gpu.config);
                window.request_redraw();
                return;
            }
            Err(wgpu::SurfaceError::Timeout) => {
                window.request_redraw();
                return;
            }
            Err(wgpu::SurfaceError::OutOfMemory) => {
                eprintln!("GPU surface out of memory");
                process::exit(2);
            }
            Err(_) => return,
        };
        let view = frame.texture.create_view(&Default::default());
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("viewport frame"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("viewport pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.025,
                            g: 0.035,
                            b: 0.055,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&gpu.pipeline);
            pass.set_vertex_buffer(0, gpu.vertex_buffer.slice(..));
            pass.draw(0..gpu.vertex_count, 0..1);
        }
        gpu.queue.submit(Some(encoder.finish()));
        frame.present();
        let presented = self.pending.is_some();
        if let Some((tick, revision)) = self.pending.take() {
            println!("presented_snapshot tick={tick} revision={revision}");
            let _ = io::stdout().flush();
            self.drawn += 1;
        } else if self.stream.is_none() {
            self.drawn += 1;
        }
        if self.frames.is_some_and(|limit| self.drawn >= limit) {
            // The event loop exits after current borrow ends in window_event.
        } else if self.stream.is_none() || presented {
            window.request_redraw();
        }
    }
}

impl ApplicationHandler for App {
    fn user_event(&mut self, _: &ActiveEventLoop, _: ()) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }

    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let attrs = Window::default_attributes().with_title("Genesis — bounded snapshot viewport");
        match event_loop.create_window(attrs) {
            Ok(window) => {
                if let Err(e) = self.init_gpu(Arc::new(window)) {
                    eprintln!("renderer init failed: {e}");
                    event_loop.exit();
                }
            }
            Err(e) => {
                eprintln!("window creation failed: {e}");
                event_loop.exit();
            }
        }
    }
    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        if self.window.as_ref().is_none_or(|w| w.id() != id) {
            return;
        }
        match event {
            WindowEvent::CursorMoved { position, .. } => {
                let next = [position.x, position.y];
                if self.dragging {
                    if let Some(old) = self.cursor {
                        self.camera.pan_pixels(next[0] - old[0], next[1] - old[1]);
                        self.update_mesh();
                        if let Some(window) = &self.window {
                            window.request_redraw();
                        }
                    }
                }
                self.cursor = Some(next);
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => {
                self.dragging = state == ElementState::Pressed;
            }
            WindowEvent::MouseInput {
                state: ElementState::Pressed,
                button: MouseButton::Right,
                ..
            } => {
                if let (Some(cursor), Some(window)) = (self.cursor, &self.window) {
                    let size = window.inner_size();
                    self.selected_id =
                        pick_rendered(&self.points, self.camera, [size.width, size.height], cursor)
                            .and_then(|index| self.pick_ids.get(index))
                            .cloned();
                    self.sync_selection_title();
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let amount = match delta {
                    MouseScrollDelta::LineDelta(_, y) => f64::from(y),
                    MouseScrollDelta::PixelDelta(p) => p.y / 40.0,
                };
                if let (Some(cursor), Some(window)) = (self.cursor, &self.window) {
                    let size = window.inner_size();
                    self.camera.zoom_at(
                        1.1_f64.powf(amount),
                        cursor,
                        [f64::from(size.width), f64::from(size.height)],
                    );
                    self.update_mesh();
                    if let Some(window) = &self.window {
                        window.request_redraw();
                    }
                }
            }
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed
                    && event.logical_key == winit::keyboard::Key::Character("r".into()) =>
            {
                self.camera = camera::Camera::new([0.0, 0.0], 1.0).unwrap();
                self.update_mesh();
                if let Some(window) = &self.window {
                    window.request_redraw();
                }
            }
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(gpu) = &mut self.state {
                    gpu.config.width = size.width.max(1);
                    gpu.config.height = size.height.max(1);
                    gpu.surface.configure(&gpu.device, &gpu.config);
                }
                self.update_mesh();
                if let Some(window) = &self.window {
                    window.request_redraw();
                }
            }
            WindowEvent::RedrawRequested => {
                if let Some(stream) = &self.stream {
                    if self.pending.is_none() {
                        match stream.try_recv() {
                            Ok(Ok(snapshot)) => {
                                self.points = project_particles(&snapshot.particles);
                                self.pick_ids =
                                    snapshot.particles.iter().map(|p| p.id.clone()).collect();
                                if self
                                    .selected_id
                                    .as_ref()
                                    .is_some_and(|id| !self.pick_ids.contains(id))
                                {
                                    self.selected_id = None;
                                    self.sync_selection_title();
                                }
                                self.update_mesh();
                                self.pending = Some((snapshot.tick, snapshot.revision));
                            }
                            Ok(Err(error)) => {
                                self.stream_error = Some(error);
                                event_loop.exit();
                                return;
                            }
                            Err(mpsc::TryRecvError::Empty) => {}
                            Err(mpsc::TryRecvError::Disconnected) => {
                                event_loop.exit();
                                return;
                            }
                        }
                    }
                }
                self.draw();
                if self.frames.is_some_and(|limit| self.drawn >= limit) {
                    event_loop.exit();
                }
            }
            _ => {}
        }
    }
}

fn read_input() -> Result<(Vec<u8>, Option<u64>), String> {
    let mut args = env::args().skip(1);
    let mut frames = None;
    let mode = args.next();
    let bytes = match mode.as_deref() {
        Some("--file") => {
            let path = args.next().ok_or("missing path after --file")?;
            let mut b = Vec::new();
            fs::File::open(path)
                .map_err(|e| e.to_string())?
                .take((snapshot::MAX_SNAPSHOT_BYTES + 1) as u64)
                .read_to_end(&mut b)
                .map_err(|e| e.to_string())?;
            b
        }
        Some("--stdin") => {
            let mut b = Vec::new();
            io::stdin()
                .take((snapshot::MAX_SNAPSHOT_BYTES + 1) as u64)
                .read_to_end(&mut b)
                .map_err(|e| e.to_string())?;
            b
        }
        Some(other) => {
            return Err(format!(
                "unknown argument {other}; use --file PATH or --stdin"
            ));
        }
        None => return Err("usage: genesis-native-renderer --file PATH | --stdin".into()),
    };
    while let Some(arg) = args.next() {
        if arg == "--frames" {
            let n: u64 = args
                .next()
                .ok_or("missing count after --frames")?
                .parse()
                .map_err(|_| "invalid frame count")?;
            if n == 0 {
                return Err("frame count must be positive".into());
            }
            frames = Some(n);
        } else {
            return Err(format!("unexpected argument {arg}"));
        }
    }
    Ok((bytes, frames))
}

fn project_camera_mesh(
    points: &[([f32; 3], f32)],
    camera: camera::Camera,
    size: [u32; 2],
) -> Vec<([f32; 3], f32)> {
    let half = size.map(|n| f64::from(n.max(1)) / 2.0);
    let zoom = camera.pixels_per_meter;
    points
        .iter()
        .map(|(p, radius)| {
            let x = (f64::from(p[0]) - camera.center_m[0] / half[0]) * zoom;
            let y = (f64::from(p[1]) - camera.center_m[1] / half[1]) * zoom;
            (
                [x as f32, y as f32, p[2]],
                (f64::from(*radius) * zoom) as f32,
            )
        })
        .collect()
}

#[test]
fn camera_reprojects_known_geometry_and_preserves_default_fit() {
    let points = [([0.25, -0.5, 0.3], 0.125)];
    let mut camera = camera::Camera::new([0.0, 0.0], 1.0).unwrap();
    assert_eq!(project_camera_mesh(&points, camera, [800, 400]), points);
    assert!(camera.pan_pixels(100.0, 100.0));
    assert_eq!(
        project_camera_mesh(&points, camera, [800, 400]),
        [([0.5, -1.0, 0.3], 0.125)]
    );
    assert!(camera.zoom_at(2.0, [400.0, 200.0], [800.0, 400.0]));
    assert_eq!(
        project_camera_mesh(&points, camera, [800, 400]),
        [([1.0, -2.0, 0.3], 0.25)]
    );
}

fn pick_rendered(
    points: &[([f32; 3], f32)],
    camera: camera::Camera,
    size: [u32; 2],
    cursor: [f64; 2],
) -> Option<usize> {
    if size.contains(&0) || !cursor.iter().all(|v| v.is_finite()) {
        return None;
    }
    let [w, h] = size.map(f64::from);
    let [x, y] = [2.0 * cursor[0] / w - 1.0, 1.0 - 2.0 * cursor[1] / h];
    let root3 = 3.0f64.sqrt();
    // No depth test: the last covering hexagon wins, matching draw order.
    project_camera_mesh(points, camera, size)
        .iter()
        .rposition(|(p, r)| {
            let dx = (x - f64::from(p[0])).abs();
            let dy = (y - f64::from(p[1])).abs();
            let r = f64::from(*r);
            dy <= r * root3 / 2.0 && dx + dy / root3 <= r
        })
}

#[test]
fn pick_uses_current_render_projection_and_draw_order() {
    let points = [([0., 0., 0.], 0.125), ([0., 0., 0.], 0.125)];
    let mut c = camera::Camera::new([0., 0.], 1.).unwrap();
    assert_eq!(pick_rendered(&points, c, [800, 400], [400., 200.]), Some(1));
    assert!(c.pan_pixels(100., 50.));
    assert_eq!(pick_rendered(&points, c, [800, 400], [400., 200.]), None);
    assert_eq!(pick_rendered(&points, c, [800, 400], [500., 250.]), Some(1));
}

fn tessellate(points: &[([f32; 3], f32)]) -> Vec<Vertex> {
    let mut vertices = Vec::with_capacity(points.len().saturating_mul(18));
    for (center, radius) in points {
        // Visual sizing only; retain authored radius without a minimum clamp.
        let r = *radius;
        let color = [0.32, 0.78, 0.96, 1.0];
        for i in 0..6 {
            let a = i as f32 * std::f32::consts::TAU / 6.0;
            let b = (i + 1) as f32 * std::f32::consts::TAU / 6.0;
            let p = |angle: f32| {
                [
                    center[0] + r * angle.cos(),
                    center[1] + r * angle.sin(),
                    center[2],
                ]
            };
            vertices.extend([
                Vertex {
                    position: *center,
                    color,
                },
                Vertex {
                    position: p(a),
                    color,
                },
                Vertex {
                    position: p(b),
                    color,
                },
            ]);
        }
    }
    vertices
}

fn run_stream() -> Result<(), String> {
    let mut args = env::args().skip(2);
    let frames = match args.next().as_deref() {
        None => None,
        Some("--frames") => Some(
            args.next()
                .ok_or("missing frame count")?
                .parse::<u64>()
                .map_err(|_| "invalid frame count")?,
        ),
        _ => return Err("expected --stream-stdin [--frames N]".into()),
    };
    if frames == Some(0) || args.next().is_some() {
        return Err("invalid stream arguments".into());
    }
    let event_loop = EventLoop::with_user_event()
        .build()
        .map_err(|e| e.to_string())?;
    let proxy = event_loop.create_proxy();
    let (tx, rx) = mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let result = read_snapshot_stream(io::stdin().lock(), |snapshot| {
            tx.send(Ok(snapshot)).map_err(|_| "viewport closed")?;
            proxy.send_event(()).map_err(|_| "viewport closed".into())
        });
        if let Err(error) = result {
            let _ = tx.send(Err(error));
        }
        drop(tx);
        let _ = proxy.send_event(());
    });
    let mut app = App::new(Vec::new(), frames);
    app.stream = Some(rx);
    event_loop.run_app(&mut app).map_err(|e| e.to_string())?;
    if let Some(error) = app.stream_error {
        return Err(error);
    }
    if app.drawn == 0 || frames.is_some_and(|expected| expected != app.drawn) {
        return Err(format!(
            "stream presentation incomplete: presented={}",
            app.drawn
        ));
    }
    println!("presented_frames={}", app.drawn);
    Ok(())
}

fn main() {
    if env::args().nth(1).as_deref() == Some("--stream-stdin") {
        if let Err(e) = run_stream() {
            eprintln!("snapshot stream failed: {e}");
            process::exit(2);
        }
        return;
    }
    let (bytes, frames) = match read_input() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("input error: {e}");
            process::exit(2);
        }
    };
    let snapshot = match snapshot::parse_snapshot(&bytes) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("snapshot error: {e:?}");
            process::exit(2);
        }
    };
    // Provisional viewport fit from actual snapshot extrema; SI radii use same scale.
    let points = project_particles(&snapshot.particles);
    println!(
        "snapshot tick={} revision={} particles={} truncated={}",
        snapshot.tick,
        snapshot.revision,
        points.len(),
        snapshot.truncated
    );
    let event_loop = EventLoop::new().unwrap_or_else(|e| {
        eprintln!("event loop failed: {e}");
        process::exit(2);
    });
    let mut app = App::new(points, frames);
    app.pick_ids = snapshot.particles.iter().map(|p| p.id.clone()).collect();
    if let Err(e) = event_loop.run_app(&mut app) {
        eprintln!("event loop failed: {e}");
        process::exit(2);
    }
    if let Some(expected) = frames {
        if app.drawn != expected {
            eprintln!(
                "frame smoke incomplete: presented={} expected={expected}",
                app.drawn
            );
            process::exit(2);
        }
        println!("presented_frames={}", app.drawn);
    }
}

fn project_particles(particles: &[snapshot::Particle]) -> Vec<([f32; 3], f32)> {
    if particles.is_empty() {
        return Vec::new();
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in particles {
        for i in 0..3 {
            lo[i] = lo[i].min(p.position_m[i]);
            hi[i] = hi[i].max(p.position_m[i]);
        }
    }
    let center = std::array::from_fn::<_, 3, _>(|i| (lo[i] + hi[i]) * 0.5);
    let extent = (0..3).map(|i| hi[i] - lo[i]).fold(0.0_f64, f64::max);
    let scale = if extent > 0.0 {
        extent / 1.6
    } else {
        particles.iter().map(|p| p.radius_m).fold(0.0_f64, f64::max) / 0.16
    }
    .max(f64::MIN_POSITIVE);
    particles
        .iter()
        .map(|p| {
            (
                [
                    ((p.position_m[0] - center[0]) / scale) as f32,
                    ((p.position_m[1] - center[1]) / scale) as f32,
                    ((p.position_m[2] - center[2]) / scale) as f32,
                ],
                (p.radius_m / scale) as f32,
            )
        })
        .collect()
}
