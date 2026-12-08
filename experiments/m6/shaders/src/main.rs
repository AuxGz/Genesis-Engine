use naga::back::spv;
use naga::front::wgsl;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use std::{env, fs, path::PathBuf};

const VERTEX: &str = r#"
@vertex
fn vs_main(@location(0) position: vec2<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(position, 0.0, 1.0);
}
"#;
const FRAGMENT: &str = r#"
@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.5, 0.0, 1.0);
}
"#;

// Input is one arena particle per instance: xyz center and world-space radius.
// Draw six vertices per instance; particle_corner is interpolated for circular clipping.
const PARTICLE: &str = r#"
struct ParticleVertex {
    @builtin(position) position: vec4<f32>,
    @location(0) particle_corner: vec2<f32>,
};

@vertex
fn vs_particle(
    @location(0) particle: vec4<f32>,
    @builtin(vertex_index) vertex_index: u32,
) -> ParticleVertex {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
        vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    );
    let corner = corners[vertex_index % 6u];
    var out: ParticleVertex;
    // Arena packing uses a zero-origin world normalized by its maximum extent.
    out.position = vec4<f32>(2.0 * (particle.xy + corner * particle.w) - vec2<f32>(1.0), particle.z, 1.0);
    out.particle_corner = corner;
    return out;
}

@fragment
fn fs_particle(@location(0) particle_corner: vec2<f32>) -> @location(0) vec4<f32> {
    if (dot(particle_corner, particle_corner) > 1.0) {
        discard;
    }
    return vec4<f32>(1.0, 0.5, 0.0, 1.0);
}
"#;

fn emit(source: &str, entry: &str, stage: naga::ShaderStage, out: PathBuf) {
    let module = wgsl::parse_str(source).expect("WGSL parse failed");
    let info = Validator::new(ValidationFlags::all(), Capabilities::empty())
        .validate(&module)
        .expect("WGSL validation failed");
    assert!(
        module.entry_points.iter().any(|e| e.name == entry),
        "missing entry point {entry}"
    );
    let options = spv::Options::default();
    let pipeline = spv::PipelineOptions {
        shader_stage: stage,
        entry_point: entry.into(),
    };
    let words = spv::write_vec(&module, &info, &options, Some(&pipeline))
        .expect("SPIR-V generation failed");
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    fs::write(out, bytes).expect("write SPIR-V failed");
}
fn main() {
    let dir = PathBuf::from(env::args_os().nth(1).unwrap_or_else(|| ".".into()));
    fs::create_dir_all(&dir).unwrap();
    emit(
        VERTEX,
        "vs_main",
        naga::ShaderStage::Vertex,
        dir.join("vertex.spv"),
    );
    emit(
        FRAGMENT,
        "fs_main",
        naga::ShaderStage::Fragment,
        dir.join("fragment.spv"),
    );
    emit(
        PARTICLE,
        "vs_particle",
        naga::ShaderStage::Vertex,
        dir.join("particle_vertex.spv"),
    );
    emit(
        PARTICLE,
        "fs_particle",
        naga::ShaderStage::Fragment,
        dir.join("particle_fragment.spv"),
    );
}
