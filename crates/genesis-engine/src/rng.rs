//! Version-1 production identity mapping for Philox4x32-10.
use cudarc::{
    driver::{CudaContext, LaunchConfig, PushKernelArg},
    nvrtc::Ptx,
};
use std::{error::Error, sync::Arc};

const PTX: &str = include_str!("../../../kernels/philox.ptx");
pub const MAPPING_VERSION: u32 = 1;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DrawId {
    pub handle: u64,
    pub tick: u64,
    pub domain: u32,
    pub event: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mapping {
    pub counter: [u32; 4],
    pub key: [u32; 2],
}

impl DrawId {
    /// Injective for fixed seed across full handle/tick/domain/event ranges; different seeds are not disjoint stream namespaces.
    pub fn map(self, seed: u64) -> Mapping {
        Mapping {
            counter: [
                self.handle as u32,
                (self.handle >> 32) as u32,
                self.tick as u32,
                (self.tick >> 32) as u32,
            ],
            key: [
                (seed as u32) ^ self.domain,
                (seed >> 32) as u32 ^ self.event,
            ],
        }
    }
}

/// Execute production-mapped draws on supplied CUDA context; each result has 4 u32 lanes.
pub fn draw_gpu(
    ctx: &Arc<CudaContext>,
    seed: u64,
    ids: &[DrawId],
) -> Result<Vec<[u32; 4]>, Box<dyn Error>> {
    if ids.len() > 65536 {
        return Err("bounded RNG inspection limit".into());
    }
    let n = ids.len() as u32;
    let mapped: Vec<_> = ids.iter().map(|id| id.map(seed)).collect();
    let counters: Vec<u32> = mapped.iter().flat_map(|m| m.counter).collect();
    let keys: Vec<u32> = mapped.iter().flat_map(|m| m.key).collect();
    let stream = ctx.default_stream();
    if ids.is_empty() {
        return Ok(Vec::new());
    }
    let mut dc = stream.clone_htod(&counters)?;
    let mut dk = stream.clone_htod(&keys)?;
    let mut out = stream.alloc_zeros::<u32>(ids.len() * 4)?;
    let module = ctx.load_module(Ptx::from_src(PTX))?;
    let function = module.load_function("philox_mapped_batch")?;
    // SAFETY: buffers contain 4/2/4 u32 per item and grid covers ids.len().
    unsafe {
        stream
            .launch_builder(&function)
            .arg(&mut dc)
            .arg(&mut dk)
            .arg(&mut out)
            .arg(&n)
            .launch(LaunchConfig::for_num_elems(ids.len() as u32))?;
    }
    stream.synchronize()?;
    let words = stream.clone_dtoh(&out)?;
    Ok(words.as_chunks::<4>().0.to_vec())
}
