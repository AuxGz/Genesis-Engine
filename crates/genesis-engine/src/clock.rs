use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use std::sync::Arc;

pub struct GpuClock {
    ctx: Arc<CudaContext>,
    tick: CudaSlice<u64>,
    add: CudaFunction,
    committed: u64,
}
impl GpuClock {
    /// Allocate a new CUDA clock initialized to a previously validated logical tick.
    pub fn at_tick(ctx: Arc<CudaContext>, tick_value: u64) -> Result<Self, String> {
        let mut clock = Self::new(ctx)?;
        let stream = clock.ctx.default_stream();
        stream
            .memcpy_htod(&[tick_value], &mut clock.tick)
            .map_err(|e| e.to_string())?;
        stream.synchronize().map_err(|e| e.to_string())?;
        clock.committed = tick_value;
        Ok(clock)
    }
    pub fn new(ctx: Arc<CudaContext>) -> Result<Self, String> {
        let stream = ctx.default_stream();
        let tick = stream.alloc_zeros::<u64>(1).map_err(|e| e.to_string())?;
        let add = ctx
            .load_module(Ptx::from_src(include_str!("../../../kernels/clock.ptx")))
            .and_then(|m| m.load_function("advance"))
            .map_err(|e| e.to_string())?;
        Ok(Self {
            ctx,
            tick,
            add,
            committed: 0,
        })
    }
    pub fn read(&self) -> Result<u64, String> {
        self.ctx
            .default_stream()
            .clone_dtoh(&self.tick)
            .map(|v| v[0])
            .map_err(|e| e.to_string())
    }
    /// Exact size of the single device allocation, in bytes.
    pub fn allocated_bytes(&self) -> usize {
        self.tick.len() * std::mem::size_of::<u64>()
    }

    pub fn step(&mut self, n: u64) -> Result<u64, String> {
        let next = self.committed.checked_add(n).ok_or("tick overflow")?;
        let stream = self.ctx.default_stream();
        // SAFETY: one thread owns one initialized u64; stream retains allocation through completion.
        unsafe {
            stream
                .launch_builder(&self.add)
                .arg(&mut self.tick)
                .arg(&n)
                .launch(LaunchConfig::for_num_elems(1))
        }
        .map_err(|e| e.to_string())?;
        stream.synchronize().map_err(|e| e.to_string())?;
        self.committed = next;
        Ok(next)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires CUDA"]
    fn persistent_clock() {
        let mut clock = GpuClock::new(CudaContext::new(0).unwrap()).unwrap();
        assert_eq!(clock.allocated_bytes(), std::mem::size_of::<u64>());
        assert_eq!(clock.read().unwrap(), 0);
        for (delta, want) in [(10, 10), (3, 13)] {
            assert_eq!(clock.step(delta).unwrap(), want);
            assert_eq!(clock.read().unwrap(), want);
        }
        assert!(clock.step(u64::MAX).is_err());
        assert_eq!(clock.read().unwrap(), 13);
    }
}
