//! CUDA-event timing for work enqueued on one stream.

use cudarc::driver::CudaStream;
use cudarc::driver::sys;

/// Enqueue `work` between two timing events on `stream`, then wait for the end event.
///
/// Closure must enqueue all measured CUDA work on the supplied stream. Event recording and
/// elapsed-time calculation use that same stream/context; no CPU wall-clock fallback exists.
pub fn measure_stage<T>(
    stream: &CudaStream,
    work: impl FnOnce() -> Result<T, String>,
) -> Result<(T, f32), String> {
    let start = stream
        .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
        .map_err(|e| e.to_string())?;
    let value = work()?;
    let end = stream
        .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
        .map_err(|e| e.to_string())?;
    end.synchronize().map_err(|e| e.to_string())?;
    let elapsed_ms = start.elapsed_ms(&end).map_err(|e| e.to_string())?;
    if !elapsed_ms.is_finite() || elapsed_ms < 0.0 {
        return Err(format!("invalid CUDA event duration: {elapsed_ms} ms"));
    }
    Ok((value, elapsed_ms))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cudarc::driver::CudaContext;

    #[test]
    #[ignore = "requires real CUDA; run explicitly for acceptance"]
    fn measures_work_enqueued_on_stream() {
        let ctx = CudaContext::new(0).unwrap();
        let stream = ctx.default_stream();
        let input = vec![42u32; 4096];
        let mut device = stream.alloc_zeros::<u32>(input.len()).unwrap();
        let ((), elapsed) = measure_stage(&stream, || {
            stream
                .memcpy_htod(&input, &mut device)
                .map_err(|e| e.to_string())
        })
        .unwrap();
        assert_eq!(stream.clone_dtoh(&device).unwrap(), input);
        assert!(elapsed.is_finite() && elapsed >= 0.0);
    }
}
