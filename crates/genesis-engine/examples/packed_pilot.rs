use cudarc::{
    driver::{CudaContext, LaunchConfig, PushKernelArg, sys::CUevent_flags},
    nvrtc::Ptx,
};
use serde_json::json;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let n = 8 * 1024 * 1024u32 + 1;
    let src: Vec<u8> = (0..n)
        .map(|i| ((i.wrapping_mul(13) ^ (i >> 4)) & 15) as u8)
        .collect();
    let packed: Vec<u8> = src
        .chunks(2)
        .map(|v| v[0] | (v.get(1).copied().unwrap_or(0) << 4))
        .collect();
    let ctx = CudaContext::new(0)?;
    let st = ctx.default_stream();
    let module = ctx.load_module(Ptx::from_src(include_str!("../../../kernels/packed.ptx")))?;
    let a = st.clone_htod(&src)?;
    let b = st.clone_htod(&packed)?;
    let mut out = st.alloc_zeros::<u8>(src.len())?;
    let mut samples = [Vec::new(), Vec::new()];
    for round in 0..9 {
        for j in 0..2 {
            let i = (round + j) % 2;
            let func = module.load_function(["reference", "packed"][i])?;
            let flags = Some(CUevent_flags::CU_EVENT_DEFAULT);
            let start = ctx.new_event(flags)?;
            let end = ctx.new_event(flags)?;
            start.record(&st)?;
            // SAFETY: one guarded thread per logical element; packed input holds ceil(n/2) bytes.
            unsafe {
                st.launch_builder(&func)
                    .arg(if i == 0 { &a } else { &b })
                    .arg(&mut out)
                    .arg(&n)
                    .launch(LaunchConfig::for_num_elems(n))
            }?;
            end.record(&st)?;
            end.synchronize()?;
            let ms = start.elapsed_ms(&end)?;
            if round >= 2 {
                samples[i].push(ms);
            }
            if round == 0 {
                assert_eq!(st.clone_dtoh(&out)?, src);
            }
        }
    }
    println!(
        "{}",
        json!({"gpu":ctx.name()?,"profile":"release","scenario":"sequential metadata decode to u8","elements":n,"input_bytes":[src.len(),packed.len()],"output_bytes":n,"warmups_per_variant":2,"order":"alternating","unit":"CUDA event ms","reference_ms":samples[0],"packed_ms":samples[1],"exact_output":true,"timed_host_transfers":0})
    );
    Ok(())
}
