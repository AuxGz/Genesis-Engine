use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;

const LINEAR_DRAG_PTX: &str = include_str!("../../../kernels/linear_drag.ptx");

// Independent f64 analytic reference: v(t)=u+a*tau+(v0-u-a*tau)e^(-t/tau),
// x(t)=x0+(u+a*tau)t+(v0-u-a*tau)tau(1-e^(-t/tau)).
fn analytic(x0: f64, v0: f64, u: f64, a: f64, tau: f64, dt: f64) -> (f64, f64) {
    let terminal = u + a * tau;
    let decay = (-dt / tau).exp();
    (
        x0 + terminal * dt + (v0 - terminal) * tau * (1.0 - decay),
        terminal + (v0 - terminal) * decay,
    )
}

fn launch(initial: &[f32; 24], dt: f32, tau: f32, fluid: [f32; 3], accel: [f32; 3]) -> Vec<f32> {
    let ctx = CudaContext::new(0).expect("real CUDA device required");
    let stream = ctx.default_stream();
    let module = ctx.load_module(Ptx::from_src(LINEAR_DRAG_PTX)).unwrap();
    let func = module.load_function("linear_drag_update").unwrap();
    let capacity = 4u32;
    let live = 2u32;
    let mut state = stream.clone_htod(initial).unwrap();
    unsafe {
        stream
            .launch_builder(&func)
            .arg(&mut state)
            .arg(&capacity)
            .arg(&live)
            .arg(&dt)
            .arg(&tau)
            .arg(&fluid[0])
            .arg(&fluid[1])
            .arg(&fluid[2])
            .arg(&accel[0])
            .arg(&accel[1])
            .arg(&accel[2])
            .launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
    }
    stream.synchronize().unwrap();
    stream.clone_dtoh(&state).unwrap()
}

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn stokes_drag_matches_analytic_decay_and_terminal_settling() {
    // Scaled runtime fixture: tau=0.4 s, constant prescribed flow, and
    // effective acceleration combines gravity and buoyancy: a_y=-2 m/s^2.
    let initial = [
        0.25, -0.5, 1.0, 91.0, // x
        -0.75, 0.0, 0.25, 92.0, // y
        2.0, -1.0, 0.5, 93.0, // z
        3.0, 0.0, -2.0, 94.0, // vx
        1.5, 0.0, 0.5, 95.0, // vy
        0.0, 0.0, 2.0, 96.0, // vz
    ];
    let fluid = [0.5f32, 0.25, -0.5];
    let accel = [0.0f32, -2.0, 0.0];
    let tau = 0.4f32;

    // Multi-step integration tests the terminal settling limit and decay
    // monotonically approaches v_terminal=u+a*tau in the no-force x axis.
    let mut state = initial;
    let mut previous_relative_energy = f64::INFINITY;
    for step in 0..400 {
        let next = launch(&state, 0.01, tau, fluid, accel);
        let relative_energy: f64 = (0..3)
            .map(|axis| {
                let v = next[(axis + 3) * 4] as f64;
                let u = fluid[axis] as f64;
                (v - u).powi(2)
            })
            .sum();
        // For y, constant acceleration shifts equilibrium; energy is measured
        // against instantaneous terminal velocity, not raw fluid velocity.
        let terminal_energy: f64 = (0..3)
            .map(|axis| {
                let v = next[(axis + 3) * 4] as f64;
                let terminal = fluid[axis] as f64 + accel[axis] as f64 * tau as f64;
                (v - terminal).powi(2)
            })
            .sum();
        assert!(relative_energy.is_finite());
        assert!(terminal_energy <= previous_relative_energy || step == 0);
        previous_relative_energy = terminal_energy;
        state = next.try_into().expect("state length");
    }

    let elapsed = 400.0 * 0.01f32 as f64;
    let (expected_y, expected_vy) = analytic(
        initial[4] as f64,
        initial[16] as f64,
        fluid[1] as f64,
        accel[1] as f64,
        tau as f64,
        elapsed,
    );
    assert!(
        (state[4] as f64 - expected_y).abs() < 2e-4,
        "terminal-run y: got {}, expected {expected_y} at t={elapsed}",
        state[4]
    );
    assert!(
        (state[16] as f64 - expected_vy).abs() < 2e-5,
        "terminal-run vy: got {}, expected {expected_vy} at t={elapsed}",
        state[16]
    );
    let terminal_vy = fluid[1] as f64 + accel[1] as f64 * tau as f64;
    let initial_deviation = (initial[16] as f64 - terminal_vy).abs();
    assert!(
        (state[16] as f64 - terminal_vy).abs() < initial_deviation * 1e-4,
        "vy terminal distance {} exceeds 1e-4 of initial deviation {initial_deviation}",
        (state[16] as f64 - terminal_vy).abs()
    );

    // Single full-step FP32 result against independent f64 oracle, including
    // the small-dt polynomial branch and every axis of position and velocity.
    let dt = 1.0f32 / 2048.0;
    let got = launch(&initial, dt, tau, fluid, accel);
    for axis in 0..3 {
        let (expected_x, expected_v) = analytic(
            initial[axis * 4] as f64,
            initial[(axis + 3) * 4] as f64,
            fluid[axis] as f64,
            accel[axis] as f64,
            tau as f64,
            dt as f64,
        );
        assert!(
            (got[axis * 4] as f64 - expected_x).abs() < 2e-6,
            "axis {axis} position: got {}, expected {expected_x}",
            got[axis * 4]
        );
        assert!(
            (got[(axis + 3) * 4] as f64 - expected_v).abs() < 2e-6,
            "axis {axis} velocity: got {}, expected {expected_v}",
            got[(axis + 3) * 4]
        );
    }
    for plane in 0..6 {
        assert_eq!(
            got[plane * 4 + 2..plane * 4 + 4],
            initial[plane * 4 + 2..plane * 4 + 4]
        );
    }
}

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn neutral_buoyancy_has_zero_effective_acceleration_and_tracks_current() {
    let initial = [
        0.0, 5.0, 0.0, 0.0, // x
        2.0, -3.0, 1.0, 0.0, // y
        -1.0, 4.0, 0.5, 0.0, // z
        7.0, 5.0, -2.0, 0.0, // vx
        -4.0, 8.0, 2.5, 0.0, // vy
        3.0, -6.0, 0.0, 0.0,
    ]; // vz
    let fluid = [0.75f32, -0.25, 1.5];
    let zero_accel = [0.0f32; 3];
    let dt = 0.2f32;
    let tau = 0.3f32;
    let got = launch(&initial, dt, tau, fluid, zero_accel);
    for axis in 0..3 {
        let (x, v) = analytic(
            initial[axis * 4] as f64,
            initial[(axis + 3) * 4] as f64,
            fluid[axis] as f64,
            0.0,
            tau as f64,
            dt as f64,
        );
        assert!((got[axis * 4] as f64 - x).abs() < 2e-6);
        assert!((got[(axis + 3) * 4] as f64 - v).abs() < 2e-6);
    }
}
