use cudarc::driver::CudaContext;
use genesis_engine::arena_motion::{advance_closed_box_staged, reflect_axis_staged};

#[test]
#[ignore = "requires real CUDA"]
fn staged_reflection_commits_success_and_preserves_input_on_rejection() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let cap = 5usize;
    let live = 4usize;
    let mut initial = [9.0f32; 40];
    initial[5..10].copy_from_slice(&[0.125, 1.875, 1.0, 1.0, 11.0]);
    initial[20..25].copy_from_slice(&[-2.0, 3.0, 4.0, 5.0, 6.0]);
    initial[30..35].copy_from_slice(&[0.25, 0.5, 0.25, 0.25, 0.25]);
    let input = stream.clone_htod(&initial).unwrap();

    let candidate = reflect_axis_staged(&ctx, &input, cap, live, 1, 0.0, 2.0).unwrap();
    let mut expected = initial;
    expected[5] = 0.375;
    expected[6] = 1.125;
    expected[20] = 2.0;
    expected[21] = -3.0;
    assert_eq!(stream.clone_dtoh(&candidate).unwrap(), expected);
    assert_eq!(
        stream.clone_dtoh(&input).unwrap(),
        initial,
        "successful staging mutated input"
    );

    // Slot 2 position exceeds one usable width; transaction rejects candidate.

    let mut invalid = initial;
    invalid[7] = 4.0;
    let bad_input = stream.clone_htod(&invalid).unwrap();
    assert!(reflect_axis_staged(&ctx, &bad_input, cap, live, 1, 0.0, 2.0).is_err());
    assert_eq!(
        stream.clone_dtoh(&bad_input).unwrap(),
        invalid,
        "rejected staging mutated input"
    );
}

#[test]
#[ignore = "requires real CUDA"]
fn staged_gravity_folds_explicit_positions_on_all_axes_and_rolls_back_any_axis_error() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    let cap = 2usize;
    let live = 1usize;
    let mut initial = [0.0f32; 16];
    // Slot 0 starts at (0.5, 0.5, 0.5), velocity (1.0, -1.0, 0.5), radius 0.25.
    initial[0] = 0.5;
    initial[2] = 0.5;
    initial[4] = 0.5;
    initial[6] = 1.0;
    initial[8] = -1.0;
    initial[10] = 0.5;
    initial[12] = 0.25;
    initial[13] = 0.25;
    initial[14] = 1.0;
    initial[15] = 1.0;
    let input = stream.clone_htod(&initial).unwrap();
    let output = advance_closed_box_staged(
        &ctx,
        &input,
        cap,
        live,
        1.0,
        [0.0, 0.0, 0.0],
        [[0.0, 2.0]; 3],
    )
    .unwrap();
    let got = stream.clone_dtoh(&output).unwrap();
    // Radius-contracted center range is [0.25, 1.75]; raw (1.5, -0.5, 1.0)
    // reflects to (1.5, 1.0, 1.0) with velocity (1.0, 1.0, 0.5).
    assert_eq!(&got[0..2], &[1.5, 0.0]);
    assert_eq!(&got[2..4], &[1.0, 0.0]);
    assert_eq!(&got[4..6], &[1.0, 0.0]);
    assert_eq!(&got[6..8], &[1.0, 0.0]);
    assert_eq!(&got[8..10], &[1.0, 0.0]);
    assert_eq!(&got[10..12], &[0.5, 0.0]);
    assert_eq!(&got[12..], &initial[12..]);
    assert_eq!(stream.clone_dtoh(&input).unwrap(), initial);

    // Failure on late z-axis validates that preceding x/y stage work is discarded.
    let mut invalid = initial;
    invalid[4] = f32::NAN;
    let bad_input = stream.clone_htod(&invalid).unwrap();
    assert!(
        advance_closed_box_staged(&ctx, &bad_input, cap, live, 1.0, [0.0; 3], [[0.0, 2.0]; 3])
            .is_err()
    );
    let preserved = stream.clone_dtoh(&bad_input).unwrap();
    assert!(preserved[4].is_nan());
    for i in 0..16 {
        if i != 4 {
            assert_eq!(preserved[i], invalid[i]);
        }
    }
}

#[test]
#[ignore = "requires real CUDA"]
fn staged_gravity_rejection_on_each_axis_preserves_source() {
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    for axis in 0..3 {
        let mut initial = [0.0f32; 8];
        initial[axis] = 0.5;
        initial[3 + axis] = 0.0;
        initial[6] = 0.25;
        initial[7] = 1.0;
        // NaN on each selected axis position rejects only after staged gravity.
        initial[axis] = f32::NAN;
        let input = stream.clone_htod(&initial).unwrap();
        let result = advance_closed_box_staged(&ctx, &input, 1, 1, 0.1, [0.0; 3], [[0.0, 2.0]; 3]);
        assert!(
            result.is_err(),
            "axis {axis} unexpectedly accepted NaN geometry"
        );
        let unchanged = stream.clone_dtoh(&input).unwrap();
        assert!(unchanged[axis].is_nan(), "axis {axis} source changed");
        for i in 0..8 {
            if i != axis {
                assert_eq!(unchanged[i], initial[i]);
            }
        }
    }
}
#[test]
#[ignore = "requires real CUDA"]
fn gravity_and_walls_match_uniform_reference_above_prototype_limit() {
    use cudarc::driver::CudaContext;
    use genesis_engine::arena_motion::advance_closed_box_staged;
    let ctx = CudaContext::new(0).unwrap();
    let stream = ctx.default_stream();
    for count in [1_000, 10_000, 100_000] {
        let mut initial = vec![0.0f32; 8 * count];
        initial[..count].fill(1.0);
        initial[count..2 * count].fill(1.0);
        initial[2 * count..3 * count].fill(1.0);
        initial[6 * count..7 * count].fill(0.125);
        initial[7 * count..].fill(1.0);
        let input = stream.clone_htod(&initial).unwrap();
        let next = advance_closed_box_staged(
            &ctx,
            &input,
            count,
            count,
            0.5,
            [0.0, -2.0, 0.0],
            [[0.0, 2.0]; 3],
        )
        .unwrap();
        let mut expected = initial.clone();
        expected[count..2 * count].fill(0.75);
        expected[4 * count..5 * count].fill(-1.0);
        assert_eq!(stream.clone_dtoh(&next).unwrap(), expected, "{count} live");
        assert_eq!(stream.clone_dtoh(&input).unwrap(), initial);
        println!("gravity/walls component passed for {count} live slots");
    }
}
