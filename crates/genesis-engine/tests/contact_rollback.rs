use genesis_engine::session::Owner;
use serde_json::{Value, json};

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn nonconverged_velocity_tick_preserves_committed_physics() {
    const N: u64 = 32;
    let mut owner = Owner::new().unwrap();
    let mut config: Value =
        serde_json::from_str(include_str!("../../../experiments/phase1-aquatic.json")).unwrap();
    config["clock"]["tick_duration_ns"] = json!("10000");
    config["world"]["gravity_m_s2"] = json!([0, 0, 0]);
    let created = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"create","actor":"rollback-test","command":{"type":"create_particle_motion","mode":"stokes_position_contacts","config":config}})).unwrap());
    assert!(created.ok, "{:?}", created.error);
    let id = created.session_id.unwrap();
    for i in 0..N {
        // Adjacent centers start 1 nm clear and close by about 2.6 nm in one tick.
        // The smooth velocity gradient converges slowly under nearest-neighbor Jacobi.
        let x = 0.00002 + i as f64 * 0.000010001;
        let vx = 0.004 - i as f64 * (0.008 / (N - 1) as f64);
        let response = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":format!("spawn-{i}"),"actor":"rollback-test","session_id":id,"expected_revision":i+1,"command":{"type":"particle_spawn","position_m":[x,0.0008,0.0008],"velocity_m_s":[vx,0,0],"radius_m":5e-6,"mass_kg":1e-12}})).unwrap());
        assert!(response.ok, "spawn {i}: {:?}", response.error);
    }
    let observe = |owner: &mut Owner, request_id: &str, command: Value| {
        let response = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":request_id,"session_id":id,"command":command})).unwrap());
        assert!(response.ok, "{:?}", response.error);
        assert_eq!(response.tick.unwrap().0, 0);
        response.data.unwrap()
    };
    let particles = json!({"type":"particle_snapshot","limit":N});
    let field = json!({"type":"field_summary","field":"tracer"});
    let before = observe(&mut owner, "particles-before", particles.clone());
    assert_eq!(before["count"], N);
    let before_field = observe(&mut owner, "field-before", field.clone());
    let response = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"step","actor":"rollback-test","session_id":id,"expected_revision":N+1,"command":{"type":"step","ticks":1}})).unwrap());
    assert!(!response.ok, "expected velocity nonconvergence");
    let error = response.error.unwrap();
    assert_eq!(error.code, "GPU_ERROR");
    assert!(
        error
            .message
            .contains("multi-contact velocity did not converge"),
        "{error:?}"
    );
    assert_eq!(response.tick.unwrap().0, 0);
    assert_eq!(response.revision, Some(N + 2));
    let after = observe(&mut owner, "particles-after", particles);
    assert!(
        after["particles"] == before["particles"],
        "particle records changed"
    );
    let after_field = observe(&mut owner, "field-after", field);
    for key in [
        "total_mol",
        "min",
        "max",
        "mean",
        "negative_count",
        "nonfinite_count",
        "voxel_count",
    ] {
        assert_eq!(after_field[key], before_field[key], "tracer {key}");
    }
    let clock = observe(&mut owner, "clock-after", json!({"type":"validate"}));
    assert_eq!(clock["gpu_tick"], "0");
    assert_eq!(clock["field_due_count"], 0);
    let status = observe(&mut owner, "status-after", json!({"type":"status"}));
    assert_eq!(status["state"], "FAILED");
}
