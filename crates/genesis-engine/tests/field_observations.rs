use genesis_core::command::{Command, DecimalTick, Request};
use genesis_engine::session::Owner;
use serde_json::{Value, json};

fn request(session_id: &str, request_id: &str, command: Value) -> Request<Command> {
    serde_json::from_value(json!({
        "schema_version": 1,
        "request_id": request_id,
        "session_id": session_id,
        "command": command,
    }))
    .expect("valid typed request")
}

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn field_observations_read_committed_gpu_state_without_mutating_revision_or_tick() {
    let mut owner = Owner::new().expect("CUDA device required");
    let config: Value =
        serde_json::from_str(include_str!("../../../experiments/phase1-aquatic.json"))
            .expect("fixture config");
    let create: Request<Command> = serde_json::from_value(json!({
        "schema_version": 1,
        "request_id": "field-create",
        "actor": "test:field-observations",
        "command": {"type": "create", "config": config}
    }))
    .expect("valid create request");
    let created = owner.apply(create);
    assert!(created.ok, "{:?}", created.error);
    let session_id = created.session_id.expect("created session id");
    assert_eq!(created.revision, Some(1));
    assert_eq!(created.tick, Some(DecimalTick(0)));

    let positions = vec![[0.00165, 0.00165, 0.00165], [0.00175, 0.00165, 0.00165]];
    let sampled = owner.apply(request(
        &session_id,
        "field-sample-before-step",
        json!({"type":"field_sample","field":"tracer","positions_m":positions}),
    ));
    assert!(sampled.ok, "{:?}", sampled.error);
    assert_eq!(sampled.revision, Some(1));
    assert_eq!(sampled.tick, Some(DecimalTick(0)));
    let values = sampled.data.as_ref().unwrap()["values"].as_array().unwrap();
    assert_eq!(values.len(), 2);
    let center = values[0].as_f64().unwrap();
    let adjacent = values[1].as_f64().unwrap();
    assert!(center.is_finite() && adjacent.is_finite());
    assert!(
        center > adjacent,
        "diffusion source should be localized: {center} vs {adjacent}"
    );
    assert!(center > 0.0 && center <= 1.0);
    assert!((0.0..=1.0).contains(&adjacent));

    let summary_before = owner.apply(request(
        &session_id,
        "field-summary-before-step",
        json!({"type":"field_summary","field":"tracer"}),
    ));
    assert!(summary_before.ok, "{:?}", summary_before.error);
    assert_eq!(summary_before.revision, Some(1));
    assert_eq!(summary_before.tick, Some(DecimalTick(0)));
    let summary = &summary_before.data.as_ref().unwrap();
    let mass_before = summary["total_mol"].as_f64().unwrap();
    assert!(mass_before.is_finite() && mass_before > 0.0);
    assert_eq!(summary["voxel_count"].as_u64(), Some(32 * 32 * 32));
    assert_eq!(summary["negative_count"].as_u64(), Some(0));
    assert_eq!(summary["nonfinite_count"].as_u64(), Some(0));

    let step: Request<Command> = serde_json::from_value(json!({
        "schema_version": 1,
        "request_id": "field-step",
        "session_id": session_id,
        "expected_revision": 1,
        "actor": "test:field-observations",
        "command": {"type":"step","ticks":1}
    }))
    .expect("valid step request");
    let step = owner.apply(step);
    assert!(step.ok, "{:?}", step.error);
    assert_eq!(step.revision, Some(2));
    assert_eq!(step.tick, Some(DecimalTick(1)));

    let sampled_after = owner.apply(request(
        &session_id,
        "field-sample-after-step",
        json!({"type":"field_sample","field":"tracer","positions_m":positions}),
    ));
    assert!(sampled_after.ok, "{:?}", sampled_after.error);
    assert_eq!(sampled_after.revision, Some(2));
    assert_eq!(sampled_after.tick, Some(DecimalTick(1)));
    let after_values = sampled_after.data.as_ref().unwrap()["values"]
        .as_array()
        .unwrap();
    let center_after = after_values[0].as_f64().unwrap();
    let adjacent_after = after_values[1].as_f64().unwrap();
    assert!(
        center_after < center,
        "center concentration did not diffuse: {center_after} >= {center}"
    );
    assert!(
        adjacent_after > adjacent,
        "adjacent concentration did not increase: {adjacent_after} <= {adjacent}"
    );

    let summary_after = owner.apply(request(
        &session_id,
        "field-summary-after-step",
        json!({"type":"field_summary","field":"tracer"}),
    ));
    assert!(summary_after.ok, "{:?}", summary_after.error);
    assert_eq!(summary_after.revision, Some(2));
    assert_eq!(summary_after.tick, Some(DecimalTick(1)));
    let mass_after = summary_after.data.as_ref().unwrap()["total_mol"]
        .as_f64()
        .unwrap();
    assert!(mass_after.is_finite());
    assert!(
        (mass_after - mass_before).abs() <= mass_before * 1e-5,
        "mass changed: {mass_before} -> {mass_after}"
    );

    for (id, y, expected) in [
        ("light-top", 0.0032, 100.0),
        ("light-bottom", 0.0, 100.0 * (-10.0_f64 * 0.0032).exp()),
    ] {
        let light = owner.apply(request(
            &session_id,
            id,
            json!({"type":"field_sample","field":"light","positions_m":[[0.0016,y,0.0016]]}),
        ));
        assert!(light.ok, "{:?}", light.error);
        let data = light.data.as_ref().unwrap();
        let light_value = data["values"][0].as_f64().unwrap();
        assert_eq!(data["unit"], "W/m2");
        assert!(light_value.is_finite() && light_value > 0.0 && light_value <= 100.0);
        assert!((light_value - expected).abs() < 1e-10);
        assert_eq!(light.revision, Some(2));
        assert_eq!(light.tick, Some(DecimalTick(1)));
    }

    let invalid = owner.apply(request(
        &session_id,
        "field-sample-out-of-bounds",
        json!({"type":"field_sample","field":"tracer","positions_m":[[0.0033,0.0016,0.0016]]}),
    ));
    assert!(!invalid.ok);
    assert_eq!(invalid.error.as_ref().unwrap().code, "INVALID_ARGUMENT");
    assert_eq!(invalid.revision, Some(2));
    assert_eq!(invalid.tick, Some(DecimalTick(1)));

    let status = owner.apply(request(
        &session_id,
        "field-status-after-reads",
        json!({"type":"status"}),
    ));
    assert!(status.ok, "{:?}", status.error);
    assert_eq!(status.revision, Some(2));
    assert_eq!(status.tick, Some(DecimalTick(1)));
}
