use genesis_core::command::Command;
use genesis_engine::session::Owner;
use serde_json::{Value, json};

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn tracer_region_reads_small_centered_aabb_and_rejects_unbounded_regions() {
    let mut owner = Owner::new().expect("CUDA device required");
    let config: Value =
        serde_json::from_str(include_str!("../../../experiments/phase1-aquatic.json")).unwrap();
    let created = owner.apply(
        serde_json::from_value(json!({
            "schema_version":1,"request_id":"region-create","actor":"test:field-region",
            "command":{"type":"create","config":config}
        }))
        .unwrap(),
    );
    assert!(created.ok, "{:?}", created.error);
    let id = created.session_id.unwrap();
    let query = |request_id, min_m, max_m| {
        serde_json::from_value(json!({
            "schema_version":1,"request_id":request_id,"session_id":id,
            "command":{"type":"field_region","field":"tracer","min_m":min_m,"max_m":max_m}
        }))
        .unwrap()
    };
    let region = owner.apply(query(
        "region-small",
        [0.0016, 0.0016, 0.0016],
        [0.0018, 0.0017, 0.0017],
    ));
    assert!(region.ok, "{:?}", region.error);
    let data = region.data.unwrap();
    assert_eq!(data["unit"], "mol/m3");
    assert_eq!(data["count"], 2);
    assert_eq!(data["truncated"], false);
    let voxels = data["voxels"].as_array().unwrap();
    assert_eq!(voxels.len(), 2);
    assert_eq!(voxels[0]["position_m"], json!([0.00165, 0.00165, 0.00165]));
    assert_eq!(voxels[1]["position_m"], json!([0.00175, 0.00165, 0.00165]));
    assert!(
        voxels[0]["concentration"].as_f64().unwrap() > voxels[1]["concentration"].as_f64().unwrap()
    );

    for (request_id, min_m, max_m, code) in [
        (
            "region-too-large",
            [0.0, 0.0, 0.0],
            [0.0032, 0.0032, 0.0032],
            "LIMIT_EXCEEDED",
        ),
        (
            "region-outside",
            [-0.0001, 0.0, 0.0],
            [0.0002, 0.0002, 0.0002],
            "INVALID_ARGUMENT",
        ),
    ] {
        let rejected = owner.apply(query(request_id, min_m, max_m));
        assert!(!rejected.ok);
        assert_eq!(rejected.error.unwrap().code, code);
    }
}

#[test]
fn field_region_is_typed_read_command_with_validated_bounds() {
    let parsed: Command = serde_json::from_value(json!({
        "type":"field_region","field":"tracer","min_m":[0.0,0.0,0.0],"max_m":[0.1,0.1,0.1]
    }))
    .unwrap();
    assert!(parsed.validate().is_ok());
    assert!(matches!(
        parsed.kind(),
        genesis_core::command::CommandKind::Read
    ));
}
