use genesis_core::command::{Command, Request};
use genesis_engine::session::Owner;
use serde_json::{Value, json};

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn audited_tracer_transfer_conserves_amount_and_rejections_preserve_state() {
    let mut owner = Owner::new().unwrap();
    let config: Value =
        serde_json::from_str(include_str!("../../../experiments/phase1-aquatic.json")).unwrap();
    let created = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"create","actor":"field-transfer-test","command":{"type":"create","config":config}})).unwrap());
    assert!(created.ok, "{:?}", created.error);
    let session_id = created.session_id.unwrap();
    let at_center = [0.0016, 0.0016, 0.0016];
    let summary = |owner: &mut Owner| {
        owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"summary","session_id":session_id,"command":{"type":"field_summary","field":"tracer"}})).unwrap())
    };
    let baseline = summary(&mut owner).data.unwrap()["total_mol"]
        .as_f64()
        .unwrap();

    let add: Request<Command> = serde_json::from_value(json!({"schema_version":1,"request_id":"add","session_id":session_id,"expected_revision":1,"actor":"field-transfer-test","command":{"type":"field_transfer","field":"tracer","position_m":at_center,"amount_mol":1e-12,"reason":"test addition"}})).unwrap();
    let added = owner.apply(add);
    assert!(added.ok, "{:?}", added.error);
    assert_eq!(added.revision, Some(2));
    assert_eq!(added.data.as_ref().unwrap()["actual_mol"], 1e-12);
    let after_add = summary(&mut owner).data.unwrap()["total_mol"]
        .as_f64()
        .unwrap();
    assert!(
        (after_add - baseline - 1e-12).abs() <= 1e-24,
        "baseline={baseline} after_add={after_add}"
    );

    let remove: Request<Command> = serde_json::from_value(json!({"schema_version":1,"request_id":"remove","session_id":session_id,"expected_revision":2,"actor":"field-transfer-test","command":{"type":"field_transfer","field":"tracer","position_m":at_center,"amount_mol":-0.5e-12,"reason":"test removal"}})).unwrap();
    let removed = owner.apply(remove);
    assert!(removed.ok, "{:?}", removed.error);
    assert_eq!(removed.revision, Some(3));
    assert_eq!(removed.data.as_ref().unwrap()["actual_mol"], -0.5e-12);
    let after_remove = summary(&mut owner).data.unwrap()["total_mol"]
        .as_f64()
        .unwrap();
    assert!(
        (after_remove - baseline - 0.5e-12).abs() <= 1e-24,
        "baseline={baseline} after_remove={after_remove}"
    );

    let audit_before = owner.audit.len();
    let rejected = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"overdraw","session_id":session_id,"expected_revision":3,"actor":"field-transfer-test","command":{"type":"field_transfer","field":"tracer","position_m":at_center,"amount_mol":-10e-12,"reason":"overdraw attempt"}})).unwrap());
    assert!(!rejected.ok);
    assert_eq!(rejected.error.as_ref().unwrap().code, "INVALID_ARGUMENT");
    assert_eq!(rejected.revision, Some(3));
    assert_eq!(rejected.tick.unwrap().0, 0);
    let unchanged = summary(&mut owner).data.unwrap()["total_mol"]
        .as_f64()
        .unwrap();
    assert_eq!(unchanged, after_remove);
    assert_eq!(owner.audit.len(), audit_before);

    let stale = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"stale","session_id":session_id,"expected_revision":2,"actor":"field-transfer-test","command":{"type":"field_transfer","field":"tracer","position_m":at_center,"amount_mol":1e-12,"reason":"stale attempt"}})).unwrap());
    assert!(!stale.ok);
    assert_eq!(stale.error.as_ref().unwrap().code, "CONFLICT");
    assert_eq!(stale.revision, Some(3));
    assert_eq!(summary(&mut owner).data.unwrap()["total_mol"], after_remove);
    assert_eq!(owner.audit.len(), audit_before);

    let entry = owner.audit.last().unwrap();
    assert_eq!(entry["actor"], "field-transfer-test");
    assert_eq!(entry["command"]["reason"], "test removal");
    assert_eq!(entry["result"]["actual_mol"], -0.5e-12);
    assert_eq!(entry["revision"], 3);
}
