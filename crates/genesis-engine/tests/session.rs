use genesis_core::command::{Command, DecimalTick, Request};
use genesis_engine::session::Owner;
use serde_json::{Value, json};
#[test]
#[ignore = "real CUDA"]
fn session_lifecycle() {
    let mut o = Owner::new().unwrap();
    let cfg: Value =
        serde_json::from_str(include_str!("../../../experiments/phase1-aquatic.json")).unwrap();
    let mut cfg = cfg;
    cfg["clock"]["field_period_ticks"] = json!(3);
    let mut call = |cmd: Value, id: Option<&str>, rev: Option<u64>| {
        let q = json!({"schema_version":1,"request_id":"r","actor":"test","session_id":id,"expected_revision":rev,"command":cmd});
        serde_json::to_value(o.apply(serde_json::from_value(q).unwrap())).unwrap()
    };
    assert_eq!(
        call(json!({"type":"create","config":{}}), None, None)["ok"],
        false
    );
    let r = call(json!({"type":"create","config":cfg}), None, None);
    let id = r["session_id"].as_str().unwrap();
    assert_eq!(r["revision"], 1);
    let stepped = call(json!({"type":"step","ticks":10}), Some(id), Some(1));
    assert_eq!(stepped["tick"], "10");
    assert_eq!(stepped["data"]["field_period_ticks"], 3);
    assert_eq!(stepped["data"]["field_due_count"], 3);
    assert_eq!(stepped["data"]["field_due_this_call"], 3);
    assert_eq!(stepped["data"]["field_kernel_executed"], true);
    assert_eq!(
        call(json!({"type":"pause"}), Some(id), Some(1))["error"]["code"],
        "CONFLICT"
    );
    assert_eq!(
        call(json!({"type":"pause"}), Some(id), Some(2))["tick"],
        "10"
    );
    let paused = call(json!({"type":"pause"}), Some(id), Some(3));
    assert_eq!(paused["tick"], "10");
    let metrics = call(json!({"type":"metrics"}), Some(id), None);
    assert_eq!(metrics["data"]["field_due_count"], 3);
    assert_eq!(metrics["data"]["particle_arena"]["reserved_bytes"], 44);
    assert_eq!(metrics["data"]["active_particles"], 0);
    assert!(metrics["data"]["driver_free_bytes"].as_u64().unwrap() > 0);
    assert_eq!(metrics["data"]["field_kernel_executed"], true);
    let validated = call(json!({"type":"validate"}), Some(id), None);
    assert_eq!(validated["data"]["gpu_tick"], "10");
    assert_eq!(validated["data"]["field_due_count"], 3);
    assert_eq!(
        call(json!({"type":"list"}), None, None)["data"]["sessions"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(
        call(json!({"type":"close"}), Some(id), Some(4))["data"]["state"],
        "CLOSED"
    );
}

#[test]
#[ignore = "real CUDA"]
fn invalid_spawn_preserves_state_and_valid_spawn_advances_revision() {
    let mut o = Owner::new().unwrap();
    let cfg: Value =
        serde_json::from_str(include_str!("../../../experiments/phase1-aquatic.json")).unwrap();
    let create: Request<Command> =
        serde_json::from_value(json!({"schema_version":1,"request_id":"create","actor":"test","command":{"type":"create","config":cfg}})).unwrap();
    let created = o.apply(create);
    assert!(created.ok, "{:?}", created.error);
    let id = created.session_id.unwrap();
    let initial_metrics: Request<Command> = serde_json::from_value(json!({"schema_version":1,"request_id":"metrics-initial","actor":"test","session_id":id,"command":{"type":"metrics"}})).unwrap();
    let initial_metrics = o.apply(initial_metrics).data.unwrap();
    assert_eq!(
        initial_metrics["particle_arena"]["overlap_kernel_ms"],
        Value::Null
    );
    assert_eq!(
        initial_metrics["particle_arena"]["overlap_kernel_samples"],
        0
    );
    assert_eq!(initial_metrics["particle_arena"]["errors"]["failures"], 0);

    fn spawn(
        o: &mut Owner,
        id: &str,
        position: [f64; 3],
        velocity: [f64; 3],
        revision: u64,
    ) -> genesis_core::command::Response<Value> {
        let q: Request<Command> =
            serde_json::from_value(json!({"schema_version":1,"request_id":"spawn","actor":"test","session_id":id,"expected_revision":revision,"command":{"type":"particle_spawn","position_m":position,"velocity_m_s":velocity,"radius_m":5e-6,"mass_kg":1e-12}})).unwrap();
        o.apply(q)
    }

    for (position, velocity) in [
        ([0.0008; 3], [1e-100; 3]),
        ([0.0008; 3], [1e100; 3]),
        ([0.0; 3], [0.0; 3]),
    ] {
        let rejected = spawn(&mut o, &id, position, velocity, 1);
        assert!(!rejected.ok, "unexpected spawn acceptance");
        assert_eq!(rejected.error.as_ref().unwrap().code, "INVALID_ARGUMENT");
        assert_eq!(rejected.tick, Some(DecimalTick(0)));
        assert_eq!(rejected.revision, Some(1));
        let status: Request<Command> = serde_json::from_value(json!({"schema_version":1,"request_id":"status","actor":"test","session_id":id,"command":{"type":"status"}})).unwrap();
        let status = o.apply(status);
        assert_eq!(status.tick, Some(DecimalTick(0)));
        assert_eq!(status.revision, Some(1));
        assert!(status.ok);
        let metrics: Request<Command> = serde_json::from_value(json!({"schema_version":1,"request_id":"metrics","actor":"test","session_id":id,"command":{"type":"metrics"}})).unwrap();
        let metrics = o.apply(metrics);
        assert_eq!(metrics.data.unwrap()["active_particles"], 0);
    }

    let accepted = spawn(&mut o, &id, [0.0008; 3], [0.0; 3], 1);
    assert!(accepted.ok, "{:?}", accepted.error);
    assert_eq!(accepted.revision, Some(2));
    assert_eq!(accepted.tick, Some(DecimalTick(0)));
    let overlapping = spawn(&mut o, &id, [0.0008; 3], [0.0; 3], 2);
    assert!(!overlapping.ok);
    assert_eq!(overlapping.error.as_ref().unwrap().code, "INVALID_ARGUMENT");
    assert_eq!(overlapping.tick, Some(DecimalTick(0)));
    assert_eq!(overlapping.revision, Some(2));
    let disjoint = spawn(&mut o, &id, [0.0006; 3], [0.0; 3], 2);
    assert!(disjoint.ok, "{:?}", disjoint.error);
    assert_eq!(disjoint.revision, Some(3));
    let metrics: Request<Command> = serde_json::from_value(json!({"schema_version":1,"request_id":"metrics","actor":"test","session_id":id,"command":{"type":"metrics"}})).unwrap();
    let metrics = o.apply(metrics).data.unwrap();
    assert_eq!(metrics["active_particles"], 2);
    assert!(metrics["particle_arena"]["d2h_bytes"].as_u64().unwrap() >= 8); // position inspection plus overlap result words.
    assert!(
        metrics["particle_arena"]["overlap_kernel_samples"]
            .as_u64()
            .unwrap()
            >= 2
    );
    assert!(
        metrics["particle_arena"]["overlap_kernel_ms"]
            .as_f64()
            .is_some()
    );
    assert_eq!(metrics["particle_arena"]["errors"]["failures"], 0); // policy validation is not device failure.
}
