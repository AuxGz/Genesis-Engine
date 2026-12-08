use genesis_core::command::{Command, Request};
use genesis_engine::session::Owner;
use serde_json::{Value, json};

fn request(command: Value) -> Request<Command> {
    serde_json::from_value(json!({
        "schema_version": 1,
        "request_id": "seeded-session-test",
        "actor": "test",
        "command": command
    }))
    .unwrap()
}

#[test]
#[ignore = "requires real CUDA; run explicitly on target GPU"]
fn owner_creates_seeded_world_and_preserves_create_contract() {
    let mut owner = Owner::new().expect("CUDA Owner");
    let config: Value =
        serde_json::from_str(include_str!("../../../experiments/phase1-aquatic.json"))
            .expect("shipped config");

    let empty_create = owner.apply(request(json!({"type":"create","config":config})));
    assert!(empty_create.ok, "{:?}", empty_create.error);
    assert_eq!(empty_create.data.as_ref().unwrap()["state"], "READY");
    assert!(
        empty_create
            .data
            .as_ref()
            .unwrap()
            .get("active_particle_count")
            .is_none()
    );
    assert!(empty_create.data.as_ref().unwrap().get("seed").is_none());
    assert!(
        empty_create
            .data
            .as_ref()
            .unwrap()
            .get("generator_version")
            .is_none()
    );

    let invalid = owner.apply(request(json!({"type":"create_seeded","config":{}})));
    assert!(!invalid.ok);
    let list = owner.apply(request(json!({"type":"list"})));
    let sessions = list.data.as_ref().unwrap()["sessions"].as_array().unwrap();
    assert_eq!(sessions.len(), 1, "invalid create changed session list");

    let seeded_config: Value =
        serde_json::from_str(include_str!("../../../experiments/phase1-aquatic.json"))
            .expect("shipped config");
    let seeded = owner.apply(request(
        json!({"type":"create_seeded","config":seeded_config}),
    ));
    assert!(seeded.ok, "{:?}", seeded.error);
    let data = seeded.data.as_ref().unwrap();
    assert_eq!(data["active_particle_count"], 1000);
    assert_eq!(data["generator_version"], "seeded_centres_v1");
    assert_eq!(data["seed"], "42");

    let list = owner.apply(request(json!({"type":"list"})));
    assert_eq!(
        list.data.as_ref().unwrap()["sessions"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
}
