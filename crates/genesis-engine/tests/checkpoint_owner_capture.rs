use genesis_core::checkpoint_container;
use genesis_engine::{checkpoint_entities, session::Owner};
use serde_json::{Value, json};

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn captures_committed_session_with_entities_fields_and_audit() {
    let mut owner = Owner::new().unwrap();
    let mut config: Value =
        serde_json::from_str(include_str!("../../../experiments/phase1-aquatic.json")).unwrap();
    config["world"]["gravity_m_s2"] = json!([0, 0, 0]);
    let created = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"checkpoint-create","actor":"test","command":{"type":"create_particle_motion","mode":"gravity_reflection","config":config}})).unwrap());
    assert!(created.ok, "{:?}", created.error);
    let id = created.session_id.unwrap();
    let spawn = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"checkpoint-spawn","actor":"test","session_id":id,"expected_revision":1,"command":{"type":"particle_spawn","position_m":[0.0007,0.0008,0.0008],"velocity_m_s":[0.01,0,0],"radius_m":5e-6,"mass_kg":1e-12}})).unwrap());
    assert!(spawn.ok, "{:?}", spawn.error);
    let mut render = owner.allocate_local_render_target(2).unwrap();
    let stream = render.context().default_stream();
    let initial_frame = owner
        .pack_committed_render_frame(&id, 2, &mut render)
        .unwrap();
    assert_eq!(
        (
            initial_frame.tick,
            initial_frame.revision,
            initial_frame.active_particles
        ),
        (0, 2, 1)
    );
    let initial_geometry = stream.clone_dtoh(&render).unwrap();
    let step = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"checkpoint-step","actor":"test","session_id":id,"expected_revision":2,"command":{"type":"step","ticks":2}})).unwrap());
    assert!(step.ok, "{:?}", step.error);
    assert!(
        owner
            .pack_committed_render_frame(&id, 2, &mut render)
            .is_err()
    );
    assert_eq!(stream.clone_dtoh(&render).unwrap(), initial_geometry);
    let stepped_frame = owner
        .pack_committed_render_frame(&id, 3, &mut render)
        .unwrap();
    assert_eq!((stepped_frame.tick, stepped_frame.revision), (2, 3));
    let stepped_geometry = stream.clone_dtoh(&render).unwrap();
    assert!(stepped_geometry[0] > initial_geometry[0]);
    assert_eq!(stepped_geometry[1..], initial_geometry[1..]);
    let bytes = owner.capture_checkpoint(&id).unwrap();
    let (manifest_bytes, payload) = checkpoint_container::verify(&bytes, 16 * 1024 * 1024).unwrap();
    let manifest: genesis_core::checkpoint_manifest::CheckpointManifest =
        serde_json::from_slice(manifest_bytes).unwrap();
    assert_eq!(manifest.tick, "2");
    assert_eq!(manifest.counts.entities, 1);
    assert_eq!(manifest.config, config);
    let section = |name: &str| {
        let s = manifest.sections.iter().find(|s| s.name == name).unwrap();
        &payload[s.offset as usize..(s.offset + s.length) as usize]
    };
    assert_eq!(
        u64::from_le_bytes(section("fields")[..8].try_into().unwrap()),
        2
    );
    let records = checkpoint_entities::decode(section("entities")).unwrap();
    let entity = format!(
        "{}:{}",
        records[0].handle.slot, records[0].handle.generation
    );
    assert_eq!(entity, spawn.data.unwrap()["entity_id"].as_str().unwrap());
    let audit: Value = serde_json::from_slice(section("interventions")).unwrap();
    assert_eq!(audit, json!(owner.audit));
    let mut altered: Value = serde_json::from_slice(manifest_bytes).unwrap();
    altered["config"]["fields"]["temperature_k"] = json!(301.0);
    let altered = checkpoint_container::encode(
        &serde_json::to_vec(&altered).unwrap(),
        payload,
        16 * 1024 * 1024,
    )
    .unwrap();
    assert!(owner.restore_checkpoint_from_bytes(&altered).is_err());
    let mut corrupt = bytes.clone();
    *corrupt.last_mut().unwrap() ^= 1;
    assert!(checkpoint_container::verify(&corrupt, 16 * 1024 * 1024).is_err());
    assert!(owner.restore_checkpoint_from_bytes(&corrupt).is_err());
    let next = |owner: &mut Owner, id: &str| {
        let stepped = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"continued","actor":"test","session_id":id,"expected_revision":3,"command":{"type":"step","ticks":2}})).unwrap());
        assert!(stepped.ok, "{:?}", stepped.error);
        owner.capture_checkpoint(id).unwrap()
    };
    let uninterrupted = next(&mut owner, &id);
    let closed = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"close","actor":"test","session_id":id,"expected_revision":4,"command":{"type":"close"}})).unwrap());
    assert!(closed.ok, "{:?}", closed.error);
    assert!(
        owner
            .pack_committed_render_frame(&id, 4, &mut render)
            .is_err()
    );
    let restored = owner.restore_checkpoint_from_bytes(&bytes).unwrap();
    assert_eq!(
        restored, "s2",
        "invalid checkpoint must not consume a session ID"
    );
    assert_eq!(owner.capture_checkpoint(&restored).unwrap(), bytes);
    assert_eq!(
        owner
            .pack_committed_render_frame(&restored, 3, &mut render)
            .unwrap(),
        stepped_frame
    );
    assert_eq!(stream.clone_dtoh(&render).unwrap(), stepped_geometry);
    let resumed = next(&mut owner, &restored);
    let extract = |bytes: &[u8], name: &str| -> Vec<u8> {
        let (manifest, payload) = checkpoint_container::verify(bytes, 16 * 1024 * 1024).unwrap();
        let m: genesis_core::checkpoint_manifest::CheckpointManifest =
            serde_json::from_slice(manifest).unwrap();
        assert_eq!(m.tick, "4");
        let s = m.sections.iter().find(|s| s.name == name).unwrap();
        payload[s.offset as usize..(s.offset + s.length) as usize].to_vec()
    };
    for name in ["entities", "fields", "event_state"] {
        assert_eq!(
            extract(&uninterrupted, name),
            extract(&resumed, name),
            "continued {name}"
        );
    }
}
