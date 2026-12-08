use genesis_engine::session::Owner;
use serde_json::{Value, json};

const N: usize = 12;
const RADIUS: f64 = 5e-6;
const DT: f64 = 1e-6;
const VISCOSITY: f64 = 1e-3;

fn request(id: &str, request_id: &str, expected_revision: u64, command: Value) -> Value {
    json!({"schema_version":1,"request_id":request_id,"actor":"dense-contact-regression","session_id":id,"expected_revision":expected_revision,"command":command})
}

fn read_request(id: &str, request_id: &str, command: Value) -> Value {
    json!({"schema_version":1,"request_id":request_id,"actor":"dense-contact-regression","session_id":id,"command":command})
}

fn vec3(record: &Value, key: &str) -> [f64; 3] {
    let v = record[key].as_array().expect("vector");
    [
        v[0].as_f64().unwrap(),
        v[1].as_f64().unwrap(),
        v[2].as_f64().unwrap(),
    ]
}

fn inspect(owner: &mut Owner, id: &str, prefix: &str, handles: &[String]) -> Vec<Value> {
    handles
        .iter()
        .enumerate()
        .map(|(i, handle)| {
            let response = owner.apply(
                serde_json::from_value(read_request(
                    id,
                    &format!("{prefix}-{i}"),
                    json!({"type":"particle_inspect","entity_id":handle}),
                ))
                .unwrap(),
            );
            assert!(response.ok, "{prefix}-{i}: {:?}", response.error);
            response.data.unwrap()
        })
        .collect()
}

fn mass(i: usize) -> f64 {
    [0.55, 1.8, 0.9, 2.4, 0.7, 1.35][i % 6] * 1e-12
}

#[test]
#[ignore = "requires real CUDA; explicitly run dense production Owner contact acceptance"]
fn owner_step_solves_heterogeneous_dense_cluster_against_independent_oracles() {
    let mut owner = Owner::new().expect("CUDA device required");
    let mut config: Value =
        serde_json::from_str(include_str!("../../../experiments/phase1-aquatic.json")).unwrap();
    config["world"]["gravity_m_s2"] = json!([0, 0, 0]);
    config["clock"]["tick_duration_ns"] = json!("1000");
    config["contact_solver"]["velocity_iteration_budget"] = json!(160);
    let created = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"create","actor":"dense-contact-regression","command":{"type":"create_particle_motion","mode":"stokes_position_contacts","config":config}})).unwrap());
    assert!(created.ok, "create: {:?}", created.error);
    let id = created.session_id.unwrap();
    let mut handles = Vec::with_capacity(N);
    for i in 0..N {
        // Mixed masses on a 3-D lattice. Initial clearance is 1 nm between nearest
        // neighbors, less than their inward displacement at the solver boundary.
        let x = i % 3;
        let y = (i / 3) % 2;
        let z = i / 6;
        let radius = RADIUS;
        let spacing = 2.0 * RADIUS + 1e-9;
        let position = [
            0.0007 + x as f64 * spacing,
            0.0007 + y as f64 * spacing,
            0.0007 + z as f64 * spacing,
        ];
        let center = [1.0, 0.5, 0.5];
        let direction = [
            x as f64 - center[0],
            y as f64 - center[1],
            z as f64 - center[2],
        ];
        let velocity = direction.map(|v| -0.003 * v);
        let response = owner.apply(serde_json::from_value(request(
            &id,
            &format!("spawn-{i}"),
            (i + 1) as u64,
            json!({"type":"particle_spawn","position_m":position,"velocity_m_s":velocity,"radius_m":radius,"mass_kg":mass(i)}),
        )).unwrap());
        assert!(response.ok, "spawn {i}: {:?}", response.error);
        handles.push(
            response.data.unwrap()["entity_id"]
                .as_str()
                .unwrap()
                .to_owned(),
        );
    }
    let before = inspect(&mut owner, &id, "before", &handles);
    assert_eq!(before.len(), N);
    let step = owner.apply(
        serde_json::from_value(request(
            &id,
            "step",
            (N + 1) as u64,
            json!({"type":"step","ticks":1}),
        ))
        .unwrap(),
    );
    assert!(
        step.ok,
        "one production Owner::apply Step must converge: {:?}",
        step.error
    );
    assert_eq!(step.tick.unwrap().0, 1);
    let after = inspect(&mut owner, &id, "after", &handles);

    let mut energy_before = 0.0;
    let mut energy_after = 0.0;
    let mut residual: f64 = 0.0;
    let mut max_penetration: f64 = 0.0;
    let mut checked_contacts = 0;
    for i in 0..N {
        let old = before
            .iter()
            .find(|r| r["entity_id"] == handles[i])
            .unwrap();
        let new = after.iter().find(|r| r["entity_id"] == handles[i]).unwrap();
        let p = vec3(old, "position_m");
        let v = vec3(old, "velocity_m_s");
        let v_out = vec3(new, "velocity_m_s");
        let particle_radius = old["radius_m"].as_f64().unwrap();
        let tau = mass(i) / (6.0 * std::f64::consts::PI * VISCOSITY * particle_radius);
        let decay = (-DT / tau).exp();
        // Independent free-Stokes prediction defines pre-contact velocity and
        // position at collision solver boundary (zero gravity, exact exponential drag).
        let predicted_v = v.map(|q| q * decay);
        let predicted_p = std::array::from_fn::<_, 3, _>(|k| p[k] + v[k] * tau * (1.0 - decay));
        energy_before += 0.5 * mass(i) * predicted_v.iter().map(|q| q * q).sum::<f64>();
        energy_after += 0.5 * mass(i) * v_out.iter().map(|q| q * q).sum::<f64>();
        for (j, other_handle) in handles.iter().enumerate().skip(i + 1) {
            let other_old = before
                .iter()
                .find(|r| r["entity_id"].as_str() == Some(other_handle.as_str()))
                .unwrap();
            let other_new = after
                .iter()
                .find(|r| r["entity_id"].as_str() == Some(other_handle.as_str()))
                .unwrap();
            let other_pos = vec3(other_old, "position_m");
            let other_v = vec3(other_old, "velocity_m_s");
            let other_radius = other_old["radius_m"].as_f64().unwrap();
            let other_tau = mass(j) / (6.0 * std::f64::consts::PI * VISCOSITY * other_radius);
            let other_decay = (-DT / other_tau).exp();

            let other_pred_pos = std::array::from_fn::<_, 3, _>(|k| {
                other_pos[k] + other_v[k] * other_tau * (1.0 - other_decay)
            });
            let delta = std::array::from_fn::<_, 3, _>(|k| other_pred_pos[k] - predicted_p[k]);
            let distance = delta.iter().map(|q| q * q).sum::<f64>().sqrt();
            let radii = old["radius_m"].as_f64().unwrap() + other_old["radius_m"].as_f64().unwrap();
            let output_a = vec3(new, "position_m");
            let output_b = vec3(other_new, "position_m");
            let distance_out = (0..3)
                .map(|k| (output_a[k] - output_b[k]).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(distance_out.is_finite());
            max_penetration = max_penetration.max(radii - distance_out);
            if distance <= radii * 1.00001 {
                checked_contacts += 1;
                let other_out = vec3(other_new, "velocity_m_s");
                let normal_speed = (0..3)
                    .map(|k| (other_out[k] - v_out[k]) * delta[k] / distance)
                    .sum::<f64>();
                residual = residual.max((-normal_speed).max(0.0));
            }
        }
    }
    println!(
        "dense_contact particles={N} contacts={checked_contacts} closing_speed_residual={residual:.9e} max_penetration_m={max_penetration:.9e} energy_before={energy_before:.9e} energy_after={energy_after:.9e}"
    );
    assert!(
        checked_contacts >= 12,
        "fixture must exercise dense clustered contacts: {checked_contacts}"
    );
    assert!(residual < 2e-7, "closing normal speed residual={residual}");
    assert!(
        max_penetration <= 0.01 * RADIUS,
        "penetration exceeds A09: {max_penetration} m"
    );
    assert!(
        energy_after <= energy_before * (1.0 + 1e-10),
        "contact response increased kinetic energy: before={energy_before} after={energy_after}"
    );
}

#[test]
#[ignore = "requires real CUDA; explicitly run rejected-step no-commit acceptance"]
fn nonconverged_dense_owner_step_does_not_commit_particle_state() {
    const COUNT: usize = 32;
    let mut owner = Owner::new().expect("CUDA device required");
    let mut config: Value =
        serde_json::from_str(include_str!("../../../experiments/phase1-aquatic.json")).unwrap();
    config["clock"]["tick_duration_ns"] = json!("10000");
    config["world"]["gravity_m_s2"] = json!([0, 0, 0]);
    let created = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"create-no-commit","actor":"dense-contact-regression","command":{"type":"create_particle_motion","mode":"stokes_position_contacts","config":config}})).unwrap());
    assert!(created.ok, "create: {:?}", created.error);
    let id = created.session_id.unwrap();
    for i in 0..COUNT {
        let position = [0.00002 + i as f64 * 0.000010001, 0.0008, 0.0008];
        let velocity = [0.004 - i as f64 * (0.008 / (COUNT - 1) as f64), 0.0, 0.0];
        let response = owner.apply(serde_json::from_value(request(&id, &format!("rollback-spawn-{i}"), (i + 1) as u64, json!({"type":"particle_spawn","position_m":position,"velocity_m_s":velocity,"radius_m":RADIUS,"mass_kg":mass(i)}))).unwrap());
        assert!(response.ok, "spawn {i}: {:?}", response.error);
    }
    let read = |owner: &mut Owner, name: &str, command: Value| {
        let response =
            owner.apply(serde_json::from_value(read_request(&id, name, command)).unwrap());
        assert!(response.ok, "{name}: {:?}", response.error);
        response.data.unwrap()
    };
    let particles_command = json!({"type":"particle_snapshot","limit":COUNT});
    let before = read(&mut owner, "rollback-before", particles_command.clone());
    let field_command = json!({"type":"field_summary","field":"tracer"});
    let field_before = read(&mut owner, "rollback-field-before", field_command.clone());
    let rejected = owner.apply(
        serde_json::from_value(request(
            &id,
            "nonconverged-step",
            (COUNT + 1) as u64,
            json!({"type":"step","ticks":1}),
        ))
        .unwrap(),
    );
    assert!(!rejected.ok, "fixture must hit velocity nonconvergence");
    assert_eq!(rejected.error.as_ref().unwrap().code, "GPU_ERROR");
    assert!(
        rejected
            .error
            .unwrap()
            .message
            .contains("multi-contact velocity did not converge")
    );
    assert_eq!(rejected.tick.unwrap().0, 0);
    let after = read(&mut owner, "rollback-after", particles_command);
    assert_eq!(
        after["particles"], before["particles"],
        "rejected Step changed committed particle records"
    );
    let field_after = read(&mut owner, "rollback-field-after", field_command);
    for key in [
        "total_mol",
        "min",
        "max",
        "mean",
        "negative_count",
        "nonfinite_count",
        "voxel_count",
    ] {
        assert_eq!(
            field_after[key], field_before[key],
            "rejected Step changed tracer {key}"
        );
    }
    assert_eq!(
        read(&mut owner, "rollback-validate", json!({"type":"validate"}))["gpu_tick"],
        "0"
    );
}
