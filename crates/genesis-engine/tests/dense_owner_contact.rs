use genesis_core::command::{Command, Request};
use genesis_engine::session::Owner;
use serde_json::{Value, json};

const POS: [[f64; 3]; 4] = [
    [1.0, 1.0, 1.0],
    [1.0, -1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
];
const MASSES: [f64; 4] = [1.0, 2.3, 0.7, 1.6];
const R: f64 = 5e-6;
const DT: f64 = 1e-6;
const ETA: f64 = 1e-3;

fn request(id: &str, label: &str, command: Value) -> Request<Command> {
    serde_json::from_value(json!({"schema_version":1,"request_id":label,"actor":"dense-contact-test","session_id":id,"command":command})).unwrap()
}

#[test]
#[ignore = "requires real CUDA; explicitly run production Owner contact acceptance"]
fn owner_dense_asymmetric_four_sphere_contact_conserves_momentum_and_bounds_residual() {
    let mut owner = Owner::new().expect("CUDA device required");
    let mut config: Value =
        serde_json::from_str(include_str!("../../../experiments/phase1-aquatic.json")).unwrap();
    config["world"]["gravity_m_s2"] = json!([0, 0, 0]);
    config["clock"]["tick_duration_ns"] = json!("1000");
    let created = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"create","actor":"dense-contact-test","command":{"type":"create_particle_motion","mode":"stokes_position_contacts","config":config}})).unwrap());
    assert!(created.ok, "{:?}", created.error);
    let id = created.session_id.unwrap();
    let mut handles = Vec::new();
    for i in 0..4 {
        let position = POS[i].map(|s| 0.0008 + s * (2.0 * R + 3e-9) / 8.0_f64.sqrt());
        let velocity = POS[i].map(|s| -0.005 * s);
        let spawned = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":format!("spawn-{i}"),"actor":"dense-contact-test","session_id":id,"expected_revision":i+1,"command":{"type":"particle_spawn","position_m":position,"velocity_m_s":velocity,"radius_m":R,"mass_kg":MASSES[i]*1e-12}})).unwrap());
        assert!(spawned.ok, "spawn {i}: {:?}", spawned.error);
        handles.push(
            spawned.data.unwrap()["entity_id"]
                .as_str()
                .unwrap()
                .to_owned(),
        );
    }
    let before = owner.apply(request(
        &id,
        "before",
        json!({"type":"particle_snapshot","limit":8}),
    ));
    assert!(before.ok, "{:?}", before.error);
    let stepped = owner.apply(serde_json::from_value(json!({"schema_version":1,"request_id":"step","actor":"dense-contact-test","session_id":id,"expected_revision":5,"command":{"type":"step","ticks":1}})).unwrap());
    assert!(stepped.ok, "{:?}", stepped.error);
    assert_eq!(stepped.tick.unwrap().0, 1);
    let after = owner.apply(request(
        &id,
        "after",
        json!({"type":"particle_snapshot","limit":8}),
    ));
    assert!(after.ok, "{:?}", after.error);
    let records = after.data.unwrap()["particles"].as_array().unwrap().clone();
    let get_vec = |r: &Value, key: &str| -> [f64; 3] {
        let a = r[key].as_array().unwrap();
        [
            a[0].as_f64().unwrap(),
            a[1].as_f64().unwrap(),
            a[2].as_f64().unwrap(),
        ]
    };
    let mut velocities = Vec::new();
    let mut predicted_positions = Vec::new();
    let mut predicted_velocities = Vec::new();
    let before_data = before.data.unwrap();
    for (i, id) in handles.into_iter().enumerate() {
        let r = records
            .iter()
            .find(|r| r["entity_id"].as_str() == Some(id.as_str()))
            .expect("snapshot record");
        velocities.push(get_vec(r, "velocity_m_s"));
        let s = before_data["particles"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["entity_id"].as_str() == Some(id.as_str()))
            .unwrap();
        let pos = get_vec(s, "position_m");
        let v = get_vec(s, "velocity_m_s");
        let tau = MASSES[i] * 1e-12 / (6.0 * std::f64::consts::PI * ETA * R);
        let decay = (-DT / tau).exp();
        predicted_positions.push(std::array::from_fn::<_, 3, _>(|k| {
            pos[k] + v[k] * tau * (1.0 - decay)
        }));
        predicted_velocities.push(v.map(|x| x * decay));
    }
    let mut momentum_before = [0.0; 3];
    let mut momentum_after = [0.0; 3];
    let mut energy_before = 0.0;
    let mut energy_after = 0.0;
    for i in 0..4 {
        for k in 0..3 {
            momentum_before[k] += MASSES[i] * 1e-12 * predicted_velocities[i][k];
            momentum_after[k] += MASSES[i] * 1e-12 * velocities[i][k];
        }
        energy_before +=
            0.5 * MASSES[i] * 1e-12 * predicted_velocities[i].iter().map(|x| x * x).sum::<f64>();
        energy_after += 0.5 * MASSES[i] * 1e-12 * velocities[i].iter().map(|x| x * x).sum::<f64>();
    }
    for k in 0..3 {
        assert!(
            (momentum_after[k] - momentum_before[k]).abs() < 1e-20,
            "momentum[{k}] before={} after={}",
            momentum_before[k],
            momentum_after[k]
        );
    }
    assert!(
        energy_after < 0.99 * energy_before,
        "energy before={energy_before} after={energy_after}"
    );
    let mut residual: f64 = 0.0;
    for i in 0..4 {
        for j in i + 1..4 {
            let d = std::array::from_fn::<_, 3, _>(|k| {
                predicted_positions[j][k] - predicted_positions[i][k]
            });
            let norm = d.iter().map(|x| x * x).sum::<f64>().sqrt();
            assert!(norm < 2.0 * R, "Stokes prediction must give six contacts");
            let normal_speed = (0..3)
                .map(|k| (velocities[j][k] - velocities[i][k]) * d[k] / norm)
                .sum::<f64>();
            residual = residual.max((-normal_speed).max(0.0));
        }
    }
    println!(
        "dense_owner_contact momentum_error={:?} energy_before={energy_before:.9e} energy_after={energy_after:.9e} closing_speed_residual={residual:.9e}",
        std::array::from_fn::<_, 3, _>(|k| momentum_after[k] - momentum_before[k])
    );
    assert!(residual < 2e-7, "closing normal speed residual={residual}");
}
