use genesis_core::{Config, SimError, SimTick};

#[test]
fn validates_supplied_versioned_aquatic_config() {
    let text = include_str!("../../../experiments/phase1-aquatic.json");
    let config = Config::from_json(text).unwrap();
    assert_eq!(config.schema_version, 1);
    assert_eq!(config.clock.tick_duration_ns, 1_000_000);
    assert_eq!(config.scales.length_m, 0.00001);
}

#[test]
fn contact_velocity_iteration_budget_defaults_and_accepts_bounds() {
    let text = include_str!("../../../experiments/phase1-aquatic.json");
    assert_eq!(
        Config::from_json(text)
            .unwrap()
            .contact_solver
            .velocity_iteration_budget,
        64
    );
    for budget in [1, 64, 128, 256] {
        let json = text.replace("\"biology_enabled\": false", &format!("\"biology_enabled\": false, \"contact_solver\": {{\"velocity_iteration_budget\": {budget}}}"));
        assert_eq!(
            Config::from_json(&json)
                .unwrap()
                .contact_solver
                .velocity_iteration_budget,
            budget
        );
    }
}

#[test]
fn contact_velocity_iteration_budget_rejects_invalid_values_and_fields() {
    let text = include_str!("../../../experiments/phase1-aquatic.json");
    for value in ["0", "257", "1.5", "\"64\"", "null"] {
        let json = text.replace("\"biology_enabled\": false", &format!("\"biology_enabled\": false, \"contact_solver\": {{\"velocity_iteration_budget\": {value}}}"));
        assert_eq!(
            Config::from_json(&json).unwrap_err().code(),
            "INVALID_ARGUMENT",
            "value {value}"
        );
    }
    let json = text.replace("\"biology_enabled\": false", "\"biology_enabled\": false, \"contact_solver\": {\"velocity_iteration_budget\": 64, \"other\": 1}");
    assert_eq!(
        Config::from_json(&json).unwrap_err().code(),
        "INVALID_ARGUMENT"
    );
}

#[test]
fn rejects_unknown_schema_and_missing_units() {
    let text = include_str!("../../../experiments/phase1-aquatic.json");
    let bad = text.replace("\"schema_version\": 1", "\"schema_version\": 2");
    assert_eq!(
        Config::from_json(&bad).unwrap_err().code(),
        "VERSION_MISMATCH"
    );
    let bad = text.replace("\"size_m\"", "\"size\"");
    assert_eq!(
        Config::from_json(&bad).unwrap_err().code(),
        "INVALID_ARGUMENT"
    );
}

#[test]
fn rejects_nonfinite_negative_and_overflowing_inputs() {
    let text = include_str!("../../../experiments/phase1-aquatic.json");
    for bad in [
        text.replace("293.15", "1e999"),
        text.replace("293.15", "-1"),
    ] {
        assert_eq!(
            Config::from_json(&bad).unwrap_err().code(),
            "INVALID_ARGUMENT"
        );
    }
    assert_eq!(
        SimTick(u64::MAX).checked_add(1),
        Err(SimError::LimitExceeded)
    );
}

#[test]
fn boundary_ids_and_ticks_are_decimal_strings_and_order_stable() {
    let id = genesis_core::EntityId(u64::MAX);
    assert_eq!(
        serde_json::to_string(&id).unwrap(),
        format!("\"{}\"", u64::MAX)
    );
    assert_eq!(
        serde_json::from_str::<genesis_core::EntityId>(&format!("\"{}\"", u64::MAX)).unwrap(),
        id
    );
    assert!(serde_json::from_str::<genesis_core::EntityId>("12").is_err());
    let mut events = [
        genesis_core::EventKey {
            tick: 3,
            phase: 1,
            entity_id: 9,
            sequence: 0,
        },
        genesis_core::EventKey {
            tick: 2,
            phase: 2,
            entity_id: 10,
            sequence: 0,
        },
    ];
    events.sort();
    assert_eq!(events[0].tick, 2);
    let log = genesis_core::LogRecord::new("CONFIG_VALIDATED", "info", "config accepted");
    assert_eq!(
        serde_json::to_value(log).unwrap()["code"],
        "CONFIG_VALIDATED"
    );
}
