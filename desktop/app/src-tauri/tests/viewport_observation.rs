use genesis_desktop_lib::viewport_observation::decode_snapshot;
use serde_json::{json, Value};

fn fixture() -> Value {
    json!({"schema_version":1,"ok":true,"session_id":"s9","tick":"9007199254740999","revision":7,
        "data":{"unit":"m","world_extent_m":[0.0032,0.0032,0.0032],"count":1,"truncated":false,
            "selection_method":"all","particles":[{"entity_id":"4:2","position_m":[0.0008,0.0016,0.0024],
                "radius_m":0.000005,"velocity_m_s":[0,0,0],"mass_kg":1e-12}]}})
}

#[test]
fn exposes_versioned_3d_si_observation_with_exact_stamp() {
    let frame = decode_snapshot(fixture(), "s9", 7).expect("accepted committed observation");
    let v = serde_json::to_value(frame).unwrap();
    assert_eq!(v["version"], 1);
    assert_eq!(v["session_id"], "s9");
    assert_eq!(v["tick"], "9007199254740999");
    assert_eq!(v["revision"], "7");
    assert_eq!(v["bounds_m"]["min"], json!([0.0, 0.0, 0.0]));
    assert_eq!(v["bounds_m"]["max"], json!([0.0032, 0.0032, 0.0032]));
    assert_eq!(v["particles"][0]["entity_id"], "4:2");
    assert_eq!(
        v["particles"][0]["position_m"],
        json!([0.0008, 0.0016, 0.0024])
    );
    assert!(v["particles"][0].get("velocity_m_s").is_none());
}

#[test]
fn rejects_malformed_or_stale_observations_before_the_webview() {
    assert!(decode_snapshot(fixture(), "s8", 7).is_err());
    assert!(decode_snapshot(fixture(), "s9", 8).is_err());
    for (path, value) in [
        ("schema_version", json!(2)),
        ("ok", json!(false)),
        ("tick", json!("01")),
        ("data/unit", json!("cm")),
        ("data/count", json!(2)),
        ("data/truncated", json!(true)),
        ("data/world_extent_m", json!([0.0, 1.0, 1.0])),
        ("data/particles/0/radius_m", json!(-3.0)),
        ("data/particles/0/entity_id", json!("4:02")),
    ] {
        let mut actual = fixture();
        *actual.pointer_mut(&format!("/{path}")).unwrap() = value;
        assert!(decode_snapshot(actual, "s9", 7).is_err(), "accepted {path}");
    }
}
