use serde_json::Value;
use std::{fs, process::Command};

fn run(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_genesis"))
        .args(args)
        .output()
        .expect("run genesis CLI")
}

#[test]
fn rejects_invalid_config_before_starting_cuda() {
    let config = std::env::temp_dir().join(format!("genesis-invalid-{}.json", std::process::id()));
    fs::write(&config, r#"{"schema_version":1}"#).unwrap();
    let output = run(&[
        "run",
        "--config",
        config.to_str().unwrap(),
        "--ticks",
        "2",
        "--validate",
        "--json",
    ]);
    let _ = fs::remove_file(config);
    assert_eq!(
        output.status.code(),
        Some(65),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let body: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(body["ok"], false);
    assert_eq!(body["error"]["code"], "INVALID_ARGUMENT");
}

#[test]
#[ignore = "requires real CUDA; run explicitly for acceptance"]
fn runs_on_one_private_owner_and_pauses_without_advancing_clock() {
    let config = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../experiments/phase1-aquatic.json");
    let output = run(&[
        "run",
        "--config",
        config.to_str().unwrap(),
        "--ticks",
        "3",
        "--validate",
        "--json",
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let body: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(body["ok"], true);
    assert_eq!(body["tick"], "3");
    assert_eq!(body["data"]["committed_ticks"], "3");
    assert_eq!(body["data"]["state"], "PAUSED");
    assert_eq!(body["data"]["validation"]["gpu_tick"], "3");
}
