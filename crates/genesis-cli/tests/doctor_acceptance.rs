use std::process::Command;

#[test]
fn doctor_json_reports_real_gpu_smoke_truthfully() {
    let output = Command::new(env!("CARGO_BIN_EXE_genesis"))
        .args(["doctor", "--json"])
        .output()
        .expect("launch genesis doctor");
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap_or_else(|e| {
        panic!(
            "doctor did not emit valid JSON: {e}; stderr={}",
            String::from_utf8_lossy(&output.stderr)
        )
    });
    assert_eq!(report["schema_version"], 1);
    assert!(report["cuda_driver_library_found"].is_boolean());
    assert!(report["nvrtc_found"].is_boolean());
    assert!(report["smoke_passed"].is_boolean());
    assert!(report["diagnostics"].is_array());
    assert!(report["blockers"].is_array());
    let passed = report["smoke_passed"].as_bool().unwrap();
    let count = report["cuda_device_count"].as_i64().unwrap_or(0);
    if passed {
        assert!(
            output.status.success(),
            "successful smoke must return success"
        );
        assert!(report["cuda_driver_library_found"].as_bool().unwrap());
        assert!(
            count > 0,
            "smoke cannot pass without discovered CUDA device"
        );
        assert_eq!(report["smoke_runs"], 2);
        assert!(
            report["device_name"]
                .as_str()
                .is_some_and(|s| !s.is_empty())
        );
        assert!(
            report["device_uuid"]
                .as_str()
                .is_some_and(|s| !s.is_empty())
        );
    } else {
        assert!(
            !output.status.success(),
            "failed/absent GPU must return nonzero"
        );
        assert_eq!(report["smoke_runs"], 0);
        assert!(!report["blockers"].as_array().unwrap().is_empty());
    }
}
