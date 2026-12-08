use serde::{Deserialize, Serialize};
use std::{net::SocketAddrV4, os::windows::process::CommandExt, path::PathBuf, process::Command};

#[derive(Debug, Deserialize)]
struct SessionEnvelope {
    ok: bool,
    data: Option<SessionPage>,
}

#[derive(Debug, Deserialize)]
struct SessionPage {
    sessions: Vec<SessionStatus>,
}

#[derive(Debug, Deserialize, Serialize)]
struct SessionStatus {
    session_id: String,
    state: String,
    tick: String,
    #[serde(serialize_with = "revision_as_string")]
    revision: u64,
}

fn revision_as_string<S: serde::Serializer>(value: &u64, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_str(value)
}

fn read_local_sessions() -> Result<Vec<SessionStatus>, String> {
    let cli = std::env::var_os("GENESIS_CLI_PATH")
        .map(PathBuf::from)
        .filter(|p| {
            p.is_absolute()
                && p.is_file()
                && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("exe"))
        })
        .ok_or("GENESIS_CLI_PATH must be an absolute executable path")?;
    let address =
        std::env::var("GENESIS_DAEMON_ADDR").map_err(|_| "GENESIS_DAEMON_ADDR is required")?;
    let address: SocketAddrV4 = address
        .parse()
        .map_err(|_| "GENESIS_DAEMON_ADDR must be a loopback socket address")?;
    if *address.ip() != std::net::Ipv4Addr::LOCALHOST || address.port() == 0 {
        return Err("GENESIS_DAEMON_ADDR must be 127.0.0.1 with a nonzero port".into());
    }
    let output = Command::new(cli)
        .creation_flags(0x08000000)
        .args([
            "session",
            "list",
            "--connect",
            &address.to_string(),
            "--limit",
            "16",
            "--json",
        ])
        .output()
        .map_err(|_| "Could not read local session status".to_string())?;
    if !output.status.success() {
        return Err("Local session status request failed".into());
    }
    if output.stdout.len() > 65_536 {
        return Err("Local session status response exceeded its limit".into());
    }
    let parsed: SessionEnvelope = serde_json::from_slice(&output.stdout)
        .map_err(|_| "Local session status response was invalid".to_string())?;
    Ok(parsed
        .data
        .filter(|_| parsed.ok)
        .ok_or("Local session status request failed")?
        .sessions)
}

#[tauri::command]
async fn read_sessions() -> Result<Vec<SessionStatus>, String> {
    tauri::async_runtime::spawn_blocking(read_local_sessions)
        .await
        .map_err(|_| "Local session status task failed".to_string())?
}

fn step_local_session(session_id: String, expected_revision: u64) -> Result<(), String> {
    if session_id.is_empty()
        || session_id.len() > 128
        || !session_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err("Invalid session ID".into());
    }
    if expected_revision == 0 {
        return Err("Invalid session revision".into());
    }
    let cli = std::env::var_os("GENESIS_CLI_PATH")
        .map(PathBuf::from)
        .filter(|p| {
            p.is_absolute()
                && p.is_file()
                && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("exe"))
        })
        .ok_or("GENESIS_CLI_PATH must be an absolute executable path")?;
    let address: SocketAddrV4 = std::env::var("GENESIS_DAEMON_ADDR")
        .map_err(|_| "GENESIS_DAEMON_ADDR is required")?
        .parse()
        .map_err(|_| "GENESIS_DAEMON_ADDR must be a loopback socket address")?;
    if *address.ip() != std::net::Ipv4Addr::LOCALHOST || address.port() == 0 {
        return Err("GENESIS_DAEMON_ADDR must be 127.0.0.1 with a nonzero port".into());
    }
    let revision = expected_revision.to_string();
    let connect = address.to_string();
    let output = Command::new(cli)
        .creation_flags(0x08000000)
        .args([
            "session",
            "step",
            "--id",
            &session_id,
            "--revision",
            &revision,
            "--ticks",
            "1",
            "--connect",
            &connect,
            "--json",
        ])
        .output()
        .map_err(|_| "Could not step local session".to_string())?;
    if !output.status.success() || output.stdout.len() > 65_536 {
        return Err("Local session step failed".into());
    }
    let result: serde_json::Value = serde_json::from_slice(&output.stdout)
        .map_err(|_| "Local session step response was invalid".to_string())?;
    if result.get("ok").and_then(|v| v.as_bool()) != Some(true) {
        return Err("Local session step was rejected".into());
    }
    Ok(())
}

#[tauri::command]
async fn step_session(session_id: String, expected_revision: String) -> Result<(), String> {
    let revision: u64 = expected_revision
        .parse()
        .map_err(|_| "Invalid session revision")?;
    if revision.to_string() != expected_revision || revision == 0 {
        return Err("Invalid session revision".into());
    }
    tauri::async_runtime::spawn_blocking(move || step_local_session(session_id, revision))
        .await
        .map_err(|_| "Local session step task failed".to_string())?
}

fn pause_local_session(session_id: String, expected_revision: u64) -> Result<(), String> {
    if session_id.is_empty()
        || session_id.len() > 128
        || !session_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err("Invalid session ID".into());
    }
    if expected_revision == 0 {
        return Err("Invalid session revision".into());
    }
    let cli = std::env::var_os("GENESIS_CLI_PATH")
        .map(PathBuf::from)
        .filter(|p| {
            p.is_absolute()
                && p.is_file()
                && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("exe"))
        })
        .ok_or("GENESIS_CLI_PATH must be an absolute executable path")?;
    let address: SocketAddrV4 = std::env::var("GENESIS_DAEMON_ADDR")
        .map_err(|_| "GENESIS_DAEMON_ADDR is required")?
        .parse()
        .map_err(|_| "GENESIS_DAEMON_ADDR must be a loopback socket address")?;
    if *address.ip() != std::net::Ipv4Addr::LOCALHOST || address.port() == 0 {
        return Err("GENESIS_DAEMON_ADDR must be 127.0.0.1 with a nonzero port".into());
    }
    let revision = expected_revision.to_string();
    let connect = address.to_string();
    let output = Command::new(cli)
        .creation_flags(0x08000000)
        .args([
            "session",
            "pause",
            "--id",
            &session_id,
            "--revision",
            &revision,
            "--connect",
            &connect,
            "--json",
        ])
        .output()
        .map_err(|_| "Could not pause local session".to_string())?;
    if !output.status.success() || output.stdout.len() > 65_536 {
        return Err("Local session pause failed".into());
    }
    let result: serde_json::Value = serde_json::from_slice(&output.stdout)
        .map_err(|_| "Local session pause response was invalid".to_string())?;
    if result.get("ok").and_then(|v| v.as_bool()) != Some(true) {
        return Err("Local session pause was rejected".into());
    }
    Ok(())
}

#[tauri::command]
async fn pause_session(session_id: String, expected_revision: String) -> Result<(), String> {
    let revision: u64 = expected_revision
        .parse()
        .map_err(|_| "Invalid session revision")?;
    if revision.to_string() != expected_revision || revision == 0 {
        return Err("Invalid session revision".into());
    }
    tauri::async_runtime::spawn_blocking(move || pause_local_session(session_id, revision))
        .await
        .map_err(|_| "Local session pause task failed".to_string())?
}

fn checkpoint_local(args: Vec<String>) -> Result<serde_json::Value, String> {
    let cli = std::env::var_os("GENESIS_CLI_PATH")
        .map(PathBuf::from)
        .filter(|p| {
            p.is_absolute()
                && p.is_file()
                && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("exe"))
        })
        .ok_or("GENESIS_CLI_PATH must be an absolute executable path")?;
    let address: SocketAddrV4 = std::env::var("GENESIS_DAEMON_ADDR")
        .map_err(|_| "GENESIS_DAEMON_ADDR is required")?
        .parse()
        .map_err(|_| "GENESIS_DAEMON_ADDR must be a loopback socket address")?;
    if *address.ip() != std::net::Ipv4Addr::LOCALHOST || address.port() == 0 {
        return Err("GENESIS_DAEMON_ADDR must be 127.0.0.1 with a nonzero port".into());
    }
    let connect = address.to_string();
    let output = Command::new(cli)
        .creation_flags(0x08000000)
        .args(args)
        .args(["--connect", &connect, "--json"])
        .output()
        .map_err(|_| "Could not run local checkpoint command".to_string())?;
    if !output.status.success() || output.stdout.len() > 65_536 {
        return Err("Local checkpoint command failed".into());
    }
    let result: serde_json::Value = serde_json::from_slice(&output.stdout)
        .map_err(|_| "Local checkpoint response was invalid".to_string())?;
    if result.get("ok").and_then(|v| v.as_bool()) != Some(true) {
        return Err("Local checkpoint command was rejected".into());
    }
    Ok(result)
}

fn valid_checkpoint_name(name: &str) -> bool {
    let b = name.as_bytes();
    if b.is_empty()
        || b.len() > 128
        || (!b[0].is_ascii_alphanumeric() && !matches!(b[0], b'_' | b'-'))
        || !b.last().is_some_and(u8::is_ascii_alphanumeric)
        || !b
            .iter()
            .all(|c| c.is_ascii_alphanumeric() || matches!(*c, b'_' | b'-' | b'.'))
    {
        return false;
    }
    let base = name
        .split('.')
        .next()
        .unwrap_or_default()
        .to_ascii_uppercase();
    !matches!(base.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        && !["COM", "LPT"].iter().any(|p| {
            base.strip_prefix(p)
                .is_some_and(|s| s.len() == 1 && matches!(s.as_bytes()[0], b'1'..=b'9'))
        })
}

#[tauri::command]
async fn save_checkpoint(
    session_id: String,
    expected_revision: String,
    name: String,
) -> Result<(), String> {
    if !valid_checkpoint_name(&name) {
        return Err("Invalid checkpoint name".into());
    }
    if session_id.is_empty()
        || session_id.len() > 128
        || !session_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err("Invalid session ID".into());
    }
    let revision: u64 = expected_revision
        .parse()
        .map_err(|_| "Invalid session revision")?;
    if revision == 0 || revision.to_string() != expected_revision {
        return Err("Invalid session revision".into());
    }
    tauri::async_runtime::spawn_blocking(move || {
        checkpoint_local(vec![
            "checkpoint".into(),
            "save".into(),
            "--id".into(),
            session_id,
            "--revision".into(),
            expected_revision,
            "--name".into(),
            name,
        ])
        .map(|_| ())
    })
    .await
    .map_err(|_| "Local checkpoint task failed".to_string())?
}

#[tauri::command]
async fn restore_checkpoint(name: String) -> Result<SessionStatus, String> {
    if !valid_checkpoint_name(&name) {
        return Err("Invalid checkpoint name".into());
    }
    tauri::async_runtime::spawn_blocking(move || {
        let r = checkpoint_local(vec!["checkpoint".into(), "restore".into(), "--checkpoint".into(), name])?;
        serde_json::from_value(serde_json::json!({"session_id":r["session_id"],"tick":r["tick"],"revision":r["revision"],"state":r["data"]["state"]})).map_err(|_| "Local restore response was incomplete".into())
    }).await.map_err(|_| "Local checkpoint task failed".to_string())?
}

#[derive(serde::Deserialize, serde::Serialize)]
struct SessionJobStatus {
    job_id: String,
    session_id: String,
    state: String,
    target_ticks: u64,
    confirmed_ticks: u64,
}

fn job_local(args: Vec<String>) -> Result<SessionJobStatus, String> {
    let response = checkpoint_local(args)?;
    let job: SessionJobStatus = serde_json::from_value(response["data"].clone())
        .map_err(|_| "Local job response was incomplete")?;
    if job.confirmed_ticks > job.target_ticks
        || !matches!(
            job.state.as_str(),
            "RUNNING" | "CANCEL_REQUESTED" | "CANCELLED" | "SUCCEEDED" | "FAILED"
        )
    {
        return Err("Local job response was inconsistent".into());
    }
    Ok(job)
}

#[tauri::command]
async fn start_session_job(
    session_id: String,
    expected_revision: String,
    ticks: String,
) -> Result<SessionJobStatus, String> {
    if session_id.is_empty()
        || session_id.len() > 128
        || !session_id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err("Invalid session ID".into());
    }
    let revision: u64 = expected_revision
        .parse()
        .map_err(|_| "Invalid session revision")?;
    let count: u64 = ticks.parse().map_err(|_| "Invalid job ticks")?;
    if revision == 0
        || revision.to_string() != expected_revision
        || !(1..=1_000_000).contains(&count)
        || count.to_string() != ticks
    {
        return Err("Invalid job request".into());
    }
    tauri::async_runtime::spawn_blocking(move || {
        job_local(vec![
            "session".into(),
            "job-start".into(),
            "--id".into(),
            session_id,
            "--revision".into(),
            expected_revision,
            "--ticks".into(),
            ticks,
        ])
    })
    .await
    .map_err(|_| "Local job task failed".to_string())?
}

#[tauri::command]
async fn read_session_job(job_id: String) -> Result<SessionJobStatus, String> {
    let id: u64 = job_id.parse().map_err(|_| "Invalid job ID")?;
    if id == 0 || id.to_string() != job_id {
        return Err("Invalid job ID".into());
    }
    tauri::async_runtime::spawn_blocking(move || {
        job_local(vec![
            "session".into(),
            "job-status".into(),
            "--job-id".into(),
            job_id,
        ])
    })
    .await
    .map_err(|_| "Local job task failed".to_string())?
}

#[tauri::command]
async fn cancel_session_job(job_id: String) -> Result<SessionJobStatus, String> {
    let id: u64 = job_id.parse().map_err(|_| "Invalid job ID")?;
    if id == 0 || id.to_string() != job_id {
        return Err("Invalid job ID".into());
    }
    tauri::async_runtime::spawn_blocking(move || {
        job_local(vec![
            "session".into(),
            "job-cancel".into(),
            "--job-id".into(),
            job_id,
        ])
    })
    .await
    .map_err(|_| "Local job task failed".to_string())?
}

#[tauri::command]
async fn read_viewport_snapshot(
    session_id: String,
    min_revision: String,
) -> Result<viewport_observation::ViewportObservation, String> {
    use viewport_observation as observation;
    if !observation::valid_session_id(&session_id) {
        return Err("Invalid session ID".into());
    }
    let revision = observation::canonical_decimal(&min_revision)
        .filter(|revision| observation::valid_revision(*revision))
        .ok_or("Invalid snapshot revision")?;
    tauri::async_runtime::spawn_blocking(move || {
        let response = checkpoint_local(vec![
            "particle".into(),
            "snapshot".into(),
            "--id".into(),
            session_id.clone(),
            "--limit".into(),
            observation::SNAPSHOT_LIMIT.to_string(),
        ])?;
        observation::decode_snapshot(response, &session_id, revision).map_err(str::to_string)
    })
    .await
    .map_err(|_| "Local viewport snapshot task failed".to_string())?
}

pub mod viewport_observation;

#[cfg(windows)]
mod native_viewport;
#[cfg(windows)]
mod vulkan_particle_pipeline;
#[cfg(windows)]
mod vulkan_present_probe;
#[cfg(windows)]
mod vulkan_surface;
#[cfg(windows)]
mod vulkan_swapchain;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .setup(|_app| {
            #[cfg(windows)]
            if std::env::var_os("GENESIS_NATIVE_VIEWPORT_HOST").is_some_and(|value| value == "1") {
                use tauri::Manager;
                let window = _app
                    .get_webview_window("main")
                    .ok_or("missing primary window")?;
                native_viewport::attach(&window)?;
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            read_sessions,
            read_viewport_snapshot,
            step_session,
            pause_session,
            save_checkpoint,
            restore_checkpoint,
            start_session_job,
            read_session_job,
            cancel_session_job
        ])
        .run(tauri::generate_context!())
        .expect("error while running GENESIS desktop shell");
}
