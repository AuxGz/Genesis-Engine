use genesis_core::command::{Command, Request, Response};
use serde_json::{Value, json};
use std::{fs, path::Path};

fn request(
    command: Command,
    session_id: Option<String>,
    revision: Option<u64>,
    actor: Option<&str>,
) -> Request<Command> {
    Request {
        schema_version: 1,
        request_id: format!("cli-{}", uuid()),
        session_id,
        expected_revision: revision,
        actor: actor.map(str::to_owned),
        command,
    }
}

fn uuid() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

fn checked(response: Response<Value>) -> Result<Response<Value>, (String, String)> {
    if response.ok {
        Ok(response)
    } else {
        let e = response.error.unwrap();
        Err((e.code, e.message))
    }
}

pub fn run(config_path: &Path, ticks: u64, validate: bool) -> Result<Value, (String, String)> {
    let text = fs::read_to_string(config_path).map_err(|e| ("IO_ERROR".into(), e.to_string()))?;
    let config: Value =
        serde_json::from_str(&text).map_err(|e| ("INVALID_ARGUMENT".into(), e.to_string()))?;
    genesis_core::Config::from_json(&text).map_err(|e| (e.code().into(), e.to_string()))?;
    let mut owner =
        genesis_engine::session::Owner::new().map_err(|e| ("GPU_UNAVAILABLE".into(), e))?;
    let created = checked(owner.apply(request(
        Command::Create { config },
        None,
        None,
        Some("cli:offline"),
    )))?;
    let session_id = created.session_id.ok_or_else(|| {
        (
            "INTERNAL".into(),
            "create response missing session_id".into(),
        )
    })?;
    let mut revision = created
        .revision
        .ok_or_else(|| ("INTERNAL".into(), "create response missing revision".into()))?;
    let ran = checked(owner.apply(request(
        Command::Run {
            max_ticks: ticks,
            max_wall_ms: None,
        },
        Some(session_id.clone()),
        Some(revision),
        Some("cli:offline"),
    )))?;
    revision = ran
        .revision
        .ok_or_else(|| ("INTERNAL".into(), "run response missing revision".into()))?;
    let paused = checked(owner.apply(request(
        Command::Pause,
        Some(session_id.clone()),
        Some(revision),
        Some("cli:offline"),
    )))?;
    revision = paused
        .revision
        .ok_or_else(|| ("INTERNAL".into(), "pause response missing revision".into()))?;
    let validation = if validate {
        Some(
            checked(owner.apply(request(
                Command::Validate {
                    checks: Some(vec!["clock".into()]),
                },
                Some(session_id.clone()),
                None,
                None,
            )))?
            .data
            .unwrap_or(Value::Null),
        )
    } else {
        None
    };
    let status = checked(owner.apply(request(
        Command::Status,
        Some(session_id.clone()),
        None,
        None,
    )))?;
    Ok(
        json!({"schema_version":1,"request_id":"genesis-run","ok":true,"session_id":session_id,"revision":revision,"tick":status.tick,"data":{"state":status.data.as_ref().and_then(|v|v.get("state")).cloned().unwrap_or(Value::Null),"committed_ticks":ran.data.as_ref().and_then(|v|v.get("committed_ticks")).cloned().unwrap_or(Value::Null),"stop_reason":ran.data.as_ref().and_then(|v|v.get("stop_reason")).cloned().unwrap_or(Value::Null),"validation":validation},"warnings":[]}),
    )
}
