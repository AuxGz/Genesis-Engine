use rmcp::{
    model::{
        CallToolRequestParam, CallToolResult, Content, Implementation, ListToolsResult,
        PaginatedRequestParam, ServerCapabilities, ServerInfo, Tool, ToolAnnotations,
    },
    service::RequestContext,
    transport::io,
    ErrorData as McpError, RoleServer, ServerHandler, ServiceExt,
};
use serde_json::{json, Map, Value};
use std::{
    io::Read,
    path::PathBuf,
    process::{Command, Stdio},
};

const TOOL_NAME: &str = "session_list";
const SAVE: &str = "checkpoint_save";
const RESTORE: &str = "checkpoint_restore";
const STATUS: &str = "session_status";
const STEP: &str = "session_step";
const CLOSE: &str = "session_close";
const JOB_START: &str = "job_start";
const JOB_STATUS: &str = "job_status";
const JOB_CANCEL: &str = "job_cancel";

fn bounded_cli(command: &mut Command) -> Result<(bool, Vec<u8>), String> {
    const LIMIT: usize = 65_536;
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|_| "cannot invoke Genesis CLI")?;
    let mut bytes = Vec::new();
    let result = child
        .stdout
        .take()
        .expect("piped stdout")
        .take((LIMIT + 1) as u64)
        .read_to_end(&mut bytes);
    if result.is_err() || bytes.len() > LIMIT {
        let _ = child.kill();
        let _ = child.wait();
        return Err("Genesis CLI stdout unreadable or over limit".into());
    }
    let ok = child
        .wait()
        .map_err(|_| "cannot wait for Genesis CLI")?
        .success();
    Ok((ok, bytes))
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SaveArgs {
    session_id: String,
    revision: String,
    name: String,
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct RestoreArgs {
    name: String,
}

fn checkpoint_args(tool: &str, args: Option<Map<String, Value>>) -> Result<Vec<String>, String> {
    let args = Value::Object(args.unwrap_or_default());
    let check_name = |name: &str| {
        genesis_core::checkpoint_name::validate_checkpoint_name(name)
            .map(|_| ())
            .map_err(|_| "invalid checkpoint name".to_string())
    };
    if tool == SAVE {
        let a: SaveArgs =
            serde_json::from_value(args).map_err(|_| "expected session_id, revision and name")?;
        check_name(&a.name)?;
        let valid_id = a
            .session_id
            .strip_prefix('s')
            .and_then(|s| s.parse::<u64>().ok())
            .is_some_and(|n| n > 0 && a.session_id == format!("s{n}"));
        let rev = a
            .revision
            .parse::<u64>()
            .ok()
            .filter(|n| *n > 0 && n.to_string() == a.revision);
        if !valid_id || rev.is_none() {
            return Err("invalid session ID or revision".into());
        }
        Ok(vec![
            "checkpoint".into(),
            "save".into(),
            "--id".into(),
            a.session_id,
            "--revision".into(),
            a.revision,
            "--name".into(),
            a.name,
        ])
    } else {
        let a: RestoreArgs =
            serde_json::from_value(args).map_err(|_| "expected checkpoint name")?;
        check_name(&a.name)?;
        Ok(vec![
            "checkpoint".into(),
            "restore".into(),
            "--checkpoint".into(),
            a.name,
        ])
    }
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct SessionArgs {
    session_id: String,
    revision: String,
}
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct StepArgs {
    session_id: String,
    revision: String,
    ticks: u32,
}

fn positive_decimal(s: &str) -> bool {
    s.parse::<u64>().is_ok_and(|n| n > 0 && n.to_string() == s)
}

fn job_args(tool: &str, args: Option<Map<String, Value>>) -> Result<Vec<String>, String> {
    if tool == JOB_START {
        let mut argv = session_args(STEP, args)?;
        argv.remove(0);
        argv[0] = "job-start".into();
        return Ok(argv);
    }
    let args = args.ok_or("expected job_id")?;
    let id = args
        .get("job_id")
        .and_then(Value::as_str)
        .filter(|v| args.len() == 1 && positive_decimal(v))
        .ok_or("expected canonical decimal job_id")?;
    let verb = match tool {
        JOB_STATUS => "job-status",
        JOB_CANCEL => "job-cancel",
        _ => return Err("unknown job operation".into()),
    };
    Ok(vec![verb.into(), "--job-id".into(), id.into()])
}

fn job_tool(name: &'static str) -> Tool {
    let (props, required, description) = match name {
        JOB_START => (
            json!({"session_id":{"type":"string"},"revision":{"type":"string"},"ticks":{"type":"integer","minimum":1,"maximum":10000}}),
            json!(["session_id", "revision", "ticks"]),
            "Start a bounded local simulation job at the expected revision",
        ),
        JOB_STATUS => (
            json!({"job_id":{"type":"string"}}),
            json!(["job_id"]),
            "Read committed progress of an existing job",
        ),
        _ => (
            json!({"job_id":{"type":"string"}}),
            json!(["job_id"]),
            "Stop a simulation job at a tick boundary",
        ),
    };
    Tool::new(
        name,
        description,
        Map::from_iter([
            ("type".into(), json!("object")),
            ("properties".into(), props),
            ("required".into(), required),
            ("additionalProperties".into(), json!(false)),
        ]),
    )
    .annotate(
        ToolAnnotations::new()
            .read_only(name == JOB_STATUS)
            .destructive(name == JOB_CANCEL),
    )
}

fn session_args(tool: &str, args: Option<Map<String, Value>>) -> Result<Vec<String>, String> {
    let value = Value::Object(args.unwrap_or_default());
    let valid_id = |id: &str| {
        id.strip_prefix('s')
            .and_then(|s| s.parse::<u64>().ok())
            .is_some_and(|n| n > 0 && id == format!("s{n}"))
    };
    if tool == STATUS {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct ReadArgs {
            session_id: String,
        }
        let a: ReadArgs = serde_json::from_value(value).map_err(|_| "expected session_id only")?;
        if !valid_id(&a.session_id) {
            return Err("invalid session ID".into());
        }
        return Ok(vec![
            "session".into(),
            "status".into(),
            "--id".into(),
            a.session_id,
        ]);
    }
    let base = |a: SessionArgs| -> Result<Vec<String>, String> {
        let rev = a
            .revision
            .parse::<u64>()
            .ok()
            .filter(|n| *n > 0 && n.to_string() == a.revision)
            .ok_or("invalid revision")?;
        if !valid_id(&a.session_id) || rev > i64::MAX as u64 {
            return Err("invalid session ID or revision".into());
        }
        Ok(vec![
            "session".into(),
            "close".into(),
            "--id".into(),
            a.session_id,
            "--revision".into(),
            a.revision,
        ])
    };
    if tool == STEP {
        let a: StepArgs =
            serde_json::from_value(value).map_err(|_| "expected session_id, revision and ticks")?;
        if a.ticks == 0 || a.ticks > 10_000 {
            return Err("ticks must be between 1 and 10000".into());
        }
        let mut args = base(SessionArgs {
            session_id: a.session_id,
            revision: a.revision,
        })?;
        args[1] = "step".into();
        args.extend(["--ticks".into(), a.ticks.to_string()]);
        Ok(args)
    } else {
        let a: SessionArgs =
            serde_json::from_value(value).map_err(|_| "expected session_id and revision")?;
        base(a)
    }
}

#[derive(Clone)]
struct SessionServer {
    cli_path: PathBuf,
    connect: String,
}

impl SessionServer {
    fn from_environment() -> Result<Self, String> {
        let cli_path = std::env::var_os("GENESIS_CLI_PATH")
            .map(PathBuf::from)
            .ok_or("GENESIS_CLI_PATH must name trusted local genesis executable")?;
        if !cli_path.is_absolute()
            || !cli_path.is_file()
            || (cfg!(windows)
                && !cli_path
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("exe")))
        {
            return Err("GENESIS_CLI_PATH must be a trusted absolute executable path".into());
        }
        let connect = std::env::var("GENESIS_CONNECT").unwrap_or_else(|_| "127.0.0.1:8765".into());
        let address: std::net::SocketAddrV4 = connect
            .parse()
            .map_err(|_| "GENESIS_CONNECT must be a loopback IPv4 socket address")?;
        if *address.ip() != std::net::Ipv4Addr::LOCALHOST || address.port() == 0 {
            return Err("GENESIS_CONNECT must be 127.0.0.1 with a nonzero port".into());
        }
        Ok(Self {
            cli_path,
            connect: address.to_string(),
        })
    }

    async fn checkpoint(&self, args: Vec<String>) -> Result<Value, String> {
        let cli = self.cli_path.clone();
        let connect = self.connect.clone();
        tokio::task::spawn_blocking(move || {
            let saving = args.get(1).is_some_and(|s| s == "save");
            let (ok, bytes) =
                bounded_cli(
                    Command::new(cli)
                        .args(args)
                        .args(["--connect", &connect, "--json"]),
                )?;
            let response: Value =
                serde_json::from_slice(&bytes).map_err(|_| "invalid checkpoint response")?;
            if !ok || response["ok"] != true {
                let code = match response["error"]["code"].as_str() {
                    Some("CONFLICT") => "CONFLICT",
                    Some("INVALID_ARGUMENT") => "INVALID_ARGUMENT",
                    Some("UNKNOWN_SESSION") => "UNKNOWN_SESSION",
                    _ => "CHECKPOINT_ERROR",
                };
                return Err(code.into());
            }
            let session = response["session_id"]
                .as_str()
                .ok_or("checkpoint response missing session ID")?;
            let tick = response["tick"]
                .as_str()
                .ok_or("checkpoint response missing tick")?;
            let revision = response["revision"]
                .as_u64()
                .ok_or("checkpoint response missing revision")?;
            let data = &response["data"];
            let artifact = data["artifact"]
                .as_str()
                .ok_or("checkpoint response missing artifact")?;
            genesis_core::checkpoint_name::validate_checkpoint_name(artifact)
                .map_err(|_| "invalid checkpoint artifact")?;
            let data = if saving {
                let sha = data["sha256"]
                    .as_str()
                    .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
                    .ok_or("checkpoint response missing digest")?;
                let manifest: genesis_core::checkpoint_manifest::CheckpointManifest =
                    serde_json::from_value(data["manifest"].clone())
                        .map_err(|_| "invalid checkpoint manifest")?;
                if manifest.tick != tick {
                    return Err("checkpoint tick mismatch".into());
                }
                json!({"artifact":artifact,"sha256":sha,"manifest":data["manifest"]})
            } else {
                let state = data["state"]
                    .as_str()
                    .filter(|s| matches!(*s, "READY" | "PAUSED"))
                    .ok_or("invalid restored lifecycle state")?;
                json!({"artifact":artifact,"state":state})
            };
            Ok(json!({"ok":true,"session_id":session,"tick":tick,"revision":revision,"data":data}))
        })
        .await
        .map_err(|_| "checkpoint worker failed".to_string())?
    }

    async fn session_command(&self, args: Vec<String>) -> Result<Value, String> {
        let cli_path = self.cli_path.clone();
        let connect = self.connect.clone();
        tokio::task::spawn_blocking(move || {
            let job = matches!(args.get(1).map(String::as_str), Some("job-start" | "job-status" | "job-cancel"));
            let (ok, bytes) = bounded_cli(Command::new(cli_path).args(args).args([
                "--connect",
                &connect,
                "--json",
            ]))?;
            let response: Value = serde_json::from_slice(&bytes)
                .map_err(|_| "session command returned invalid JSON")?;
            if !ok || response["ok"] != true {
                let code = match response["error"]["code"].as_str() {
                    Some("CONFLICT") => "CONFLICT",
                    Some("UNKNOWN_SESSION") => "UNKNOWN_SESSION",
                    Some("INVALID_ARGUMENT") => "INVALID_ARGUMENT",
                    Some("UNKNOWN_JOB") => "UNKNOWN_JOB",
                    Some("BUSY") => "BUSY",
                    _ => "SESSION_ERROR",
                };
                return Err(code.into());
            }
            if job {
                let data = &response["data"];
                let id = data["job_id"].as_str().filter(|id| positive_decimal(id)).ok_or("invalid job response ID")?;
                let sid = data["session_id"].as_str().filter(|s| s.strip_prefix('s').is_some_and(positive_decimal)).ok_or("invalid job session ID")?;
                let target = data["target_ticks"].as_u64().filter(|n| (1..=genesis_core::command::MAX_STEP_TICKS).contains(n)).ok_or("invalid job target")?;
                let confirmed = data["confirmed_ticks"].as_u64().filter(|n| *n <= target).ok_or("invalid job progress")?;
                let state = data["state"].as_str().filter(|s| matches!(*s,"RUNNING"|"CANCELLED"|"SUCCEEDED"|"FAILED")).ok_or("invalid job state")?;
                if state == "SUCCEEDED" && confirmed != target { return Err("job success did not confirm target".into()); }
                return Ok(json!({"ok":true,"data":{"job_id":id,"session_id":sid,"state":state,"target_ticks":target,"confirmed_ticks":confirmed}}));
            }
            let sid = response["session_id"]
                .as_str()
                .ok_or("session response missing ID")?;
            if !sid
                .strip_prefix('s')
                .and_then(|v| v.parse::<u64>().ok())
                .is_some_and(|n| n > 0 && sid == format!("s{n}"))
            {
                return Err("invalid session response ID".into());
            }
            response["revision"]
                .as_u64()
                .filter(|r| *r > 0)
                .ok_or("session response missing revision")?;
            response["tick"]
                .as_str()
                .filter(|t| !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit()))
                .ok_or("session response missing tick")?;
            Ok(response)
        })
        .await
        .map_err(|_| "session command worker failed".to_string())?
    }

    async fn list_sessions(&self) -> Result<Value, String> {
        let cli_path = self.cli_path.clone();
        let connect = self.connect.clone();
        tokio::task::spawn_blocking(move || {
            let (ok, bytes) = bounded_cli(Command::new(cli_path).args([
                "session",
                "list",
                "--connect",
                &connect,
                "--limit",
                "16",
                "--json",
            ]))?;
            if !ok {
                return Err("session list failed".into());
            }
            let response: Envelope = serde_json::from_slice(&bytes)
                .map_err(|_| "session list returned invalid JSON".to_string())?;
            let data = response
                .data
                .filter(|p| response.ok && p.sessions.len() <= 16)
                .ok_or("session list returned an unsuccessful response")?;
            Ok(json!({"ok":true,"data":data}))
        })
        .await
        .map_err(|_| "session list worker failed".to_string())?
    }
}

#[derive(serde::Deserialize)]
struct Envelope {
    ok: bool,
    data: Option<Page>,
}

#[derive(serde::Deserialize, serde::Serialize)]
struct Page {
    sessions: Vec<Row>,
    next_cursor: Option<String>,
}

#[derive(serde::Deserialize, serde::Serialize)]
struct Row {
    session_id: String,
    state: String,
    tick: String,
    revision: u64,
}

impl ServerHandler for SessionServer {
    fn get_info(&self) -> ServerInfo {
        ServerInfo {
            protocol_version: Default::default(),
            capabilities: ServerCapabilities {
                tools: Some(Default::default()),
                ..Default::default()
            },
            server_info: Implementation {
                name: "genesis-mcp-rust".into(),
                version: env!("CARGO_PKG_VERSION").into(),
            },
            instructions: None,
        }
    }

    fn list_tools(
        &self,
        _request: Option<PaginatedRequestParam>,
        _context: RequestContext<RoleServer>,
    ) -> impl std::future::Future<Output = Result<ListToolsResult, McpError>> + Send + '_ {
        std::future::ready(Ok(ListToolsResult {
            tools: vec![
                session_list_tool(),
                checkpoint_tool(SAVE),
                checkpoint_tool(RESTORE),
                session_tool(STATUS),
                session_tool(STEP),
                session_tool(CLOSE),
                job_tool(JOB_START),
                job_tool(JOB_STATUS),
                job_tool(JOB_CANCEL),
            ],
            next_cursor: None,
        }))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParam,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResult, McpError> {
        if matches!(request.name.as_ref(), JOB_START | JOB_STATUS | JOB_CANCEL) {
            let result = match job_args(&request.name, request.arguments) {
                Ok(args) => {
                    self.session_command(std::iter::once("session".into()).chain(args).collect())
                        .await
                }
                Err(error) => Err(error),
            };
            return Ok(match result {
                Ok(value) => CallToolResult::success(vec![Content::text(value.to_string())]),
                Err(error) => CallToolResult::error(vec![Content::text(error)]),
            });
        }
        if matches!(request.name.as_ref(), STATUS | STEP | CLOSE) {
            let result = match session_args(&request.name, request.arguments) {
                Ok(args) => self.session_command(args).await,
                Err(e) => Err(e),
            };
            return Ok(match result {
                Ok(v) => CallToolResult::success(vec![Content::text(v.to_string())]),
                Err(e) => CallToolResult::error(vec![Content::text(e)]),
            });
        }
        if matches!(request.name.as_ref(), SAVE | RESTORE) {
            let result = match checkpoint_args(&request.name, request.arguments) {
                Ok(args) => self.checkpoint(args).await,
                Err(e) => Err(e),
            };
            return Ok(match result {
                Ok(v) => CallToolResult::success(vec![Content::text(v.to_string())]),
                Err(e) => CallToolResult::error(vec![Content::text(e)]),
            });
        }
        if request.name != TOOL_NAME {
            return Err(McpError::method_not_found::<
                rmcp::model::CallToolRequestMethod,
            >());
        }
        if request
            .arguments
            .as_ref()
            .is_some_and(|args| !args.is_empty())
        {
            return Ok(CallToolResult::error(vec![Content::text(
                "session_list accepts no arguments",
            )]));
        }
        match self.list_sessions().await {
            Ok(response) => Ok(CallToolResult::success(vec![Content::text(
                response.to_string(),
            )])),
            Err(error) => Ok(CallToolResult::error(vec![Content::text(error)])),
        }
    }
}

fn session_list_tool() -> Tool {
    Tool::new(
        TOOL_NAME,
        "List up to 16 local Genesis sessions",
        Map::from_iter([
            ("type".into(), json!("object")),
            ("properties".into(), json!({})),
            ("additionalProperties".into(), json!(false)),
        ]),
    )
    .annotate(ToolAnnotations::new().read_only(true))
}

fn session_tool(name: &'static str) -> Tool {
    let step = name == STEP;
    let properties = if step {
        json!({"session_id":{"type":"string"},"revision":{"type":"string"},"ticks":{"type":"integer","minimum":1,"maximum":10000}})
    } else if name == STATUS {
        json!({"session_id":{"type":"string"}})
    } else {
        json!({"session_id":{"type":"string"},"revision":{"type":"string"}})
    };
    let required = if step {
        json!(["session_id", "revision", "ticks"])
    } else if name == STATUS {
        json!(["session_id"])
    } else {
        json!(["session_id", "revision"])
    };
    Tool::new(
        name,
        match name {
            STATUS => "Read the current committed state of one local session",
            STEP => "Advance one local session by bounded ticks at an expected revision",
            _ => "Close one local session at an expected revision",
        },
        Map::from_iter([
            ("type".into(), json!("object")),
            ("properties".into(), properties),
            ("required".into(), required),
            ("additionalProperties".into(), json!(false)),
        ]),
    )
    .annotate(
        ToolAnnotations::new()
            .read_only(name == STATUS)
            .destructive(name == CLOSE),
    )
}

fn checkpoint_tool(name: &'static str) -> Tool {
    let (description, properties, required) = if name == SAVE {
        (
            "Save a new immutable checkpoint at an expected session revision",
            json!({"session_id":{"type":"string"},"revision":{"type":"string"},"name":{"type":"string"}}),
            json!(["session_id", "revision", "name"]),
        )
    } else {
        (
            "Restore a named checkpoint into a new session",
            json!({"name":{"type":"string"}}),
            json!(["name"]),
        )
    };
    Tool::new(
        name,
        description,
        Map::from_iter([
            ("type".into(), json!("object")),
            ("properties".into(), properties),
            ("required".into(), required),
            ("additionalProperties".into(), json!(false)),
        ]),
    )
    .annotate(ToolAnnotations::new().read_only(false).destructive(false))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let server = SessionServer::from_environment().map_err(std::io::Error::other)?;
    server.serve(io::stdio()).await?.waiting().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_listing_wire_shape_is_one_argument_free_tool() {
        let tool = session_list_tool();
        let wire = serde_json::to_value(tool).unwrap();
        assert_eq!(wire["name"], TOOL_NAME);
        assert_eq!(wire["inputSchema"]["type"], "object");
        assert_eq!(wire["inputSchema"]["properties"], json!({}));
        assert_eq!(wire["inputSchema"]["additionalProperties"], false);
    }

    #[test]
    fn typed_session_commands_reject_stale_shape_and_bounds() {
        assert!(session_args(
            STATUS,
            Some(Map::from_iter([("session_id".into(), json!("s1")),]))
        )
        .is_ok());
        assert!(session_args(
            STEP,
            Some(Map::from_iter([
                ("session_id".into(), json!("s1")),
                ("revision".into(), json!("2")),
                ("ticks".into(), json!(10000)),
            ]))
        )
        .is_ok());
        assert!(session_args(
            STEP,
            Some(Map::from_iter([
                ("session_id".into(), json!("s1")),
                ("revision".into(), json!("2")),
                ("ticks".into(), json!(10001)),
            ]))
        )
        .is_err());
        assert!(session_args(
            CLOSE,
            Some(Map::from_iter([
                ("session_id".into(), json!("s1")),
                ("revision".into(), json!("0")),
            ]))
        )
        .is_err());
        assert!(session_args(
            STATUS,
            Some(Map::from_iter([
                ("session_id".into(), json!("s1")),
                ("revision".into(), json!("2")),
                ("path".into(), json!("x")),
            ]))
        )
        .is_err());
    }

    #[test]
    fn server_info_has_tools_capability_and_no_sensitive_data() {
        let server = SessionServer {
            cli_path: PathBuf::from("C:/trusted/genesis.exe"),
            connect: "127.0.0.1:8765".into(),
        };
        let wire = serde_json::to_value(server.get_info()).unwrap();
        assert_eq!(wire["serverInfo"]["name"], "genesis-mcp-rust");
        assert!(wire.get("GENESIS_CLI_PATH").is_none());
        assert!(wire.get("GENESIS_CONNECT").is_none());
    }

    #[test]
    fn fixed_job_routes_reject_invalid_ids_and_bounds() {
        assert_eq!(
            job_args(
                JOB_STATUS,
                Some(Map::from_iter([("job_id".into(), json!("42"))]))
            )
            .unwrap(),
            vec!["job-status", "--job-id", "42"]
        );
        assert_eq!(
            job_args(
                JOB_CANCEL,
                Some(Map::from_iter([("job_id".into(), json!("42"))]))
            )
            .unwrap(),
            vec!["job-cancel", "--job-id", "42"]
        );
        assert_eq!(
            job_args(
                JOB_START,
                Some(Map::from_iter([
                    ("session_id".into(), json!("s12")),
                    ("revision".into(), json!("7")),
                    ("ticks".into(), json!(10000))
                ]))
            )
            .unwrap(),
            vec![
                "job-start",
                "--id",
                "s12",
                "--revision",
                "7",
                "--ticks",
                "10000"
            ]
        );
        for id in ["0", "01", "-1", "18446744073709551616"] {
            assert!(job_args(
                JOB_STATUS,
                Some(Map::from_iter([("job_id".into(), json!(id))]))
            )
            .is_err());
        }
        assert!(job_args(
            JOB_START,
            Some(Map::from_iter([
                ("session_id".into(), json!("s01")),
                ("revision".into(), json!("7")),
                ("ticks".into(), json!(1))
            ]))
        )
        .is_err());
        assert!(job_args(
            JOB_START,
            Some(Map::from_iter([
                ("session_id".into(), json!("s1")),
                ("revision".into(), json!("7")),
                ("ticks".into(), json!(10001))
            ]))
        )
        .is_err());
        assert!(job_args(
            JOB_CANCEL,
            Some(Map::from_iter([
                ("job_id".into(), json!("1")),
                ("command".into(), json!("rm"))
            ]))
        )
        .is_err());
    }
}
