use crate::transport;
use genesis_engine::session::Owner;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::{
    io::Read,
    net::{Ipv4Addr, SocketAddr},
    path::PathBuf,
};

fn parse_options<'a>(
    args: &'a [String],
    allowed: &[&str],
    flags: &[&str],
) -> Result<HashMap<&'a str, &'a str>, String> {
    let mut values = HashMap::new();
    let mut i = 0;
    while i < args.len() {
        let key = args[i].as_str();
        if !allowed.contains(&key) && !flags.contains(&key) {
            return Err(format!("unknown option: {key}"));
        }
        if values.contains_key(key) || flags.contains(&key) && args[..i].iter().any(|v| v == key) {
            return Err(format!("duplicate option: {key}"));
        }
        if flags.contains(&key) {
            values.insert(key, "");
            i += 1;
        } else {
            let value = args
                .get(i + 1)
                .ok_or_else(|| format!("missing value for {key}"))?;
            if value.starts_with("--") {
                return Err(format!("missing value for {key}"));
            }
            values.insert(key, value);
            i += 2;
        }
    }
    Ok(values)
}
fn opt<'a>(values: &'a HashMap<&str, &str>, key: &str) -> Option<&'a str> {
    values.get(key).copied()
}
fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}
pub fn invoke(a: &[String]) -> Result<Value, String> {
    if a.is_empty() {
        return Err("missing command".into());
    }
    let particle_spawn = a.first().is_some_and(|v| v == "particle");
    if a.first().is_some_and(|v| v == "checkpoint") {
        let sub = a
            .get(1)
            .map(String::as_str)
            .ok_or("missing checkpoint command")?;
        let (allowed, required): (&[&str], &[&str]) = match sub {
            "save" => (
                &["--connect", "--id", "--revision", "--name"],
                &["--id", "--revision", "--name"],
            ),
            "restore" => (&["--connect", "--checkpoint"], &["--checkpoint"]),
            _ => return Err("unknown checkpoint command".into()),
        };
        let options = parse_options(&a[2..], allowed, &["--json"])?;
        if !options.contains_key("--json") {
            return Err("checkpoint command requires --json".into());
        }
        for key in required {
            if !options.contains_key(key) {
                return Err(format!("missing {key}"));
            }
        }
        let name = if sub == "save" {
            genesis_core::checkpoint_name::validate_checkpoint_name(
                opt(&options, "--name").unwrap(),
            )
            .map_err(|_| "invalid checkpoint name")?
            .to_owned()
        } else {
            genesis_core::checkpoint_name::validate_checkpoint_name(
                opt(&options, "--checkpoint").unwrap(),
            )
            .map_err(|_| "invalid checkpoint name")?
            .to_owned()
        };
        let command = if sub == "save" {
            json!({"type":"checkpoint_save","name":name})
        } else {
            json!({"type":"checkpoint_restore","name":name})
        };
        let mut cmd_options = options;
        if sub == "restore" {
            cmd_options.remove("--id");
        }
        return send_checkpoint_request(&cmd_options, command, sub == "save");
    }
    if a.first().is_some_and(|v| v == "field") {
        let sub = a
            .get(1)
            .map(String::as_str)
            .ok_or("missing field command")?;
        let (allowed, flags): (&[&str], &[&str]) = match sub {
            "summary" => (&["--connect", "--id", "--field"], &["--json"]),
            "sample" => (
                &["--connect", "--id", "--field", "--positions-m"],
                &["--json"],
            ),
            "transfer" => (
                &[
                    "--connect",
                    "--id",
                    "--revision",
                    "--field",
                    "--position-m",
                    "--amount-mol",
                    "--reason",
                ],
                &["--json"],
            ),
            "set-temperature" => (
                &[
                    "--connect",
                    "--id",
                    "--revision",
                    "--temperature-k",
                    "--reason",
                ],
                &["--json"],
            ),
            "set-light" => (
                &[
                    "--connect",
                    "--id",
                    "--revision",
                    "--surface-irradiance-w-m2",
                    "--attenuation-m-inv",
                    "--reason",
                ],
                &["--json"],
            ),
            _ => return Err("unknown field command".into()),
        };
        let options = parse_options(&a[2..], allowed, flags)?;
        if !options.contains_key("--json") {
            return Err("field command requires --json".into());
        }
        let command_type = match sub {
            "summary" => "field_summary",
            "sample" => "field_sample",
            "transfer" => "field_transfer",
            "set-temperature" => "field_set_temperature",
            "set-light" => "field_set_light",
            _ => unreachable!(),
        };
        let mut cmd = json!({"type":command_type});
        if matches!(sub, "summary" | "sample" | "transfer") {
            cmd["field"] = json!(opt(&options, "--field").ok_or("missing --field")?);
        }
        if sub == "sample" {
            let raw = opt(&options, "--positions-m").ok_or("missing --positions-m")?;
            if raw.len() > 65536 {
                return Err("--positions-m too large".into());
            }
            let positions: Vec<[f64; 3]> = serde_json::from_str(raw).map_err(err)?;
            if !(1..=100).contains(&positions.len()) {
                return Err("--positions-m requires 1..=100 positions".into());
            }
            if positions.iter().flatten().any(|v| !v.is_finite()) {
                return Err("--positions-m values must be finite".into());
            }
            cmd["positions_m"] = json!(positions);
            return send_read_request(&options, cmd);
        }
        if sub == "set-temperature" {
            cmd["temperature_k"] = json!(
                opt(&options, "--temperature-k")
                    .ok_or("missing --temperature-k")?
                    .parse::<f64>()
                    .map_err(err)?
            );
            cmd["reason"] = json!(opt(&options, "--reason").ok_or("missing --reason")?);
            return send_request(&options, sub, cmd);
        }
        if sub == "set-light" {
            cmd["surface_irradiance_w_m2"] = json!(
                opt(&options, "--surface-irradiance-w-m2")
                    .ok_or("missing --surface-irradiance-w-m2")?
                    .parse::<f64>()
                    .map_err(err)?
            );
            cmd["attenuation_m_inv"] = json!(
                opt(&options, "--attenuation-m-inv")
                    .ok_or("missing --attenuation-m-inv")?
                    .parse::<f64>()
                    .map_err(err)?
            );
            cmd["reason"] = json!(opt(&options, "--reason").ok_or("missing --reason")?);
            return send_request(&options, sub, cmd);
        }
        if sub == "transfer" {
            let pos: Vec<f64> = opt(&options, "--position-m")
                .ok_or("missing --position-m")?
                .split(',')
                .map(str::parse::<f64>)
                .collect::<Result<_, _>>()
                .map_err(err)?;
            let position: [f64; 3] = pos
                .try_into()
                .map_err(|_| "--position-m requires three comma-separated values")?;
            cmd["position_m"] = json!(position);
            cmd["amount_mol"] = json!(
                opt(&options, "--amount-mol")
                    .ok_or("missing --amount-mol")?
                    .parse::<f64>()
                    .map_err(err)?
            );
            cmd["reason"] = json!(opt(&options, "--reason").ok_or("missing --reason")?);
            return send_request(&options, sub, cmd);
        }
        return send_read_request(&options, cmd);
    }
    if particle_spawn {
        let sub = a
            .get(1)
            .map(String::as_str)
            .ok_or("missing particle command")?;
        if matches!(sub, "snapshot" | "inspect") {
            let allowed: &[&str] = if sub == "snapshot" {
                &["--connect", "--id", "--limit"]
            } else {
                &["--connect", "--id", "--entity-id"]
            };
            let options = parse_options(&a[2..], allowed, &["--json"])?;
            if !options.contains_key("--json") {
                return Err("particle read requires --json".into());
            }
            let cmd = if sub == "snapshot" {
                let limit = opt(&options, "--limit")
                    .ok_or("missing --limit")?
                    .parse::<u32>()
                    .map_err(err)?;
                if limit == 0 || limit > genesis_core::command::MAX_LIST_LIMIT {
                    return Err("--limit must be between 1 and 100".into());
                }
                json!({"type":"particle_snapshot","limit":limit})
            } else {
                json!({"type":"particle_inspect","entity_id":opt(&options,"--entity-id").ok_or("missing --entity-id")?})
            };
            return send_read_request(&options, cmd);
        }
        if sub != "spawn" {
            return Err("unknown particle command".into());
        }
        let options = parse_options(
            &a[2..],
            &["--connect", "--id", "--revision", "--fixture"],
            &["--json"],
        )?;
        if !options.contains_key("--json") {
            return Err("particle spawn requires --json".into());
        }
        for key in ["--id", "--revision", "--fixture"] {
            if !options.contains_key(key) {
                return Err(format!("missing {key}"));
            }
        }
        let fixture_path = opt(&options, "--fixture").ok_or("missing --fixture")?;
        let mut bytes = Vec::new();
        std::fs::File::open(fixture_path)
            .map_err(err)?
            .take(65537)
            .read_to_end(&mut bytes)
            .map_err(err)?;
        if bytes.len() > 65536 {
            return Err("fixture too large".into());
        }
        let fixture: Value = serde_json::from_slice(&bytes).map_err(err)?;
        let object = fixture.as_object().ok_or("fixture must be a JSON object")?;
        if object.len() != 4
            || !["position_m", "velocity_m_s", "radius_m", "mass_kg"]
                .iter()
                .all(|k| object.contains_key(*k))
        {
            return Err(
                "fixture requires exactly position_m, velocity_m_s, radius_m, mass_kg".into(),
            );
        }
        let mut cmd = json!({"type":"particle_spawn", "position_m":object["position_m"], "velocity_m_s":object["velocity_m_s"], "radius_m":object["radius_m"], "mass_kg":object["mass_kg"]});
        let position: [f64; 3] = serde_json::from_value(cmd["position_m"].clone()).map_err(err)?;
        let velocity: [f64; 3] =
            serde_json::from_value(cmd["velocity_m_s"].clone()).map_err(err)?;
        let radius: f64 = serde_json::from_value(cmd["radius_m"].clone()).map_err(err)?;
        let mass: f64 = serde_json::from_value(cmd["mass_kg"].clone()).map_err(err)?;
        if position
            .iter()
            .chain(velocity.iter())
            .any(|v| !v.is_finite())
            || !radius.is_finite()
            || !mass.is_finite()
            || radius <= 0.0
            || mass <= 0.0
        {
            return Err("fixture values must be finite and radius_m/mass_kg positive".into());
        }
        cmd["position_m"] = json!(position);
        cmd["velocity_m_s"] = json!(velocity);
        cmd["radius_m"] = json!(radius);
        cmd["mass_kg"] = json!(mass);
        return send_request(&options, "particle_spawn", cmd);
    }
    let serve = a[0] == "serve";
    let session = a[0] == "session";
    let kind_start = if session { 2 } else { 1 };
    let kind = if session {
        a.get(1).ok_or("missing session command")?.as_str()
    } else {
        a[0].as_str()
    };
    let (allowed, flags) = if serve {
        (&["--listen"][..], &[][..])
    } else if session {
        match kind {
            "create" => (
                &[
                    "--connect",
                    "--config",
                    "--id",
                    "--revision",
                    "--particle-motion",
                ][..],
                &["--json", "--seeded"][..],
            ),
            "checkpoint-save" | "checkpoint" => {
                return Err("checkpoint commands use `genesis checkpoint save|restore`".into());
            }
            "step" | "run" => (
                &[
                    "--connect",
                    "--id",
                    "--revision",
                    "--ticks",
                    "--max-wall-ms",
                ][..],
                &["--json"][..],
            ),
            "job-start" => (
                &["--connect", "--id", "--revision", "--ticks"][..],
                &["--json"][..],
            ),
            "job-status" | "job-cancel" => (&["--connect", "--job-id"][..], &["--json"][..]),
            "diagnostic-gravity-tick" => {
                (&["--connect", "--id", "--revision"][..], &["--json"][..])
            }
            "list" => (&["--connect", "--limit", "--cursor"][..], &["--json"][..]),
            "close" | "pause" | "status" | "metrics" | "validate" => {
                (&["--connect", "--id", "--revision"][..], &["--json"][..])
            }
            _ => return Err("unknown session command".into()),
        }
    } else {
        match kind {
            "validate" | "metrics" => (&["--connect", "--id", "--revision"][..], &["--json"][..]),
            _ => return Err("unknown command".into()),
        }
    };
    let options = parse_options(&a[kind_start..], allowed, flags)?;
    let address: SocketAddr = opt(&options, if serve { "--listen" } else { "--connect" })
        .unwrap_or("127.0.0.1:8765")
        .parse()
        .map_err(err)?;
    if address.ip() != Ipv4Addr::LOCALHOST || address.port() == 0 {
        return Err("requires 127.0.0.1 and a nonzero port".into());
    }
    let dir = PathBuf::from(std::env::var_os("LOCALAPPDATA").ok_or("missing local user profile")?)
        .join(format!("Genesis-Local-{}", address.port()));
    if serve {
        let listener = transport::bind_loopback(address.port()).map_err(err)?;
        let mut owner = Owner::new()?;
        let credential = if dir.try_exists().map_err(err)? {
            ipc_auth::load(&dir)
        } else {
            ipc_auth::create(&dir)
        }
        .map_err(|_| "private credential unavailable")?;
        let checkpoints = dir.join("checkpoints");
        match std::fs::create_dir(&checkpoints) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(err(e)),
        }
        owner.attach_checkpoint_root(&checkpoints)?;
        use crate::jobs::{DaemonJobs, DaemonRequest};
        use crate::native_render_pipe::{InheritedChannel, Reply, Request};
        use genesis_core::command::{Command, CommandKind};
        use std::{
            collections::VecDeque,
            sync::{
                Arc,
                atomic::{AtomicUsize, Ordering},
                mpsc,
            },
        };
        type CommandJob = (DaemonRequest, mpsc::SyncSender<Value>);
        enum Job {
            Command(CommandJob),
            RenderMetadata(u64, u64, mpsc::SyncSender<Reply>),
        }
        let (send, recv) = mpsc::sync_channel::<Job>(16);
        // Optional read-only companion channel for a locally supervised daemon.
        // It cannot accept handles, establish render ownership, or mutate a world.
        if std::env::var_os("GENESIS_RENDER_METADATA_STDIO").is_some_and(|value| value == "1") {
            let send = send.clone();
            std::thread::spawn(move || {
                let stdin = std::io::stdin();
                let stdout = std::io::stdout();
                let mut pipe = InheritedChannel::from_supervisor(stdin.lock(), stdout.lock());
                while let Ok(frame) = pipe.receive() {
                    let reply = match Request::decode(frame) {
                        Ok(Request::Metadata {
                            session_ordinal,
                            expected_revision,
                        }) => {
                            let (tx, rx) = mpsc::sync_channel(1);
                            if send
                                .try_send(Job::RenderMetadata(
                                    session_ordinal,
                                    expected_revision,
                                    tx,
                                ))
                                .is_err()
                            {
                                Reply::Error(3)
                            } else {
                                let Ok(reply) = rx.recv() else {
                                    break;
                                };
                                reply
                            }
                        }
                        Ok(Request::Shutdown) => break,
                        Err(_) => {
                            let _ = pipe.send(&Reply::Error(2).encode());
                            break;
                        }
                    };
                    if pipe.send(&reply.encode()).is_err() {
                        break;
                    }
                }
            });
        }
        std::thread::spawn(move || {
            let key = Arc::new(credential);
            let active = Arc::new(AtomicUsize::new(0));
            for stream in listener.incoming().flatten() {
                if active.fetch_add(1, Ordering::SeqCst) >= 16 {
                    active.fetch_sub(1, Ordering::SeqCst);
                    continue;
                }
                let active = active.clone();
                let key = key.clone();
                let send = send.clone();
                std::thread::spawn(move || {
                    let mut stream = stream;
                    let _ = transport::serve_connection(&mut stream, key.expose_secret(), |v| {
                        let id = v.get("request_id").cloned();
                        let fail = |code: &str| json!({"schema_version":1,"request_id":id,"ok":false,"warnings":[],"error":{"code":code,"message":code,"retryable":false,"details":null}});
                        let Ok(q) = DaemonRequest::parse(v) else {
                            return fail("INVALID_ARGUMENT");
                        };
                        let (tx, rx) = mpsc::sync_channel(1);
                        if send.try_send(Job::Command((q, tx))).is_err() {
                            return fail("BUSY");
                        }
                        rx.recv().unwrap_or_else(|_| fail("INTERNAL"))
                    });
                    active.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });
        let mut deferred = VecDeque::<Job>::new();
        let mut jobs = DaemonJobs::new();
        loop {
            let queued = deferred.pop_front().or_else(|| {
                if jobs.active() {
                    recv.try_recv().ok()
                } else {
                    recv.recv().ok()
                }
            });
            let Some(queued) = queued else {
                if !jobs.active() {
                    break;
                }
                jobs.advance(&mut owner);
                continue;
            };
            let (request, reply) = match queued {
                Job::Command(command) => command,
                Job::RenderMetadata(ordinal, revision, reply) => {
                    let result = owner.committed_render_stamp(&format!("s{ordinal}"), revision);
                    let response = result.map_or(Reply::Error(1), |stamp| Reply::Stamp {
                        tick: stamp.tick,
                        revision: stamp.revision,
                        count: stamp.active_particles as u64,
                    });
                    let _ = reply.send(response);
                    jobs.advance(&mut owner);
                    continue;
                }
            };
            let q = match request {
                DaemonRequest::Job(q) => {
                    let _ = reply.send(jobs.handle(&mut owner, q));
                    jobs.advance(&mut owner);
                    continue;
                }
                DaemonRequest::Simulation(q) => *q,
            };
            if (q.command.kind() == CommandKind::Mutation && jobs.owns(q.session_id.as_deref()))
                || (jobs.active()
                    && matches!(q.command, Command::Step { .. } | Command::Run { .. }))
            {
                let _ = reply.send(crate::jobs::reply_error(
                    &q.request_id,
                    "BUSY",
                    "GPU job active; wait or cancel before running conflicting work",
                ));
                jobs.advance(&mut owner);
                continue;
            }
            let sid = q.session_id.clone();
            let revision = q.expected_revision;
            let is_step = matches!(q.command, Command::Step { .. });
            let mut stop = None;
            let dispatch_started = std::time::Instant::now();
            let result = owner.apply_interruptible(q, || {
                if let Ok(candidate) = recv.try_recv() {
                    if let Job::Command((DaemonRequest::Simulation(pause), _)) = &candidate
                        && matches!(pause.command, Command::Pause)
                        && pause.session_id == sid
                        && pause.expected_revision == revision
                        && pause.validate().is_ok()
                    {
                        let pause = (**pause).clone();
                        let Job::Command((_, ack)) = candidate else {
                            unreachable!()
                        };
                        stop = Some((pause, ack));
                        return true;
                    }
                    deferred.push_back(candidate);
                }
                false
            });
            let dispatch_wall_ns = dispatch_started.elapsed().as_nanos().to_string();
            let mut response = json!(result);
            if result.ok && is_step {
                response["data"]["daemon_dispatch_wall_ns"] = json!(dispatch_wall_ns);
            }
            if let Some((mut pause, ack)) = stop {
                // Precondition verified against the running command before the boundary; serialize its acknowledgement after that commit.
                pause.expected_revision = result.revision;
                let _ = ack.send(json!(owner.apply(pause)));
            }
            let _ = reply.send(response);
            jobs.advance(&mut owner);
        }
        return Err("listener closed".into());
    }
    let mut cmd = json!({"type":kind});
    match kind {
        "create" => {
            let path = opt(&options, "--config").ok_or("missing --config")?;
            let mut b = Vec::new();
            std::fs::File::open(path)
                .map_err(err)?
                .take(1048577)
                .read_to_end(&mut b)
                .map_err(err)?;
            if b.len() > 1048576 {
                return Err("config too large".into());
            }
            cmd["config"] = serde_json::from_slice(&b).map_err(err)?;
            let seeded = options.contains_key("--seeded");
            let particle_motion = opt(&options, "--particle-motion");
            if let Some(mode) = particle_motion {
                if !matches!(
                    mode,
                    "gravity_reflection" | "stokes_reflection" | "stokes_position_contacts"
                ) {
                    return Err("unsupported --particle-motion mode".into());
                }
                cmd["type"] = json!(if seeded {
                    "create_seeded_particle_motion"
                } else {
                    "create_particle_motion"
                });
                cmd["mode"] = json!(mode);
            } else if seeded {
                cmd["type"] = json!("create_seeded");
            }
        }
        "step" | "run" => {
            let ticks = opt(&options, "--ticks")
                .ok_or("missing --ticks")?
                .parse::<u64>()
                .map_err(err)?;
            cmd[if kind == "step" { "ticks" } else { "max_ticks" }] = json!(ticks);
            if let Some(w) = opt(&options, "--max-wall-ms") {
                cmd["max_wall_ms"] = json!(w.parse::<u32>().map_err(err)?);
            }
        }
        "job-start" => {
            cmd = json!({"type":"job_start", "ticks": opt(&options,"--ticks").ok_or("missing --ticks")?.parse::<u64>().map_err(err)?});
        }
        "job-status" | "job-cancel" => {
            cmd = json!({"type":kind.replace('-', "_"), "job_id": opt(&options,"--job-id").ok_or("missing --job-id")?.parse::<u64>().map_err(err)?});
        }
        "diagnostic-gravity-tick" => {
            cmd["type"] = json!("diagnostic_gravity_tick");
        }
        "list" => {
            if let Some(l) = opt(&options, "--limit") {
                cmd["limit"] = json!(l.parse::<u32>().map_err(err)?);
            }
            if let Some(c) = opt(&options, "--cursor") {
                cmd["cursor"] = json!(c);
            }
        }
        _ => {}
    }
    let revision = opt(&options, "--revision")
        .map(str::parse::<u64>)
        .transpose()
        .map_err(err)?;
    if revision == Some(0) {
        return Err("--revision must be greater than zero".into());
    }
    let mut nonce = [0u8; 16];
    getrandom::fill(&mut nonce).map_err(|_| "request ID unavailable")?;
    let id = format!("{:032x}", u128::from_le_bytes(nonce));
    let q = json!({"schema_version":1,"request_id":id,"actor":"local-cli","session_id":opt(&options,"--id"),"expected_revision":revision,"command":cmd});
    let credential = ipc_auth::load(&dir).map_err(|_| "private credential unavailable")?;
    transport::request(address, credential.expose_secret(), &q).map_err(err)
}

fn send_checkpoint_request(
    options: &HashMap<&str, &str>,
    cmd: Value,
    save: bool,
) -> Result<Value, String> {
    let address: SocketAddr = opt(options, "--connect")
        .unwrap_or("127.0.0.1:8765")
        .parse()
        .map_err(err)?;
    if address.ip() != Ipv4Addr::LOCALHOST || address.port() == 0 {
        return Err("requires 127.0.0.1 and a nonzero port".into());
    }
    let dir = PathBuf::from(std::env::var_os("LOCALAPPDATA").ok_or("missing local user profile")?)
        .join(format!("Genesis-Local-{}", address.port()));
    let revision = if save {
        Some(
            opt(options, "--revision")
                .ok_or("missing --revision")?
                .parse::<u64>()
                .map_err(err)?,
        )
    } else {
        None
    };
    if revision == Some(0) {
        return Err("--revision must be greater than zero".into());
    }
    let mut nonce = [0u8; 16];
    getrandom::fill(&mut nonce).map_err(|_| "request ID unavailable")?;
    let q = json!({"schema_version":1,"request_id":format!("{:032x}",u128::from_le_bytes(nonce)),"actor":"local-cli","session_id":if save { opt(options,"--id") } else { None },"expected_revision":revision,"command":cmd});
    let credential = ipc_auth::load(&dir).map_err(|_| "private credential unavailable")?;
    transport::request(address, credential.expose_secret(), &q).map_err(err)
}

fn send_read_request(options: &HashMap<&str, &str>, cmd: Value) -> Result<Value, String> {
    let address: SocketAddr = opt(options, "--connect")
        .unwrap_or("127.0.0.1:8765")
        .parse()
        .map_err(err)?;
    if address.ip() != Ipv4Addr::LOCALHOST || address.port() == 0 {
        return Err("requires 127.0.0.1 and a nonzero port".into());
    }
    let dir = PathBuf::from(std::env::var_os("LOCALAPPDATA").ok_or("missing local user profile")?)
        .join(format!("Genesis-Local-{}", address.port()));
    let mut nonce = [0u8; 16];
    getrandom::fill(&mut nonce).map_err(|_| "request ID unavailable")?;
    let q = json!({"schema_version":1,"request_id":format!("{:032x}",u128::from_le_bytes(nonce)),"session_id":opt(options,"--id").ok_or("missing --id")?,"command":cmd});
    let credential = ipc_auth::load(&dir).map_err(|_| "private credential unavailable")?;
    transport::request(address, credential.expose_secret(), &q).map_err(err)
}

fn send_request(options: &HashMap<&str, &str>, _kind: &str, cmd: Value) -> Result<Value, String> {
    let address: SocketAddr = opt(options, "--connect")
        .unwrap_or("127.0.0.1:8765")
        .parse()
        .map_err(err)?;
    if address.ip() != Ipv4Addr::LOCALHOST || address.port() == 0 {
        return Err("requires 127.0.0.1 and a nonzero port".into());
    }
    let dir = PathBuf::from(std::env::var_os("LOCALAPPDATA").ok_or("missing local user profile")?)
        .join(format!("Genesis-Local-{}", address.port()));
    let revision = opt(options, "--revision")
        .ok_or("missing --revision")?
        .parse::<u64>()
        .map_err(err)?;
    if revision == 0 {
        return Err("--revision must be greater than zero".into());
    }
    let id = opt(options, "--id").ok_or("missing --id")?;
    let mut nonce = [0u8; 16];
    getrandom::fill(&mut nonce).map_err(|_| "request ID unavailable")?;
    let q = json!({"schema_version":1,"request_id":format!("{:032x}",u128::from_le_bytes(nonce)),"actor":"local-cli","session_id":id,"expected_revision":revision,"command":cmd});
    let credential = ipc_auth::load(&dir).map_err(|_| "private credential unavailable")?;
    transport::request(address, credential.expose_secret(), &q).map_err(err)
}
