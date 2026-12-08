mod batch;
#[cfg(windows)]
mod daemon;
#[cfg(windows)]
mod jobs;
#[cfg(windows)]
mod native_render_pipe;
mod transport;

use std::{path::PathBuf, process::ExitCode};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    #[cfg(windows)]
    if matches!(
        args.first().map(String::as_str),
        Some("serve" | "session" | "validate" | "metrics" | "particle" | "field" | "checkpoint")
    ) {
        return match daemon::invoke(&args) {
            Ok(v) => {
                println!("{v}");
                if v["ok"] == true {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::from(1)
                }
            }
            Err(msg) => failure(
                "INVALID_ARGUMENT",
                &msg,
                args.iter().any(|arg| arg == "--json"),
            ),
        };
    }
    if args.as_slice() == ["doctor", "--json"] || args.as_slice() == ["doctor"] {
        let report = genesis_engine::doctor();
        println!(
            "{}",
            serde_json::to_string(&report).expect("serialize doctor report")
        );
        if report.smoke_passed {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(2)
        }
    } else if args.first().is_some_and(|arg| arg == "run") {
        run_batch(&args[1..])
    } else {
        eprintln!(
            "usage: genesis doctor [--json] | genesis run --config FILE --ticks N [--validate] --json"
        );
        ExitCode::from(64)
    }
}

fn run_batch(args: &[String]) -> ExitCode {
    let mut config: Option<PathBuf> = None;
    let mut ticks: Option<u64> = None;
    let mut validate = false;
    let mut json_output = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--config" if i + 1 < args.len() => {
                i += 1;
                config = Some(PathBuf::from(&args[i]));
            }
            "--ticks" if i + 1 < args.len() => {
                i += 1;
                ticks = match args[i].parse::<u64>() {
                    Ok(n) if n > 0 && n <= 1_000_000 => Some(n),
                    _ => {
                        return failure(
                            "INVALID_ARGUMENT",
                            "--ticks must be between 1 and 1000000",
                            true,
                        );
                    }
                };
            }
            "--validate" => validate = true,
            "--json" => json_output = true,
            _ => {
                return failure(
                    "INVALID_ARGUMENT",
                    "unknown or incomplete run option",
                    json_output,
                );
            }
        }
        i += 1;
    }
    let (Some(config), Some(ticks)) = (config, ticks) else {
        return failure(
            "INVALID_ARGUMENT",
            "run requires --config FILE and --ticks N",
            json_output,
        );
    };
    if !json_output {
        return failure("INVALID_ARGUMENT", "offline run requires --json", false);
    }
    match batch::run(&config, ticks, validate) {
        Ok(result) => {
            println!("{}", result);
            ExitCode::SUCCESS
        }
        Err((code, message)) => failure(&code, &message, true),
    }
}

fn failure(code: &str, message: &str, json_output: bool) -> ExitCode {
    if json_output {
        println!(
            "{}",
            serde_json::json!({"schema_version":1,"request_id":"genesis-run","ok":false,"error":{"code":code,"message":message,"details":null,"retryable":false},"warnings":[]})
        );
    } else {
        eprintln!("{code}: {message}");
    }
    ExitCode::from(if code == "INVALID_ARGUMENT" { 65 } else { 70 })
}
