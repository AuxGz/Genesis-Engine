use std::{
    env,
    fs::OpenOptions,
    io::Write,
    path::PathBuf,
    process::{Command, ExitCode},
    time::Instant,
};

fn main() -> ExitCode {
    let args: Vec<_> = env::args_os().skip(1).collect();
    let output = args
        .windows(2)
        .find(|p| p[0] == "-o")
        .map(|p| PathBuf::from(&p[1]));
    let start = Instant::now();
    let result = Command::new(env::var_os("GENESIS_BENCH_CLANG").unwrap())
        .args(&args)
        .status();
    let nanos = start.elapsed().as_nanos();
    let label = output
        .as_ref()
        .and_then(|p| p.file_name())
        .and_then(|p| p.to_str())
        .unwrap_or("unknown");
    let crate_name = env::var("CARGO_CRATE_NAME").unwrap_or_default();
    let row = format!(
        "{}\t{}\t{}\t{}\n",
        nanos,
        result.as_ref().is_ok_and(|s| s.success()),
        label,
        crate_name
    );
    if let Some(dir) = env::var_os("GENESIS_BENCH_LINK_DIR") {
        let path = PathBuf::from(dir).join(format!("{}.tsv", std::process::id()));
        if let Ok(mut file) = OpenOptions::new().create_new(true).write(true).open(path) {
            let _ = file.write_all(row.as_bytes());
        }
    } else if let Some(log) = env::var_os("GENESIS_BENCH_LINK_LOG") {
        if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(log) {
            let _ = file.write_all(row.as_bytes());
        }
    }
    match result {
        Ok(status) if status.success() => ExitCode::SUCCESS,
        _ => ExitCode::FAILURE,
    }
}
