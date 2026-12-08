# GENESIS Go control plane — experimental

This Windows prototype talks directly to an existing `genesis serve` via authenticated loopback TCP. Rust owns all committed state. The Go CLI supports List, Status, limited Step and Pause. The stdio server exposes List and Status by default, and offers Step/Pause only with explicit `--allow-mutations`. Neither binary starts a daemon, loads CUDA, or owns a world.

From `control-plane/`, with Go 1.25+ (verified with Go 1.27.4):

```powershell
go test ./...
go vet ./...
go test -race ./...  # requires a supported C toolchain
go build -o ../target/genesis-go.exe ./cmd/genesis
../target/genesis-go.exe --connect 127.0.0.1:8765 list
../target/genesis-go.exe --connect 127.0.0.1:8765 status s1
go build -o ../target/genesis-mcp.exe ./cmd/genesis-mcp
```

An explicit CLI step is `genesis-go --connect 127.0.0.1:8765 step s1 REVISION TICKS`; Pause is `pause s1 REVISION`. `TICKS` is 1–100 and the expected revision must match Rust. No automatic retry. If a connection fails or times out, check committed status before attempting another mutation. A deadline bounds the network exchange, not local credential loading or execution already admitted by Rust; Pause is not job cancellation.

The Go CLI also supports `job-start ID REVISION TICKS`, `job-status JOB_ID` and `job-cancel JOB_ID`. The Rust daemon owns progress and cancellation at safe boundaries. The CLI prints one bounded job object with exact decimal job ID/tick fields. For MCP, pass both `--allow-mutations` and `--allow-jobs` to expose `session_job_start`, `session_job_status`, and `session_job_cancel`. Job IDs are canonical decimal strings. Closing the MCP process does not cancel a daemon-owned job; restart the MCP client and query the same job ID. No automatic retries or job-restart persistence are implied.

Use the same Windows profile as the daemon. The client derives the location from the validated port, opens each component relative to a checked directory handle, rejects filesystem reparse points, and checks the owner and single protected owner-rights ACE on the credential directory and file before using DPAPI. There is no credential CLI flag. This assumes a trusted process environment and Windows local-drive mapping; the hardened prototype still needs independent pre-publication review. No Linux/WSL credential support. The MCP path rejects daemon response payloads above 64 KiB before reading their body.

From the repository root, pass specific builds and a writable scratch directory to the acceptance harness. It runs an isolated daemon, makes the fixture via Rust CLI, compares Go reads before and after Rust Step/Pause, checks stale revision rejection, then verifies the credential policy with disposable Windows filesystem fixtures:

```powershell
python -B tests/hybrid_go_daemon.py --rust <absolute-rust-genesis.exe> --go-client <absolute-genesis-go.exe> --scratch <existing-scratch-directory>
python -B tests/hybrid_go_mcp.py --rust <rust-exe> --go-mcp <mcp-exe> --go-cli <go-cli-exe> --scratch <directory> --require-mutations
python -B tests/hybrid_go_jobs.py --rust <rust-exe> --go-cli <go-cli-exe> --scratch <directory>
python -B tests/hybrid_go_mcp.py --rust <rust-exe> --go-mcp <mcp-exe> --scratch <directory> --require-mutations --require-jobs
```

If a sandbox prevents Go from invoking packaged Git for VCS stamping, use `go build -buildvcs=false ...` and record the source commit separately. See [IPC protocol](../docs/IPC_PROTOCOL.md) for limits and [status](../docs/STATUS.md) for actual evidence.

The Go library also supports `Create` from a trusted JSON fixture, revision-checked `CloseSession` and `CheckpointSave`, and basename-only `CheckpointRestore`. They are not registered as Go CLI commands or MCP tools. To run the real Windows/CUDA integration test from `control-plane/`, set `GENESIS_TEST_CLI_EXE` and `GENESIS_TEST_SCRATCH` to absolute paths and run `go test -tags genesis_integration -run '^TestRustCUDALifecycle$' -count=1 -v .`.
