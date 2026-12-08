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

Use the same Windows profile as the daemon. The client derives the location from the validated port, checks both credential handles, owner and protected DACL representation, then uses DPAPI. There is no credential CLI flag. Current path opens reject a reparse point on each final handle, but do not anchor child lookup to the opened directory or prove trust of all ancestors. Use only a trusted local profile; credential containment hardening remains a publication blocker. No Linux/WSL credential support.

From the repository root, pass specific builds and a writable scratch directory to the acceptance harness. It runs an isolated daemon, makes the fixture via Rust CLI, compares Go reads before and after Rust Step/Pause, checks stale revision rejection, then verifies the credential policy with disposable Windows filesystem fixtures:

```powershell
python -B tests/hybrid_go_daemon.py --rust <absolute-rust-genesis.exe> --go-client <absolute-genesis-go.exe> --scratch <existing-scratch-directory>
python -B tests/hybrid_go_mcp.py --rust <rust-exe> --go-mcp <mcp-exe> --go-cli <go-cli-exe> --scratch <directory> --require-mutations
```

If a sandbox prevents Go from invoking packaged Git for VCS stamping, use `go build -buildvcs=false ...` and record the source commit separately. See [IPC protocol](../docs/IPC_PROTOCOL.md) for limits and [status](../docs/STATUS.md) for actual evidence.
