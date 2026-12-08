# GENESIS Go control plane — P0

This is a read-only Windows prototype. It talks directly to an existing `genesis serve` process via authenticated loopback TCP. The Rust binary continues to own sessions and all mutations. This binary does not launch a daemon, load CUDA, expose MCP tools, or duplicate a world.

From `control-plane/`, with Go 1.21+ (verified with Go 1.27.4):

```powershell
go test ./...
go vet ./...
go test -race ./...  # requires a supported C toolchain
go build -o ../target/genesis-go.exe ./cmd/genesis
../target/genesis-go.exe --connect 127.0.0.1:8765 list
../target/genesis-go.exe --connect 127.0.0.1:8765 status s1
```

Use the same Windows profile as the Rust daemon. The client derives the credential location from the validated port, checks both handles and the owner/DACL, then uses DPAPI; it does not accept credentials on its command line. Success writes one authenticated JSON envelope to stdout. Failures exit nonzero with a diagnostic on stderr. Linux/WSL credential loading is not implemented. A context timeout cancels the client exchange only; it does not cancel a Rust job.

From the repository root, pass specific builds and a writable scratch directory to the acceptance harness. It runs an isolated daemon, makes the fixture via Rust CLI, compares Go reads before and after Rust Step/Pause, checks stale revision rejection, then verifies the credential policy with disposable Windows filesystem fixtures:

```powershell
python -B tests/hybrid_go_daemon.py --rust <absolute-rust-genesis.exe> --go-client <absolute-genesis-go.exe> --scratch <existing-scratch-directory>
```

If a sandbox prevents Go from invoking packaged Git for VCS stamping, use `go build -buildvcs=false ...` and record the source commit separately. See [IPC protocol](../docs/IPC_PROTOCOL.md) for limits and [status](../docs/STATUS.md) for actual evidence.
