# Agent-first control plane — proposed v1 contract

All commands and responses below are design examples, not existing executables. Implement and test them during Phase 1. The protocol is independent of the renderer and external LLM provider.

## Architecture

`Hermes -> genesis mcp (stdio) -> local IPC -> genesis serve -> typed command queue -> Rust engine -> CUDA`

`genesis CLI -> local IPC -> same daemon and command queue`

`genesis run --config ...` may own a private engine for CI/offline batch work. The future GUI uses the same command layer, either in process or over local IPC. No client owns a duplicate simulation state.

One long-lived daemon owns the GPU context and worlds. The MCP stdio process is a thin bridge: restarting Hermes or its MCP adapter must not reset the daemon's world. Default Phase 1 daemon supports one active GPU-heavy job at a time; separate sessions can be stored or loaded subject to preflight budget. Do not duplicate the VRAM pool per agent. Transport: Windows named pipe or authenticated loopback TCP; choose the simplest tested implementation and record the decision. If TCP is used, bind loopback only and require a generated local token stored with restrictive permissions; no public bind by default. For remote/WSL Hermes, use an explicitly secured forwarding setup after testing, not an assumed localhost/pipe mapping. All file operations are confined to a configured project run root. No arbitrary OS shell command tool.

## Command conventions
- Versioned JSON DTOs with input validation, no non-finite numbers, explicit units. Represent u64 ticks/IDs as decimal strings at JSON/JS boundaries to preserve precision; schema version, bounded counts and revisions may use safe integers.
- Every request has request_id; mutations also carry session_id, expected_revision where meaningful, and an audit actor/source. Server increments revision on committed mutations. Reject stale writes with CONFLICT; do not retry destructive mutations automatically. Session creation gets its own ID. Request IDs used for safe deduplication of retried mutations where implemented; document limits.
- Read results reflect committed tick state. Mutating commands serialize at tick boundaries. Read-only snapshots can be served concurrently if safe. No raw GPU memory pointers or full-state dump by default.
- Structured result: {"schema_version":1,"request_id":"r1","ok":true,"session_id":"s1","revision":3,"tick":"1000","data":{...},"warnings":[]}. Errors: same envelope with ok=false and error {code,message,details,retryable}; never return fictional state.
- Error codes: INVALID_ARGUMENT, UNKNOWN_SESSION, STALE_ENTITY, CONFLICT, BUSY, UNSUPPORTED, OUT_OF_MEMORY, GPU_UNAVAILABLE, GPU_ERROR, CORRUPT_CHECKPOINT, VERSION_MISMATCH, IO_ERROR, LIMIT_EXCEEDED, CANCELLED, INTERNAL. Transport failures must not imply command rollback; inspect status before retry.
- Tool output budgets: default at most 100 records, configurable bounded max; sample/aggregate fields instead of entire grid. Result includes unit, count, selection method, truncation flag, and cursor if paginated. Large artifacts are saved inside run root and returned as relative path + checksum, never massive base64 or tensors in LLM context.
- Bounded runs use max_ticks and optional max_wall_ms, stop only at safe tick boundaries; report actual committed ticks, stop_reason, sim seconds, measured wall seconds, validation warnings. Long runs use a cancellable job handle only if implemented; baseline may be synchronous bounded batches. No promise of hard real-time cancellation inside GPU kernels. Agent can call repeated batches. Mutating operations require explicit user intent/approved experiment rules; record intervention in log.

## Required Phase 1 tools
Tool names shown are the server names; Hermes may namespace them. Parameter definitions are illustrative; implement JSON Schema and use `rmcp` typed parameters/output where compatible.

| Tool | Required inputs | Meaning / output |
|---|---|---|
| engine_capabilities | none | version, supported commands, features, units, precision modes, limits |
| engine_doctor | none | target adapter, SM, CUDA/driver versions, free/total memory, backend and blockers |
| session_create | config object | create seeded paused/READY world; return ID, revision, resolved config |
| session_list | limit, cursor optional | bounded summaries |
| session_status | session_id | tick/time, state, revisions, counts, metrics, last error |
| session_step | session_id, expected_revision, ticks | advance exact bounded ticks or explicit partial result |
| session_run | session_id, expected_revision, max_ticks, max_wall_ms optional | bounded experiment batch |
| session_pause | session_id | request stop at safe boundary; return state or pending flag |
| session_close | session_id, expected_revision | release world resources; no implicit file deletion |
| particle_spawn | session_id, expected_revision, explicit bounded fixture params | inert particles, not living cells; validate mass/radius/positions |
| particle_inspect | session_id, entity_id | position, velocity, mass, radius, flags, current tick |
| particle_query | session_id, region, limit, cursor optional | bounded spatial sample with IDs |
| field_summary | session_id, field, region optional | total amount, min/max/mean, negative count, units |
| field_sample | session_id, field, positions (bounded) | sample values in explicit units |
| field_transfer | session_id, expected_revision, field, region, signed amount, reason | audited addition/removal, never negative inventory |
| environment_set | session_id, expected_revision, supported parameter, value, reason | imposed temperature/light/flow changes only as supported |
| session_validate | session_id, checks optional | invariant results, observed error, tolerance, pass/fail/blocked |
| checkpoint_save | session_id, name | relative checkpoint artifact, tick, manifest and checksum |
| checkpoint_restore | checkpoint_id/path within root | new session by default; preserve source, no implicit overwrite |
| benchmark_run | scenario, bounded ticks, repeats, precision profile | isolated measured run; never mutates user session by default |
| metrics_get | session_id | GPU allocation, tick throughput, field/particle counts, timings, transfer bytes |

No organism, neuron, or genome inspection tool should appear as supported in Phase 1. Reserve future names in docs only: organism_inspect, genome_get, neural_graph, lineage_query, experiment_compare. Capability discovery lists actual support, never fake empty successes.

## CLI target commands

```powershell
# after implementation; exact names are the contract, not commands that work today
cargo build --release
./target/release/genesis.exe doctor --json
./target/release/genesis.exe serve --listen 127.0.0.1:8765 --run-root ./runs
# separate terminal, token via local protected configuration
./target/release/genesis.exe session create --config ./experiments/phase1-aquatic.json --json
./target/release/genesis.exe session status --id <session-id> --json
./target/release/genesis.exe session step --id <session-id> --revision 1 --ticks 1000 --json
./target/release/genesis.exe session job-start --id <session-id> --revision <revision> --ticks 1000 --json
./target/release/genesis.exe session job-status --job-id <job-id> --json
./target/release/genesis.exe session job-cancel --job-id <job-id> --json
./target/release/genesis.exe field summary --id <session-id> --field tracer --json
./target/release/genesis.exe validate --id <session-id> --json
./target/release/genesis.exe checkpoint save --id <session-id> --revision <revision> --name baseline --json
./target/release/genesis.exe checkpoint restore --checkpoint <checkpoint-id> --json
./target/release/genesis.exe benchmark --scenario particles-100k --ticks 1000 --repeats 3 --json
```

On Windows, `job-start` registers one asynchronous job on the daemon's GPU and returns its decimal-string ID. The daemon executes ordinary one-tick `Step` commands between queued requests. Status reports committed progress as `confirmed_ticks`; `job-cancel` stops at a tick boundary without undoing committed ticks or changing session lifecycle. While a job is active, use `job-cancel` rather than session Pause; conflicting session writes and synchronous Step/Run requests return `BUSY`. Job records are daemon-local, not checkpointed, and only the latest 64 terminal jobs are retained. Poll status from another CLI process; the originating process need not stay connected. Job controls are not yet exposed by GUI or MCP.

Offline CI mode (planned): `genesis run --config experiments/phase1-aquatic.json --ticks 1000 --validate --json`. Use exit 0 for successful execution and requested validation pass, nonzero for invalid input, backend failure, validation failure or disallowed partial results; define specific stable exit codes in implementation. Human-friendly output may be available, but `--json` stdout is one valid JSON document. Logs on stderr. MCP stdout is protocol only.

## Hermes registration

Official Hermes CLI supports `hermes mcp add <name> --command CMD --args ...` and `hermes mcp test <name>`. Verify against installed `hermes mcp --help`. After the executable exists and daemon is running, use an absolute executable path in the OS where Hermes runs. Example PowerShell (replace the path; no real installation performed by this pack):

```powershell
hermes mcp add genesis --command "C:/Projects/genesis/target/release/genesis.exe" --args mcp --connect 127.0.0.1:8765
hermes mcp test genesis
```

Use the project's local credential config/env mechanism; never include secrets in repository or tool arguments if avoidable. In WSL or a remote Hermes environment, validate reachability and platform path; a Windows path may not be executable there. Use stdio first; remote Streamable HTTP MCP is optional future work with authentication, transport security and explicit exposure controls. MCP SDK: official Rust `rmcp` with stdio transport, version pinned after compatibility check. Do not invent a custom MCP framing. Prefer the verified installed Hermes CLI registration command above instead of maintaining a second static YAML configuration example.

## Agent experiment workflow (acceptance)
1. Discover capabilities and check GPU doctor. If CUDA unavailable, report BLOCKED.
2. Create a new isolated world from the supplied fixture; record ID, seed, config hash and revision.
3. Read tracer baseline amount and status. Run bounded 1000-tick experiment. Validate mass, positivity, finite state, bounds and tick count. Report actual values.
4. Save a checkpoint; restore into a new session, compare state summaries and continuation using deterministic mode/tolerances. Do not confuse aggregate equality with exact state equality.
5. Apply an audited tracer addition or temperature change in the restored session; check the ledger and validate. Attempt stale revision and verify conflict without mutation.
6. Run a bounded isolated benchmark only if resource budget allows. Capture JSON output and code commit. Close temporary sessions without deleting artifacts.

Agents may write scripts using CLI JSON or typed local RPC for bulk sweeps rather than making thousands of model tool calls. A model should inspect aggregate metrics, selected entities, and failed invariants; never receive every cell/voxel every tick. GUI later subscribes to the same summaries and native render buffers.
