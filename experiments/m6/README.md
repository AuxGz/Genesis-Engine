# M6 native viewport readiness

Scope: isolated readiness evidence only. No renderer, fake particles, dashboard, status edits, or engine/API changes. Target: native `x86_64-pc-windows-gnullvm`.

## Approved visual direction

Repository specifies a world-first aquatic volume with actual inert particles, rendered natively; GUI must use same authoritative session as CLI/MCP. It does not specify colors, lighting, camera composition, or branded visual treatment. No approved visual design/mockup was found, so this note adds none.

## Existing probe and reproduced result

Run from repository root:

```sh
cargo +stable-x86_64-pc-windows-gnullvm run --locked --manifest-path experiments/m6/Cargo.toml --target x86_64-pc-windows-gnullvm
```

Reproduced successfully on 2026-12-06; exit 0. The existing standalone Rust `ash` probe loaded `nvcuda.dll`; CUDA symbols for device UUID, external-memory import/map, semaphore import/signal/wait/destroy were present. `cuInit=0`, `cuDriverGetVersion=13030`. Vulkan enumerated NVIDIA GeForce RTX 4050 Laptop GPU, UUID `b50b0c749c26a8c4c604a19e6804876f`, Vulkan 1.4.341. Same CUDA/Vulkan adapter UUID. Queue family 0 supports graphics, compute, transfer. Vulkan queried `OPAQUE_WIN32` external buffer and semaphore: both returned `EXPORTABLE | IMPORTABLE`.

Initial capability probe did not allocate or share resource. Follow-up source now allocates a host-visible/coherent 4096-byte Vulkan external buffer, imports/maps it in CUDA, writes a bounded 64-byte marker, signals an exported opaque semaphore, then submits Vulkan wait + `vkCmdCopyBuffer` into a host-visible staging buffer and checks copied bytes. Diagnostic proves Vulkan consumption by copy only; no draw or zero-copy claim. Parent runs native GPU probe. No build/GPU run performed here.

## Real-state viewport route

Use a separate native renderer/client as a consumer of the existing session; do not create visualization-owned simulation state or per-frame CPU particle copies. Current source confirms session-owned CUDA `ParticleArena` and real GPU state. `ParticleArena::read_position` / `read_velocity` exist, but belong to internal engine implementation and are per-handle explicit inspection helpers, not a stable viewport streaming contract. Public API documentation names `particle_inspect` and bounded `particle_query`, but source search found no implemented query/inspect command in `genesis-engine`/CLI. Existing public spawn and supported motion paths do not provide bulk viewport snapshots.

Before viewport integration, define and implement a versioned typed observation contract on the authoritative owner/session boundary: bounded batch/cursor or snapshot sequence, stable entity IDs, positions/radii and coordinate/unit metadata, committed tick/revision, explicit max result size, truncation/continuation semantics, and stale/closed-session errors. Define mutation/query serialization against committed boundaries. Keep snapshot reads explicit and bounded; do not make per-frame CPU readback the rendering path. For zero-copy path, first prove external Vulkan buffer allocation imported by CUDA, CUDA write from actual arena positions (no fabricated values), semaphore ownership round-trip, Vulkan vertex fetch/draw, plus copy/transfer evidence. Until then, headless session remains source of truth and renderer path is blocked.

## Readiness verdict: PARTIAL

- Adapter/driver APIs and matching adapter verified on native target; useful foundation for the next isolated interop experiment.
- Smallest real-data route: session owner → future bounded typed particle snapshot API → renderer; API prerequisite is not currently implemented/stable.
- Measured blocker: no actual shared allocation/synchronization/draw evidence, and no implemented public bounded particle query for viewport data. Therefore native viewport cannot yet be connected to genuine live particle state without introducing an unapproved private interface or CPU staging path.
- Next experiment: implement the minimal M6 Vulkan export + CUDA import/map + shared semaphore round-trip in this isolated crate, writing actual positions only after the engine observation contract is agreed. Then add draw and trace. Keep M8 client work behind stable query/session contracts.
