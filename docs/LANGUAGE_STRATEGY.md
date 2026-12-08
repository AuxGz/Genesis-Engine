# Language strategy

## Decision

- **Rust:** authoritative host/runtime. Own typed API, config, IDs, scheduling, validation, lifecycle, memory ownership, CLI/daemon and routing.
- **CUDA C++ / PTX:** private GPU compute. Own high-volume kernels and GPU-resident operations behind narrow checked ABI; not second public API.
- **Go:** target for low-frequency agent orchestration, MCP and agent CLI. Adopt incrementally through typed IPC; no simulation state, hot loop or duplicate physics. P0 implements List/Status, not replacement of the Rust adapters.
- **TypeScript/Svelte:** desktop presentation/control client via stable typed commands and bounded observations; never physics or canonical state.
- **Vulkan / shaders:** private rendering path, potentially wgpu/Vulkan or direct Vulkan as evidence dictates. Rendering must not gate headless execution.
- **Python/shell:** experiments, validation and developer tools, not production simulation authority.

## Rationale

Rust supplies one ownership/validation boundary around daemon, engine and clients. CUDA keeps high-volume work resident. Go is introduced at the low-rate experiment and agent boundary so its build, job orchestration and MCP lifecycle can evolve independently. It adds serialization and versioning costs; keeping the existing wire avoids changing both peers at once. UI languages stay presentational.

## Boundary rules

1. Rust defines canonical units, DTOs, errors, IDs/revisions, ordering and commit behavior.
2. CUDA receives validated bounded inputs and returns explicit status; Rust decides publication. Assert ABI widths/alignment and test.
3. Go is a replaceable client/adapter; no engine internals, pointers or mutable simulation state.
4. Renderer consumes committed bounded observations or proven private interop buffers; it does not drive simulation timing or mutate directly.
5. Keep graphics dependencies outside core/headless binary.

## Adoption criteria

Add language/runtime only for named requirement existing boundaries cannot meet. Require measurable/testable benefit, failure/rollback behavior, security review, deployment support and contract tests. These are target decisions, not proof every component exists.
