# Research and implementation references

These references motivate model choices; they do not validate GENESIS itself. No simulation or hardware benchmark has been run in preparing this plan. Consult current installed toolchain documentation before implementation.

## Scientific foundations
- PhysiCell, Ghaffarizadeh et al. (2018): https://doi.org/10.1371/journal.pcbi.1005991 — individual 3D cell mechanics and separate schedules for mechanics/biology/diffusion.
- BioFVM, Ghaffarizadeh et al. (2016): https://pmc.ncbi.nlm.nih.gov/articles/PMC4824128/ — finite-volume diffusive transport; GENESIS Phase 1 uses a simpler explicit conservative stencil with a stability bound, not a full BioFVM port.
- Dylan Cope, Real-time Evolution of Multicellularity with Artificial Gene Regulation (2023): https://arxiv.org/abs/2305.12249 — developmental control, construction costs, cellular specialisation and adhesion.
- Kooijman et al., From molecules to ecosystems through dynamic energy budget models (2000): https://doi.org/10.1111/j.1365-2656.2000.00448.x — reserve, assimilation, maintenance, growth and reproduction; GENESIS is DEB-inspired, not an exact implementation.
- Macklin, Müller, Chentanez, XPBD (2016): https://doi.org/10.1145/2994258.2994272 — compliance-based constraints; later tissue physics.
- Random123 / Salmon et al. (2011): https://random123.com/ — counter-based RNG and Philox; deterministic draw identity independent of execution order if keys are stable.

## Technical foundations
- Hermes Agent MCP guide: https://github.com/NousResearch/hermes-agent/blob/main/website/docs/user-guide/features/mcp.md — local stdio servers and tool discovery.
- Hermes CLI reference: https://github.com/NousResearch/hermes-agent/blob/main/website/docs/reference/cli-commands.md — `hermes mcp add` / `test`; check installed version.
- Official MCP Rust SDK: https://github.com/modelcontextprotocol/rust-sdk — rmcp and stdio transport.
- MCP tools and transport specification: https://modelcontextprotocol.io/specification/2025-11-25/server/tools and https://modelcontextprotocol.io/specification/2025-11-25/basic/transports — structured tools and stdio; negotiate protocol version supported by installed SDK/client.
- cudarc driver wrappers: https://docs.rs/cudarc/latest/cudarc/driver/index.html — Rust CUDA driver access and ownership.
- CUDA best practices: https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/ — coalesced access, memory bandwidth and allocation pools.
- CUDA graphics interop: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/graphics-interop.html — external Vulkan memory/semaphore sharing, adapter identity and ownership.
- Compute Sanitizer: https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/ — memory, initialization, synchronization and shared-memory race diagnostics.
- Tauri frontend commands: https://v2.tauri.app/develop/calling-rust/ and https://v2.tauri.app/develop/calling-frontend/ — future TypeScript control plane and telemetry channels, not direct CUDA interop.
