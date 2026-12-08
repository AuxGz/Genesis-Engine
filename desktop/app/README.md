# GENESIS desktop shell

Tauri v2 + Svelte 5 + TypeScript desktop client for the Rust daemon. On Windows, the UI reads and controls a real daemon-owned session. The visible particle viewport is a bounded, CPU-staged observation, not the final native CUDA–Vulkan renderer. The optional native child surface is diagnostic only.

## Prerequisites

- Node.js and npm
- Rust stable toolchain
- Tauri v2 platform prerequisites (Windows: Microsoft C++ Build Tools and WebView2 Runtime)

## Build and connect

From `desktop/app/`:

```sh
npm install
npm run tauri dev
```

Build frontend and desktop bundle:

```sh
npm run tauri build
```

`npm run build` checks Svelte and builds Vite. The verified native development build uses `cargo +stable-x86_64-pc-windows-gnullvm build --locked --manifest-path desktop/app/src-tauri/Cargo.toml --bin genesis-desktop` from the repository root, with LLVM-MinGW `clang`. Pass the absolute Rust CLI path in `GENESIS_CLI_PATH` and the running daemon's `127.0.0.1:<port>` in `GENESIS_DAEMON_ADDR`. Run both under the same Windows profile so DPAPI can load the daemon credential.

## Ownership boundary

The daemon remains authoritative. `read_viewport_snapshot` returns a versioned SI observation with canonical string tick/revision, session ID, Cartesian bounds, stable entity handles, truncation, and up to 100 sphere records. The Rust adapter rejects incompatible, mismatched or stale replies before handing them to Svelte. The WebView uses a 2D projection of the 3D positions, not a native 3D draw. Closing Tauri does not close the daemon.

Run `tests/desktop_session_status.py` with the exact binaries in `GENESIS_TEST_CLI_EXE` and `GENESIS_TEST_DESKTOP_EXE`, plus project-local `TMPDIR`. Optional `GENESIS_TEST_SCREENSHOT` captures the isolated test WebView through a temporary loopback DevTools endpoint; it does not enable debugging in normal app startup. That image demonstrates staged presentation only. No CPU position staging is allowed in the separate path claimed as zero-copy.
