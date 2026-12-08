# GENESIS desktop shell

World-first Tauri v2 + Svelte 5 + TypeScript + Vite shell. Current UI is intentionally disconnected: it contains no renderer, simulation session, world data, or fake telemetry. Session controls stay disabled until native session integration exists. `src/session.ts` defines the provisional typed binding contract; lifecycle values follow the Phase 1 session states.

## Prerequisites

- Node.js and npm
- Rust stable toolchain
- Tauri v2 platform prerequisites (Windows: Microsoft C++ Build Tools and WebView2 Runtime)

## Install and run (when ready)

From `desktop/app/`:

```sh
npm install
npm run tauri dev
```

Build frontend and desktop bundle:

```sh
npm run tauri build
```

`npm run build` checks Svelte and builds the frontend with Vite; verified successfully. Tailwind CSS v4 is wired through `@tailwindcss/vite` and imported from `src/styles.css`. Current viewport is an intentional disconnected shell: it contains no renderer, simulation session, world data, or fake telemetry. Session controls stay disabled until native session integration exists. This wave does not build Tauri native Rust.

## Ownership boundary

All files here belong to desktop app. Native session bridge and actual world viewport remain future work; no renderer, engine, CLI, daemon or shared API files modified.
