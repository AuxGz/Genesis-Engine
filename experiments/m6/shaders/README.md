# M6 fixture shaders

Reproducible WGSL-to-SPIR-V generator, pinned to Naga 24.0.0. `vertex.spv` accepts `@location(0) vec2<f32>` and writes `(x,y,0,1)` clip position. `fragment.spv` writes opaque orange `(1, 0.5, 0, 1)`.

From repository root, native build command:

```sh
cargo +stable-x86_64-pc-windows-gnullvm run --manifest-path experiments/m6/shaders/Cargo.toml --locked -- experiments/m6/shaders
```

Generator validates WGSL and selects `vs_main` / `fs_main` explicitly. Generated outputs are checked in for parent pipeline integration.
