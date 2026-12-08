# ADR 0006: CUDA–Vulkan interop feasibility (M6)

- Status: feasibility established; shared-resource proof pending
- Scope: Windows-native isolated probe only; no production renderer decision
- Environment checked: 2026-12-06

## Decision

Continue with direct Vulkan (`ash`) plus CUDA external-resource interop for the next spike. Actual installed stack exposes the necessary opaque Win32 external buffer memory and semaphore capabilities on the same physical adapter. This is stronger than extension-name enumeration, but is **not** proof of CUDA import, shared writes, synchronization, or rendering. Do not claim zero-copy yet.

## Evidence collected

Native target is `x86_64-pc-windows-gnullvm`; `rustc +stable-x86_64-pc-windows-gnullvm -Vv` reports Rust 1.100.1, LLVM 23.1.5. `nvidia-smi -q`: Windows WDDM, NVIDIA driver 610.88, RTX 4050 Laptop GPU, UUID `<local GPU UUID omitted>`, 4437 MiB free / 6141 MiB total at probe time. CUDA 13.3 reported by driver.

`vulkaninfo --summary` sees NVIDIA discrete device, Vulkan 1.4.341, driver 610.88, UUID `b50b0c74-9c26-a8c4-c604-a19e6804876f` (matches CUDA UUID). It prints loader warnings about a missing TikTok LIVE Studio layer JSON and registry lookup, plus OBS layer API 1.3 lower than requested 1.4; enumeration still succeeds.

Standalone Rust `ash` probe at `experiments/m6` uses Vulkan physical-device API queries, not just extension enumeration. Run:

```sh
cargo +stable-x86_64-pc-windows-gnullvm run --locked --manifest-path experiments/m6/Cargo.toml --target x86_64-pc-windows-gnullvm
```

Result: same NVIDIA adapter UUID; extensions include `VK_KHR_external_memory`, `VK_KHR_external_memory_win32`, `VK_KHR_external_semaphore`, `VK_KHR_external_semaphore_win32`, `VK_KHR_timeline_semaphore`; external buffer query for `OPAQUE_WIN32` returns `EXPORTABLE | IMPORTABLE`; external semaphore query for `OPAQUE_WIN32` returns `EXPORTABLE | IMPORTABLE`. Unified queue family 0 reports GRAPHICS | COMPUTE | TRANSFER. Probe compiled and exited 0.

## What remains unproven

No Vulkan device/resources allocated, no Win32 NT handles exported/imported, no CUDA external memory or semaphore import, no CUDA kernel write into imported mapping, no Vulkan draw, and no GPU trace/copy-counter evidence. Thus no zero-copy claim. `vulkaninfo` warnings may complicate validation-layer setup, but not a demonstrated interop blocker.

## Next experiment

Build minimal standalone proof in this isolated crate: select Vulkan device by UUID matching CUDA device UUID; create small exportable Vulkan storage/vertex buffer with `VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT`, dedicated allocation if required; query `vkGetPhysicalDeviceExternalBufferProperties` for the exact buffer usage/handle type. Export NT handle with `vkGetMemoryWin32HandleKHR`; import via CUDA driver/runtime external memory (`cudaImportExternalMemory`/mapped buffer), ensuring exact size/offset and correct dedicated flag. CUDA kernel writes distinctive position pattern into imported pointer. Signal exportable opaque Win32 semaphore from CUDA; wait in Vulkan before a minimal vertex fetch/draw (and reverse ownership before reuse). Explicitly close exported NT handles per CUDA/Vulkan ownership rules and destroy imported mappings only after work completion. Verify rendered pattern plus a small bounded debug readback of the same imported Vulkan buffer. Capture Nsight Systems GPU trace or equivalent confirming no host staging/copy. If import fails, preserve exact CUDA/Vulkan error, selected handle type, allocation flags/size/alignment and driver version as reproducible blocker.

## References

- NVIDIA CUDA Programming Guide, CUDA interoperability: https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/graphics-interop.html
- Vulkan external resource sharing: https://docs.vulkan.org/tutorial/latest/ML_Inference/Third_Party_Libraries/07_gpu_resource_sharing.html
