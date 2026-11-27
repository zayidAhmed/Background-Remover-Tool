# Phase 0 model spike (2026-11-27)

Machine: AMD Ryzen 5 5600G (12 threads), integrated Radeon Vega 7 (`gcn-5`), 15 GB RAM,
Chromium (Claude desktop browser pane). Page cross-origin isolated (COOP/COEP), so WASM
ran with 8 threads. Image: `dev/fixtures/portrait-hair.jpg`. Reproduce with
`/dev/spike.html?auto=<tier>:<backend>&image=<file>[&profile=1]` on `npm run dev`.

| Tier | Backend | Session create | First run | Warm run | Notes |
|---|---|---|---|---|---|
| compatible (fp16, 512) | wasm | 13.2 s | 4.4 s | **3.6 s** | fp16 weights converted at load |
| compatible-fp32 (512) | wasm | 5.3 s | 4.4 s | **3.8 s** | 2× download, faster load |
| compatible (fp16, 512) | webgpu | 10.7 s | 11.8 s | 6.1 s | unpatched graph, slower than WASM |
| fast (lite fp16, 1024) | webgpu | 7.7–17 s | 20.3 s | 15.7 s | 780 of 4,978 nodes fall back to CPU |
| pro (full fp16, 1024) | webgpu | 6.6 s | 24.9 s | 21.2 s | all 5,964 nodes on WebGPU |

WebGPU adapter: vendor `amd`, `shader-f16` supported, `maxStorageBuffersPerShaderStage` 16,
`maxBufferSize` 2 GB, not a fallback adapter.

## Findings

1. **All three tiers produce clean mattes**; hair outline preserved, logits in roughly [-22, 35].
2. **Compatible must always run on WASM** (WebGPU is slower for that unpatched graph).
   Desktop uses the fp32 file (session create 5 s vs 13 s); mobile uses fp16 (half the download).
3. **The Fast export's CPU fallbacks are the deformable-conv index maths** (`Cast`, `Mul`, `Add`,
   `Reshape`, `Clip`, `Concat` around 80 `GatherND`→`Gather` rewrites), done in int64, which the
   WebGPU EP doesn't run. The Pro export does that maths in float/int32 and is fully on GPU.
   Re-patching Fast the same way should remove the GPU↔CPU round trips.
4. **On integrated GPUs, the CPU path is the fastest tier.** Tier selection needs a short GPU
   micro-benchmark rather than "WebGPU available → Fast".
5. Vite dev rewrites dynamic imports of `/public` files, so ORT must load its runtime files from
   its own package (no `wasmPaths` override); Vite bundles them at build time.
6. WebGPU session creation (shader compilation) costs 7–17 s per page load on this iGPU, so the
   app should pre-warm the session as soon as a cached model exists.
