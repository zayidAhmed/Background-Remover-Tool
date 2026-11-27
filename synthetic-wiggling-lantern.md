# ImageForge: browser background remover (BiRefNet)

## Context
You want a free, public, professional-grade background remover that runs entirely in the visitor's browser, built on BiRefNet (MIT) and hosted on your cPanel server as static files (no backend, no database). The project folder `H:\Projects\Background Remover Tool` is empty, so this is a new build.

Research findings that shape the plan:
- The standard BiRefNet ONNX exports (`onnx-community/BiRefNet*-ONNX`) **don't run in browsers**: they run out of WASM memory, or WebGPU falls back to the CPU. Community graph-patched exports (same weights, rewritten graph, MIT) fix this. These are the ones to use.
- Hugging Face's CDN serves the files with `Access-Control-Allow-Origin: *` and byte-range support, so resumable downloads work even on a cross-origin-isolated page.
- Your dev PC (Ryzen 5 5600G, integrated Radeon graphics, 15 GB RAM) is a realistic low-to-mid target. Lite will be fast enough; Pro may be slow there.
- Caveat for the credits page: the weights are MIT, but BiRefNet's training data includes DIS5K, whose terms restrict commercial use of the dataset. The risk is lower for a free tool. This isn't legal advice.

## Confirmed decisions
- Name: **ImageForge**. Audience: **free public tool** (landing page + SEO + installable PWA).
- **Fully static**: HTML/JS/WASM + `.htaccess`. No PHP, no DB, no analytics, no cookies, and images never leave the device.
- Models load from the **Hugging Face CDN, pinned to an exact commit, with a SHA-256 check**, falling back to a **mirror on your cPanel** (`/models/`).

## Models (three quality tiers)
| Tier | Source repo @ commit | File | Size | Backend | Role |
|---|---|---|---|---|---|
| **Fast** (default) | `jiabins0303/birefnet-lite-1024-webgpu` @ `1ad01ce` | `onnx/model_fp16.onnx` | 115 MB | WebGPU | Auto-selected when WebGPU passes checks |
| **Pro** | `wonfy/BiRefNet-ONNX-webgpu` @ `041c6b2` | `onnx/model_fp16.onnx` | 520 MB | WebGPU | Opt-in "Pro quality" (full Swin-L BiRefNet), shown with size and time estimate |
| **Compatible** | `studioludens/birefnet-lite-512` @ `962e679` | `onnx/model_fp16.onnx` (98 MB), or `model.onnx` (192 MB) if fp16 fails on WASM | 98–192 MB | WASM (threads) | No WebGPU, mobile, or GPU failure fallback |

All three take ImageNet-normalised RGB NCHW input (1024² or 512²) and output single-channel **logits**, so the app applies a sigmoid. The SHA-256 hashes from the HF API are stored in `src/engine/models/manifest.ts`.

**Tier selection:** request a WebGPU adapter and check `maxStorageBuffersPerShaderStage ≥ 8` and that it isn't a fallback adapter. If that passes, use Fast; otherwise use Compatible. Pro is suggested once Fast has run in under ~4 s on that device. On a lost GPU device or out-of-memory error, drop down a tier automatically and show a toast.

## Processing pipeline (all in a Web Worker; UI never blocks)
1. **Decode**: `createImageBitmap(file, {imageOrientation:'from-image'})` handles EXIF rotation. HEIC goes through a lazily loaded `heic-to` chunk. Inputs are capped at about 50 MP (16 MP on mobile) with a clear message.
2. **Preprocess**: high-quality resize to the model resolution, ImageNet mean/std, Float32 NCHW.
3. **Inference**: ONNX Runtime Web 1.31 (WebGPU EP or multithreaded WASM EP), then sigmoid.
4. **HD edges (optional)**: for large images, re-run the model on up to 8 overlapping crops that contain uncertain edge pixels. Results are cosine-blended into the uncertain band, which recovers hair and fine detail beyond 1024 px.
5. **Edge-aware upscale**: a fast guided filter (He & Sun) computes coefficients at ≤2048 px with the colour image as guide, then applies them at full resolution in strips to keep memory bounded. Edges snap to real image edges instead of a blurry upscaled mask.
6. **Matte cleanup**: haze levels curve (smoothstep thresholds), speck removal (connected components), edge shift (erode/dilate), feather.
7. **Colour decontamination**: Blur-Fusion foreground estimation (Forte & Pitié 2021) on the edge band, in tiles. This removes the old background's colour fringe.
8. **Compose and export** on an `OffscreenCanvas` at full original resolution.

The raw model mask and the user's brush edits are stored separately, so moving a slider re-runs only steps 5–8, not the model.

## Features
- **Input**: drag-and-drop, paste (Ctrl+V), file picker, multi-file batch. JPG, PNG, WebP, AVIF, HEIC.
- **Editor**: before/after slider, side-by-side, mask view, checkerboard or solid preview, zoom/pan (wheel, pinch, space-drag), fit/100%.
- **Touch-up**: Restore/Erase brushes (size, hardness), an edge-aware "smart" brush (local guided filter so strokes snap to edges), undo/redo, keyboard shortcuts.
- **Edge controls**: smoothness, feather, shift edge, haze cleanup, remove specks, decontaminate colours.
- **Backgrounds**: transparent, colour (swatches, picker, EyeDropper API), gradients, custom image, blurred original ("portrait mode").
- **Effects**: drop shadow, ground/contact shadow, sticker outline (distance transform).
- **Canvas**: auto-crop to subject with padding, aspect presets (1:1, 4:5, 16:9, 9:16), marketplace presets (white 2000×2000, subject ~85%), custom size, centre subject.
- **Export**: PNG/WebP (alpha), JPG, mask-only PNG. Quality and size options, copy to clipboard, Web Share on mobile, batch ZIP (`fflate`, streamed).
- **Model manager**: tier picker, download progress with **resume** (Range requests into OPFS), streaming SHA-256 (`hash-wasm`), HF to mirror fallback, cached-size display and delete, "download for offline", `navigator.storage.persist()`.
- **System check panel**: WebGPU status, adapter, active backend, measured speed.
- **Local history**: recent jobs in IndexedDB (original + mask) with "clear all". Settings persist locally.
- **PWA**: installable and works offline after first use. The service worker caches the app shell and ORT WASM; models use the OPFS cache.
- **Accessibility**: full keyboard operation, ARIA live progress, focus management, reduced motion, AA contrast.

## Design direction
Swiss/International editorial with a **molten-ember accent**, matching the "forge" name.
- **Landing**: warm paper light theme with large Bricolage Grotesque display type, an asymmetric bento feature grid, and real before/after samples.
- **Editor workspace**: neutral graphite surfaces so photo colours read accurately (industry convention), with ember-orange for primary actions. While the model runs, a glowing "heat" scan line sweeps the image.
- **Fonts**: Bricolage Grotesque (display) and Geist (UI), self-hosted woff2 subsets, `font-display: swap`.
- Light and dark themes both designed on purpose. Tokens live in `src/styles/tokens.css`.

## Landing and SEO (static, crawlable)
- Landing markup lives in `index.html` so it's crawlable without JS. React mounts only the tool. The drop zone *is* the hero, with 4 sample images (product, hair portrait, pet, car) under a free licence (Unsplash/Pexels), credited.
- Sections: how it works, features bento, privacy ("never leaves your device"), use cases, FAQ.
- Extra pages: `privacy.html`, `terms.html`, `credits.html` (BiRefNet MIT, export authors, ORT, LGPL notice for HEIC, DIS5K note), `404.html`.
- SEO extras: meta/OG/Twitter, OG image, `WebApplication` and `FAQPage` JSON-LD, `sitemap.xml`, `robots.txt`, web manifest, favicons.
- Budgets: landing JS under 150 KB gzipped. ORT and WASM load only when the first image is dropped. Targets: LCP < 2.5 s, CLS < 0.1.

## Tech stack and structure
Vite 8, React 19, TypeScript (strict), zustand, CSS Modules plus tokens, `onnxruntime-web` (WASM self-hosted under `/ort/`), `fflate`, `hash-wasm`, `heic-to` (lazy), `vite-plugin-pwa`, Vitest with Testing Library, Playwright, ESLint and Prettier. No UI kit.

```
index.html  privacy.html  terms.html  credits.html  404.html
public/            .htaccess, fonts/, icons/, og/, samples/, robots.txt, sitemap.xml
src/
  main.tsx, app/ (App.tsx, store.ts)
  features/        upload/ editor/ adjust/ export/ models/ system/ batch/
  engine/          (framework-free, unit-tested)
    capabilities.ts            tier selection
    models/                    manifest.ts, downloader.ts, cache.ts
    inference/                 worker.ts, session.ts, preprocess.ts, protocol.ts
    matte/                     guidedFilter.ts, levels.ts, morphology.ts, islands.ts, blurFusion.ts, detailBoost.ts
    compose/                   background.ts, shadow.ts, outline.ts, crop.ts, export.ts
    decode/                    decode.ts
  styles/          tokens.css, global.css, typography.css
scripts/           fetch-models.mjs (download pinned models to deploy/models + verify SHA-256)
tests/e2e/         Playwright specs + fixtures
README.md          dev + cPanel deploy guide
```

## cPanel deployment (static)
- `npm run build` produces `dist/` with the app, `/ort/*.wasm`, `.htaccess`, sitemap and manifest. Upload it to `public_html` (or a subdomain folder) via File Manager zip-extract or FTP.
- `npm run models:fetch` downloads the three pinned models into `deploy/models/` with verified hashes. You upload them once to `public_html/models/` by FTP as the backup mirror.
- `.htaccess` contents:
  - HTTPS redirect.
  - **COOP `same-origin` + COEP `require-corp`**, which enables multithreaded WASM.
  - MIME types for `.wasm`, `.onnx` and `.webmanifest`.
  - Immutable long cache for hashed assets, WASM and models; no-cache for `index.html` and `sw.js`.
  - No compression on `.onnx`.
  - HSTS, nosniff, Referrer-Policy, Permissions-Policy.
  - CSP: `default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:; connect-src 'self' https://huggingface.co https://*.hf.co; img-src 'self' blob: data:; font-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'`.

## Build phases (each ends with something runnable)
0. **Scaffold + spike**: `git init`, Vite/React/TS, ORT worker. Load **each of the 3 models on this PC** (WebGPU and WASM), record timing and memory, and check the output on real photos. *Gate:* confirm the WASM dtype, whether Pro works on the iGPU, and the default tier. If any community export fails, reproduce its graph patch with a Python script (same approach as the model cards: constant-fold, split Concat/Split, GatherND to Gather, fp16 convert).
1. **Engine core (TDD)**: capabilities/tier selection, downloader (resume, verify, fallback, OPFS), preprocess, sigmoid, guided-filter upscale, PNG export. Milestone: drop a photo, get a full-resolution transparent PNG.
2. **Matte quality**: HD-edge tiles, Blur-Fusion decontamination, specks, shift/feather. A dev-only A/B page compares settings on a sample set.
3. **Editor UI**: workspace layout, viewport, compare slider, mask view, brushes, undo/redo, edge controls.
4. **Creative tools**: backgrounds, shadows, outline, crop/presets, export panel.
5. **App shell**: batch + ZIP, history, model manager, system check, PWA/offline, error and fallback flows.
6. **Landing + SEO + polish**: static landing, samples, FAQ, legal/credits pages, OG/schema/sitemap, both themes, responsive, a11y.
7. **Hardening + deploy kit**: coverage, e2e, Lighthouse, **code-reviewer + security-reviewer agents**, `.htaccess`, `models:fetch`, README deploy guide.

## Verification
- **Unit (Vitest), ≥80% coverage on `src/engine/`** with synthetic images:
  - guided filter preserves step edges
  - levels/morphology/islands behave correctly
  - Blur-Fusion recovers a known foreground from a synthetic composite
  - crop bounding box
  - tier-selection matrix
  - downloader resumes from a Range offset, rejects a SHA mismatch and falls back to the mirror
- **E2E (Playwright, Chromium)**: forced `?tier=compatible` (WASM) run: upload fixture, wait for result, export, then assert the PNG alpha (corner transparent, subject opaque). Also batch ZIP, offline reload, and keyboard-only flow.
- **Visual regression**: screenshots at 320/768/1024/1440 in light and dark.
- **Manual in the built-in browser on this PC (WebGPU)**: real hair, fur, product and glass photos. Time each tier, and check `crossOriginIsolated === true`.
- **Lighthouse** on the landing page against the budgets above. After deploy, check headers with `curl -I` against your domain.

## Risks and mitigations
- **Community exports are third-party with low download counts.** Pinned commit, SHA-256 check and your mirror protect availability. The Phase 0 spike validates them, and the Python re-patch fallback covers a failure.
- **Integrated-GPU speed and memory.** Fast is the default; Pro is opt-in with an estimate and auto-fallback.
- **WASM heap limits.** Only the 512 model runs on WASM.
- **Mobile Safari memory.** Compatible tier and a 16 MP cap.
- **HEIC decoder is LGPL.** Isolated lazy chunk with a licence notice.
- **DIS5K dataset terms.** Noted on the credits page.

## Out of scope (by your static choice)
Accounts, server-side processing, uploads, analytics, URL import (needs a server proxy), click-to-select objects (SAM). Each can be added later.
