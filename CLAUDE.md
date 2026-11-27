# ImageForge — project guide

> **Maintenance rule (always follow).** This file is the single source of truth for how the
> project works. Whenever you change anything in this repository — code, behaviour, UI,
> dependencies, config, file layout, scripts, deployment, models, or known issues — update the
> affected sections of this guide **in the same change**, and add a dated line to the
> [Changelog](#changelog) at the bottom. If a change makes something here wrong, fix it; if it
> adds something a future session would need to know, document it. Do this before reporting
> the task as done, and mention in your reply that the guide was updated. Keep entries
> factual and short; remove information that is no longer true rather than piling on.

## 1. What this is

ImageForge is a free, public, professional-grade **background remover that runs entirely in the
visitor's browser**, built on **BiRefNet** (MIT) via ONNX Runtime Web. It is deployed as
**static files on a cPanel host** (no backend, no database, no PHP).

Hard product constraints — do not break these without the owner's explicit say-so:

- **Images never leave the device.** No uploads, no analytics, no cookies, no third-party scripts.
- **Fully static.** HTML/JS/WASM + `.htaccess`. Only outbound requests: model files from the
  Hugging Face CDN (pinned commit + SHA-256), falling back to the owner's own mirror `/models/`.
- **Cross-origin isolated** (COOP `same-origin` + COEP `require-corp`) so multithreaded WASM works.
- **CSP (planned for `.htaccess`)**: `default-src 'self'; script-src 'self' 'wasm-unsafe-eval';
worker-src 'self' blob:; connect-src 'self' https://huggingface.co https://*.hf.co;
img-src 'self' blob: data:; font-src 'self'; object-src 'none'; base-uri 'self';
frame-ancestors 'none'` → **no inline scripts**, no CDN assets, fonts self-hosted.
- **Landing JS budget < 150 KB gzipped** (currently ~84 KB). ONNX Runtime, the studio, fflate
  and heic-to must stay lazy-loaded; never import them (directly or transitively) from
  `src/main.tsx`'s eager graph.

The original full plan is in `synthetic-wiggling-lantern.md` (phases, features, risks).
Model research and measurements are in `docs/SPIKE.md`.

## 2. Commands

```bash
npm install
npm run dev            # copies ORT runtime to public/ort, starts Vite on :5173 (COOP/COEP on)
npm run build          # copy ORT + tsc --noEmit + vite build → dist/
npm run preview        # serve dist/ with isolation headers
npm run typecheck
npm test               # vitest (unit)            npm run test:watch
npm run coverage       # thresholds on src/engine: 80% lines/functions/statements, 75% branches
npm run lint           # eslint (0 errors expected; 2 console warnings in dev/spike-worker.ts are fine)
npm run format         # prettier (printWidth 100, single quotes) — run before committing
npm run models:fetch   # download pinned models to deploy/models/ (+ SHA-256 verify); `-- fast pro` for some
```

The desktop app preview config is `.claude/launch.json` (`imageforge-dev`, port 5173).
In dev, `deploy/models/*.onnx` is served at `/models/` with Range support (Vite plugin in
`vite.config.ts`), mimicking the production mirror.

## 3. Tech stack

Vite 8 · React 19 (StrictMode) · TypeScript 6 strict (`noUnusedLocals`, `verbatimModuleSyntax`)
· zustand 5 · CSS Modules + design tokens (no UI kit) · `onnxruntime-web` 1.31.1 (WebGPU EP +
threaded WASM EP) · `hash-wasm` (streaming SHA-256) · `fflate` (ZIP) · `heic-to` (lazy, LGPL)
· `idb-keyval` · `lucide-react` icons · fonts `@fontsource-variable/bricolage-grotesque` (display)
and `@fontsource-variable/geist` (UI) · Vitest + Testing Library (jsdom available per-file) ·
Playwright (installed, specs not written yet) · ESLint + react-hooks v7 (strict: no ref writes
during render, no sync setState in effects) · Prettier. `vite-plugin-pwa` is installed but
**not configured yet**.

## 4. Architecture

```
index.html (static landing, crawlable)  ── src/main.tsx (eager, small)
   │                                          ├─ HeroDropZone  → #dropzone-root
   │                                          ├─ StudioRoot    → #studio-root (GlobalDrop, Toasts, lazy Studio)
   │                                          └─ landing/landing.ts (theme toggle, sliders)
   ▼
src/app/store.ts (zustand state, persisted prefs)  ⇄  src/app/controller.ts (all engine orchestration)
                                                         │  EngineClient (typed requests + progress)
                                                         ▼
                                   src/engine/worker.ts → engineHost.ts (Web Worker, one request at a time)
                                      model load · decode · segment · refine/render · export
```

- **Engine** (`src/engine/`) is framework-free, runs in a Web Worker, unit-tested. Only
  structured-clone-friendly data crosses the boundary (see `inference/protocol.ts`).
- **Controller** owns the `EngineClient`, drives model → decode → segment → render, coalesces
  re-renders (one in flight + one pending), handles exports, batch ZIP, GPU-failure fallback.
  Components never talk to the worker directly; they call controller functions and read the store.
- **Store** holds pure state + sync actions. Persisted to localStorage key `imageforge:prefs`
  (preferences only, never images/bitmaps), via a write-deduping storage and a deep `mergePrefs`.
- The raw model matte and the user's brush strokes are kept separately, so moving a slider only
  re-runs refinement (`render`), not the model (`segment`).

### Processing pipeline (worker)

1. **Decode** (`decode/decode.ts`): format sniffed from magic bytes; EXIF orientation applied;
   HEIC via lazy `heic-to`. Limits: desktop 50 MP / 150 MB, mobile 16 MP / 60 MB.
2. **Preprocess** (`inference/preprocess.ts`): resize to model res, ImageNet mean/std, NCHW float32.
3. **Inference** (`inference/session.ts`): ORT session; output logits → sigmoid (`matte/levels.ts`).
4. **HD edges** (`segment.ts`, `matte/detailBoost.ts`): extra passes on zoomed crops around
   uncertain edges, blended in (toggle `hdEdges`).
5. **Edge-aware upscale** (`matte/guidedFilter.ts`, fast guided filter).
6. **Cleanup** (`pipeline.ts`): haze levels, speck removal (`matte/islands.ts`), edge shift
   (`matte/morphology.ts`), feather, then **brush edits** (`editing/brush.ts`).
7. **Colour decontamination** (`matte/blurFusion.ts`, Blur-Fusion).
8. **Compose & export** (`exportRender.ts` + `compose/*`): canvas plan, background, shadows,
   outline, encode PNG/WebP/JPEG at full resolution. The UI preview uses the **same**
   `planCanvas`/`renderComposition` code (`features/editor/preview.ts`), so preview == export.

`RefineSettings` (in `engine/types.ts`, defaults `DEFAULT_REFINE_SETTINGS`) are the slider values.

### Model tiers (`src/engine/models/manifest.json`, pinned commit + SHA-256)

| id                | Model                                    | Res  | Size   | Backend                         |
| ----------------- | ---------------------------------------- | ---- | ------ | ------------------------------- |
| `fast`            | jiabins0303/birefnet-lite-1024-webgpu    | 1024 | 110 MB | WebGPU                          |
| `pro`             | wonfy/BiRefNet-ONNX-webgpu (full Swin-L) | 1024 | 496 MB | WebGPU                          |
| `compatible`      | studioludens/birefnet-lite-512 fp16      | 512  | 94 MB  | WASM (mobile / ≤4 GB RAM)       |
| `compatible-fp32` | studioludens/birefnet-lite-512 fp32      | 512  | 183 MB | WASM (desktop default CPU tier) |

**Tier selection** (`capabilities.ts`): needs a non-fallback WebGPU adapter with shader-f16 and
≥8 storage buffers; a WebGPU matmul micro-benchmark (`gpuBenchmark.ts`) estimates Fast's time;
Fast is chosen only if estimated ≤ 6 s, otherwise Compatible on CPU. On the owner's dev PC
(Ryzen 5 5600G, Vega 7 iGPU) the CPU tier wins (~3.8 s/image vs ~20 s for Fast). A user's choice
(`preferredTier`) is honoured if feasible. On GPU device-loss/OOM the controller drops to
Compatible with a toast. Models cache in OPFS (`models/store.ts`), downloads resume with HTTP
Range and verify SHA-256 (`models/downloader.ts`), HF first then mirror (`modelSources`).
Cache keys: `storeKey(model)` in `manifest.ts` = mirror file name without `.onnx`.

`tools/model-patch/` (Python, own `.venv`, git-ignored) contains `patch_lite.py` to rewrite the
Fast export so all nodes run on WebGPU (its int64 deformable-conv maths currently falls back to
CPU) and `verify.py` to compare mattes. **The manifest still points at the original export**;
adopting a patched file means hosting it and updating manifest + hashes.

### Worker protocol (`inference/protocol.ts`)

Requests: `init`, `selectTier`, `loadModel`, `setImage`, `segment`, `render`, `export`, `cancel`,
`releaseImage`, `dispose`. Each gets exactly one `result`/`error` plus optional `progress`
events (`download|warmup|decode|inference|refine|encode`). Errors are `EngineError` with a
`code` (and optional `reason`, e.g. `device-lost`). To add a request: extend `EngineRequest` +
`EngineResponseMap`, handle it in `engineHost.ts`, call it from `controller.ts`, add tests.

## 5. Directory map

```
index.html privacy.html terms.html credits.html 404.html   static pages (Vite multi-page input)
public/              favicon.svg robots.txt sitemap.xml samples/ (landing before/after webp)
                     ort/ (generated by copy-ort, git-ignored)
src/main.tsx         landing entry (eager);  src/legal.ts  entry for legal/404 pages
src/landing/landing.ts  theme toggle (localStorage `imageforge:theme`), compare sliders, year
src/app/             store.ts · controller.ts · cache.ts (OPFS tier status/delete)
src/ui/              controls.tsx (Button, IconButton, Slider, Toggle, Segmented, Section, Kbd),
                     Dialog.tsx (native <dialog> modal), ui.module.css
src/styles/          tokens.css (design tokens, light/dark) · scopes.css (.scope-paper/.scope-studio)
                     global.css (reset, .visually-hidden, .skip-link, .checker) · landing.css
src/features/
  dropzone/          HeroDropZone (hero target + samples), GlobalDrop (page-wide drop/paste), files.ts
  toasts/            Toasts (polite + assertive live regions)
  studio/            StudioRoot (always mounted), Studio (lazy modal shell), StudioHeader, ToolRail,
                     Inspector (ARIA tabs), ShortcutsDialog, useShortcuts, studioUi.ts (ephemeral
                     UI store: dialog, space/peek, resolved scales), format.ts
  editor/            Viewport (layered canvases + CSS transform), usePointerTools (wheel/pinch/pan/
                     paint), CompareHandle, BusyOverlay (progress / error / "no subject" card),
                     ViewBar, BrushBar, preview.ts, viewportMath.ts, zoom.ts
  adjust/            RefinePanel, BackgroundPanel, EffectsPanel, CanvasPanel, panels.module.css
  export/            ExportPanel
  batch/             Filmstrip (multi-image strip + ZIP)
  models/            ModelManager (tiers, sizes, estimates, cache, persist storage)
  system/            SystemCheck
src/engine/          see §4 (worker, host, pipeline, matte/, compose/, editing/, models/, inference/, decode/)
dev/                 spike.html/.ts (model benchmarking), make-samples.html/.ts (regenerate
                     public/samples with the real engine), fixtures/ (CC0 test photos + SOURCES.md)
scripts/             copy-ort.mjs, fetch-models.mjs
tools/model-patch/   Fast-model graph patcher + verifier (Python)
docs/SPIKE.md        Phase 0 measurements and findings
deploy/models/       downloaded model files (git-ignored) — upload to public_html/models/
```

## 6. UI and design system

- **Direction:** Swiss/International editorial with a **molten-ember** accent. Landing = warm
  paper + ink + ember, huge Bricolage Grotesque display type, asymmetric bento. Studio =
  chroma-free **graphite** surfaces so photo colours read accurately, ember for primary actions,
  a glowing "heat" scan line while the model works. Both light and dark themes are intentional.
- **Tokens only:** colours, type scale, spacing, radii, shadows, motion live in `tokens.css`.
  Components use the semantic variables from `scopes.css` (`--surface`, `--text`, `--line`,
  `--control`, …) so the same primitives work on paper (landing) and graphite (studio).
  Never hardcode palette values in components.
- Styles are **CSS Modules** per feature; shared primitives in `src/ui/`.
- **Accessibility conventions:** studio is `role="dialog" aria-modal` and sets `inert` on the
  landing behind it (elements with `data-app-layer` are exempt — toasts, drop overlay);
  dialogs use native `<dialog>.showModal()`; inspector follows the ARIA tabs pattern;
  `Segmented` is a radiogroup with roving focus; swatch/preset/backdrop pickers are
  `aria-pressed` toggle buttons; progress announces stage changes only; all motion respects
  `prefers-reduced-motion`; floating viewport UI carries `data-viewport-ui` so pointer tools ignore it.
- **Keyboard shortcuts** (`useShortcuts.ts`, listed in `SHORTCUTS`): V hand, B restore, E erase,
  [ ] brush size, Space pan, Ctrl/⌘ Z / Shift Z undo/redo, C compare, M mask, \ peek original,
  - − zoom, 0 fit, Ctrl/⌘ S download, ? help. Keep `SHORTCUTS` in sync with the handler.

## 7. Conventions

- Immutable updates; small focused files (< 400 lines typical, 800 max); explicit types on exports.
- No `console.log` in app code (`warn`/`error` allowed). User-facing errors go through toasts
  via `reportError`/`friendlyMessage` in the controller.
- New engine logic → unit tests next to it (`*.test.ts`), AAA style; keep engine coverage ≥ 80%.
- Pure UI helpers (geometry, formatting) get tests too (`viewportMath.test.ts`, `format.test.ts`).
- Commit messages: conventional (`feat:`, `fix:`, `refactor:`, `docs:`, `test:`, `chore:`, `perf:`).
- Branch: work happens on `feat/imageforge-v1`; `main` is the PR base.

## 8. Gotchas (learned the hard way)

- **React StrictMode + `<dialog>`:** never call `dialog.close()` in effect cleanup — its async
  `close` event hits the remounted listener and closes the dialog immediately.
- **Global `* { margin: 0 }`** removes native `<dialog>` centring → `.dialog { margin: auto }`.
- **Bundle leaks:** importing anything from `modelLoader`/`inference/session` pulls ONNX Runtime
  into the landing bundle. Import from `models/manifest.ts`/`models/store.ts` instead; load
  `fflate` with `await import()`. Check with `npm run build` (watch `index-*.js` gzip size).
- **ORT runtime files:** don't set `wasmPaths`; Vite rewrites dynamic imports of `/public` in dev.
  ORT loads its runtime from its package and Vite bundles it at build time (`docs/SPIKE.md`).
- **WebGPU session creation** costs 7–17 s per page load on iGPUs → `prewarmIfCached` warms the
  engine in idle time for returning visitors.
- **Compare view:** the original layer must be clipped to the right of the divider, otherwise it
  shows through the cut-out's transparent pixels.
- **Painting coordinates** go screen → stage (`StageTransform`) → normalised image via the
  canvas plan (`stageToImage`); the result view's plan is not identity for presets/crops.
- **Small subjects** (e.g. a tiny dog in a wide beach scene) can produce an empty matte with
  the 512 px Compatible model; Pro finds them. The UI shows a "No clear subject found" card.
- **Browser automation in dev:** after HMR, `import('/src/app/store.ts')` from the console can
  return a _different_ module instance than the app's (`?t=` URLs) — reload before poking state.
- zustand `persist` serialises on every `setState`; the deduping storage prevents localStorage
  writes on pan/progress events. Don't swap it for plain `localStorage` storage.

## 9. Deployment (cPanel, static) — partly pending

1. `npm run build` → upload `dist/` contents to `public_html/` (or a subdomain folder).
2. `npm run models:fetch` → upload `deploy/models/*.onnx` once to `public_html/models/` (mirror).
3. `.htaccess` (**not written yet**) must provide: HTTPS redirect; COOP `same-origin` + COEP
   `require-corp`; MIME types for `.wasm`, `.onnx`, `.webmanifest`; immutable long cache for
   hashed assets, WASM and models; `no-cache` for HTML and `sw.js`; no compression on `.onnx`;
   HSTS, `nosniff`, Referrer-Policy, Permissions-Policy; the CSP in §1.
4. Replace the placeholder domain `https://imageforge.example` (canonical, OG/Twitter tags,
   JSON-LD in `index.html`, `public/sitemap.xml`, `public/robots.txt`).
5. Verify headers with `curl -I https://<domain>/` and `crossOriginIsolated === true` in the console.

## 10. Status and roadmap

**Done:** Phase 0 spike · engine (phases 1–2: download/cache/verify, inference, guided filter,
HD edges, cleanup, Blur-Fusion) · studio editor (viewport, brushes, undo/redo, compare/mask/peek,
refine/background/effects/canvas/export panels, model manager, system check, batch + ZIP,
drop/paste, toasts, shortcuts, mobile layout) · static landing + legal pages + generated samples
· 658 unit tests (engine coverage ~95%).

**Left from the plan:**

- Phase 5: local history in IndexedDB (recent jobs, "clear all"); PWA/offline via
  `vite-plugin-pwa` (app shell + ORT WASM; models already in OPFS). The landing copy already
  promises offline use and history.
- Phase 6: OG image (`/og/og-image.png` referenced but missing), real domain, final polish.
- Phase 7: Playwright e2e (`?tier=compatible` run, export alpha check, batch ZIP, offline,
  keyboard-only), visual regression, Lighthouse, `.htaccess`, README deploy guide, security review.

**Known gaps:** brush edits are not stored per image (switching batch images discards them;
ZIP export keeps the active image's edits); filmstrip thumbnails use the full original file
(HEIC thumbnails won't show outside Safari); the landing promises offline/history features
that are not built yet (Phase 5).

## Changelog

Newest first. One line per change: `YYYY-MM-DD — what changed (files/areas)`.

- 2026-11-27 — Guide created (CLAUDE.md) with the maintenance rule.
- 2026-11-27 — Initial commit `7022b35`: engine, studio UI, landing/legal pages, samples, tests.
