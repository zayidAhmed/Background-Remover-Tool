/**
 * Engine orchestration for the UI: owns the EngineClient, drives the model → decode →
 * segment → render flow, coalesces re-renders, exports, batch ZIPs and error recovery.
 * Components call these functions; they read state from the store.
 */
import { EngineClient } from '../engine/client';
import { buildFileName, type ExportFormat } from '../engine/compose/exportImage';
import { createHistory } from '../engine/editing/history';
import {
  EngineError,
  type ExportRequestOptions,
  type ProgressEvent,
  type RenderOutput,
  type SerializableBackground,
} from '../engine/inference/protocol';
import type { Backend, TierId } from '../engine/types';
import {
  selectActiveJob,
  useAppStore,
  type AppState,
  type EngineStatus,
  type Job,
  type UiBackground,
} from './store';

const MIRROR_BASE: string = import.meta.env.VITE_MODEL_MIRROR_BASE ?? '/models/';
const ACCEPTED_EXTENSIONS = /\.(jpe?g|png|webp|avif|heic|heif|gif|bmp)$/i;
const WASM_TIERS: readonly TierId[] = ['compatible', 'compatible-fp32'];

let client: EngineClient | null = null;
let autoRender = true;
let rendering = false;
let renderDirty = false;

const get = (): AppState => useAppStore.getState();
const set = (patch: Partial<AppState>): void => {
  useAppStore.setState(patch);
};

function engine(): EngineClient {
  client ??= new EngineClient();
  return client;
}

/** Backend a tier runs on. */
export function backendFor(tier: TierId): Backend {
  return WASM_TIERS.includes(tier) ? 'wasm' : 'webgpu';
}

/** Long side of the preview guide: enough for a crisp full-screen view, capped for speed. */
export function previewMaxSide(): number {
  const screenSide = Math.max(window.screen?.width ?? 1920, window.screen?.height ?? 1080);
  return Math.min(
    2560,
    Math.max(1280, Math.round(screenSide * Math.min(2, window.devicePixelRatio || 1))),
  );
}

const STAGE_STATUS: Record<ProgressEvent['stage'], EngineStatus> = {
  download: 'downloading',
  warmup: 'warming',
  decode: 'decoding',
  inference: 'segmenting',
  refine: 'exporting',
  encode: 'exporting',
};

function onProgress(event: ProgressEvent): void {
  set({
    status: STAGE_STATUS[event.stage],
    progress: {
      stage: event.stage,
      ...(event.fraction !== undefined ? { fraction: event.fraction } : {}),
      ...(event.loaded !== undefined ? { loaded: event.loaded } : {}),
      ...(event.total !== undefined ? { total: event.total } : {}),
      ...(event.detail !== undefined ? { detail: event.detail } : {}),
    },
  });
}

function patchJob(id: string, patch: Partial<Job>): void {
  set({ jobs: get().jobs.map((job) => (job.id === id ? { ...job, ...patch } : job)) });
}

function closeRender(render: RenderOutput | null): void {
  render?.foreground.close();
  render?.mask.close();
  render?.outline?.close();
}

function friendlyMessage(error: unknown): string {
  if (!(error instanceof EngineError)) return 'Something went wrong. Please try again.';
  switch (error.code) {
    case 'download-failed':
      return "Couldn't download the AI model. Check your connection and try again.";
    case 'decode-failed':
    case 'inference-failed':
    case 'export-failed':
      return error.message;
    default:
      return 'Something went wrong. Please try again.';
  }
}

function isCancelled(error: unknown): boolean {
  return error instanceof EngineError && error.code === 'cancelled';
}

let starting: Promise<NonNullable<AppState['decision']>> | null = null;

/** Detects capabilities and picks a tier (once; concurrent callers share one request). */
export function startEngine(): Promise<NonNullable<AppState['decision']>> {
  const current = get();
  if (current.decision && current.capabilities) return Promise.resolve(current.decision);
  starting ??= detectAndSelect().finally(() => {
    starting = null;
  });
  return starting;
}

async function detectAndSelect(): Promise<NonNullable<AppState['decision']>> {
  const current = get();
  if (current.status === 'idle') set({ status: 'starting' });
  const capabilities = await engine().request({ type: 'init' });
  const preferred = current.preferredTier;
  const decision = await engine().request({
    type: 'selectTier',
    ...(preferred ? { preferred } : {}),
  });
  set({ capabilities, decision });
  return decision;
}

/** Loads the requested (or recommended) model unless it is already active. */
export async function ensureModel(target?: { tier: TierId; backend: Backend }): Promise<void> {
  const decision = await startEngine();
  const wanted = target ?? { tier: decision.tier, backend: decision.backend };
  const active = get().activeModel;
  if (active && active.tier === wanted.tier && active.backend === wanted.backend) return;
  set({ status: 'downloading', progress: null });
  await engine().request(
    { type: 'loadModel', tier: wanted.tier, backend: wanted.backend, mirrorBase: MIRROR_BASE },
    { onProgress },
  );
  set({ activeModel: wanted });
}

function compatibleTarget(): { tier: TierId; backend: Backend } {
  const caps = get().capabilities;
  const small = caps?.isMobile === true || (caps?.deviceMemoryGB ?? 8) <= 4;
  return { tier: small ? 'compatible' : 'compatible-fp32', backend: 'wasm' };
}

async function segment(): Promise<void> {
  try {
    await engine().request({ type: 'segment', hdEdges: get().hdEdges }, { onProgress });
  } catch (error) {
    const recoverable =
      error instanceof EngineError &&
      error.code === 'inference-failed' &&
      (error.reason === 'device-lost' || error.reason === 'out-of-memory') &&
      !WASM_TIERS.includes(get().activeModel?.tier ?? 'compatible');
    if (!recoverable) throw error;
    get().pushToast({
      kind: 'warning',
      title: 'Switched to Compatible mode',
      message:
        'Your graphics card ran out of resources, so ImageForge is using the processor instead.',
    });
    set({ activeModel: null });
    await ensureModel(compatibleTarget());
    await engine().request({ type: 'segment', hdEdges: get().hdEdges }, { onProgress });
  }
}

async function renderNow(): Promise<void> {
  const state = get();
  if (!state.original) return;
  const output = await engine().request({
    type: 'render',
    settings: state.settings,
    strokes: state.history.present,
    outlineWidthPx: state.style.outline.enabled ? state.style.outline.widthPx : 0,
  });
  closeRender(get().render);
  set({ render: output });
}

/** Coalesces re-render requests: at most one in flight, plus one pending. */
export function scheduleRender(): void {
  renderDirty = true;
  if (rendering) return;
  rendering = true;
  void (async () => {
    try {
      while (renderDirty) {
        renderDirty = false;
        try {
          await renderNow();
        } catch (error) {
          if (!isCancelled(error)) reportError(error);
        }
      }
    } finally {
      rendering = false;
    }
  })();
}

function reportError(error: unknown, job?: Job): void {
  const message = friendlyMessage(error);
  set({ status: 'error', lastError: message, progress: null });
  if (job) patchJob(job.id, { status: 'error', error: message });
  get().pushToast({
    kind: 'error',
    title: job ? `Couldn't process ${job.name}` : 'Something went wrong',
    message,
    ...(job ? { action: { label: 'Try again', run: () => void processJob(job.id) } } : {}),
  });
}

function isAcceptedFile(file: File): boolean {
  return file.type.startsWith('image/') || ACCEPTED_EXTENSIONS.test(file.name);
}

function createJob(file: File): Job {
  return {
    id: crypto.randomUUID(),
    file,
    name: file.name || 'image',
    status: 'queued',
    thumbUrl: URL.createObjectURL(file),
  };
}

/** Adds files to the queue, opens the studio and starts on the first new image. */
export function openFiles(files: Iterable<File>): void {
  const all = Array.from(files);
  const accepted = all.filter(isAcceptedFile);
  if (accepted.length < all.length) {
    get().pushToast({
      kind: 'warning',
      title: `Skipped ${all.length - accepted.length} file${all.length - accepted.length === 1 ? '' : 's'}`,
      message: 'Only images (JPG, PNG, WebP, AVIF, HEIC, GIF, BMP) are supported.',
    });
  }
  if (accepted.length === 0) return;
  const jobs = accepted.map(createJob);
  set({ jobs: [...get().jobs, ...jobs], studioOpen: true });
  const busy = get().jobs.some((job) => job.status === 'processing');
  const first = jobs[0];
  if (!busy && first) void processJob(first.id);
}

/** Loads, segments and renders one job; it becomes the active image. */
export async function processJob(id: string): Promise<void> {
  const job = get().jobs.find((j) => j.id === id);
  if (!job) return;
  autoRender = false;
  closeRender(get().render);
  get().original?.bitmap.close();
  set({
    activeJobId: id,
    render: null,
    original: null,
    lastError: null,
    view: { ...get().view, zoom: 'fit', panX: 0, panY: 0 },
  });
  patchJob(id, { status: 'processing' });
  try {
    await ensureModel();
    set({ status: 'decoding' });
    const info = await engine().request(
      { type: 'setImage', file: job.file, previewMaxSide: previewMaxSide() },
      { onProgress },
    );
    const { preview, previewWidth, previewHeight, ...imageInfo } = info;
    set({ original: { bitmap: preview, width: previewWidth, height: previewHeight } });
    patchJob(id, { info: imageInfo });
    set({ status: 'segmenting', progress: { stage: 'inference', fraction: 0 } });
    await segment();
    set({ history: createHistory([]), status: 'rendering' });
    await renderNow();
    patchJob(id, { status: 'ready' });
    set({ status: 'ready', progress: null });
  } catch (error) {
    if (isCancelled(error)) patchJob(id, { status: 'queued' });
    else reportError(error, job);
  } finally {
    autoRender = true;
  }
}

/** Switches model tier and re-processes the active image. */
export async function switchTier(tier: TierId): Promise<void> {
  set({ preferredTier: tier });
  try {
    await ensureModel({ tier, backend: backendFor(tier) });
    await resegmentActive();
  } catch (error) {
    reportError(error);
  }
}

/** Re-runs segmentation (e.g. after toggling HD edges) keeping the current edits. */
export async function resegmentActive(): Promise<void> {
  if (!get().original) return;
  autoRender = false;
  try {
    set({ status: 'segmenting', progress: { stage: 'inference', fraction: 0 } });
    await segment();
    set({ status: 'rendering' });
    await renderNow();
    set({ status: 'ready', progress: null });
  } catch (error) {
    if (!isCancelled(error)) reportError(error);
  } finally {
    autoRender = true;
  }
}

function serializeBackground(background: UiBackground): SerializableBackground {
  return background.type === 'image'
    ? { type: 'image', blob: background.blob, fit: background.fit }
    : background;
}

/** Builds the export request from the current studio state. */
export function buildExportOptions(
  state: AppState,
  format: ExportFormat = state.exportPrefs.format,
): ExportRequestOptions {
  const { dropShadow, groundShadow, outline, background } = state.style;
  const { enabled: dropEnabled, ...drop } = dropShadow;
  const { enabled: groundEnabled, ...ground } = groundShadow;
  return {
    settings: state.settings,
    strokes: state.history.present,
    layout: state.layout,
    style: {
      background: serializeBackground(background),
      ...(dropEnabled ? { dropShadow: drop } : {}),
      ...(groundEnabled ? { groundShadow: ground } : {}),
      ...(outline.enabled ? { outline: { widthPx: outline.widthPx, color: outline.color } } : {}),
    },
    format,
    quality: state.exportPrefs.quality,
  };
}

function download(blob: Blob, name: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = name;
  anchor.rel = 'noopener';
  document.body.append(anchor);
  anchor.click();
  anchor.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 30_000);
}

export type ExportTarget = 'download' | 'clipboard' | 'share';

/** Exports the active image at full resolution. */
export async function exportActive(
  target: ExportTarget = 'download',
  maskOnly = false,
): Promise<void> {
  const state = get();
  const job = selectActiveJob(state);
  if (!job || !state.render) return;
  // The clipboard only reliably accepts PNG.
  const format: ExportFormat =
    maskOnly || target === 'clipboard' ? 'png' : state.exportPrefs.format;
  set({ status: 'exporting', progress: null });
  try {
    const { blob } = await engine().request(
      { type: 'export', options: { ...buildExportOptions(state, format), maskOnly } },
      { onProgress },
    );
    const name = buildFileName(job.name, format, maskOnly ? 'mask' : 'no-bg');
    if (target === 'clipboard') {
      await navigator.clipboard.write([new ClipboardItem({ [blob.type]: blob })]);
      get().pushToast({ kind: 'success', title: 'Copied to clipboard' });
    } else if (
      target === 'share' &&
      navigator.canShare?.({ files: [new File([blob], name, { type: blob.type })] })
    ) {
      await navigator.share({ files: [new File([blob], name, { type: blob.type })], title: name });
    } else {
      download(blob, name);
      get().pushToast({ kind: 'success', title: 'Saved', message: name });
    }
    set({ status: 'ready', progress: null });
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError') {
      set({ status: 'ready', progress: null });
      return;
    }
    reportError(error);
  }
}

/** Exports the active image with the current state and returns a unique file name + bytes. */
async function exportCurrent(
  jobName: string,
  used: Set<string>,
): Promise<{ name: string; bytes: Uint8Array }> {
  const state = get();
  const { blob } = await engine().request(
    { type: 'export', options: buildExportOptions(state) },
    { onProgress },
  );
  let name = buildFileName(jobName, state.exportPrefs.format);
  for (let n = 2; used.has(name); n++) {
    name = buildFileName(`${jobName}-${n}`, state.exportPrefs.format);
  }
  used.add(name);
  return { name, bytes: new Uint8Array(await blob.arrayBuffer()) };
}

/**
 * Processes every image with the current settings and downloads one ZIP. The active image
 * is exported first, as it is, so its brush edits are kept; the others are processed fresh.
 */
export async function exportAllAsZip(): Promise<void> {
  const initial = get();
  if (initial.jobs.length === 0) return;
  const active = selectActiveJob(initial);
  const ordered = [
    ...(active ? [active] : []),
    ...initial.jobs.filter((job) => job.id !== active?.id),
  ];
  const files: Record<string, Uint8Array> = {};
  const used = new Set<string>();
  try {
    for (const [index, job] of ordered.entries()) {
      set({
        progress: {
          stage: 'encode',
          fraction: index / ordered.length,
          detail: `${index + 1} of ${ordered.length}`,
        },
      });
      const keepEdits = index === 0 && job.id === active?.id && get().render !== null;
      if (!keepEdits) await processJob(job.id);
      if (selectActiveJob(get())?.status !== 'ready') continue;
      set({ status: 'exporting' });
      const { name, bytes } = await exportCurrent(job.name, used);
      files[name] = bytes;
    }
    const count = Object.keys(files).length;
    if (count === 0) return;
    // Loaded on demand so the ZIP library stays out of the landing-page bundle.
    const { zipSync } = await import('fflate');
    download(
      new Blob([zipSync(files, { level: 0 })], { type: 'application/zip' }),
      'imageforge-batch.zip',
    );
    get().pushToast({
      kind: 'success',
      title: `Saved ${count} image${count === 1 ? '' : 's'} as a ZIP`,
    });
  } catch (error) {
    if (!isCancelled(error)) reportError(error);
  } finally {
    if (get().status !== 'error') set({ status: 'ready', progress: null });
  }
}

/** Removes a job from the queue (switching to another or closing the studio if needed). */
export function removeJob(id: string): void {
  const state = get();
  const job = state.jobs.find((j) => j.id === id);
  if (job?.thumbUrl) URL.revokeObjectURL(job.thumbUrl);
  const jobs = state.jobs.filter((j) => j.id !== id);
  set({ jobs });
  if (state.activeJobId !== id) return;
  const next = jobs[0];
  if (next) void processJob(next.id);
  else closeStudio();
}

/** Closes the studio and frees all image memory (models stay loaded for the next image). */
export function closeStudio(): void {
  const state = get();
  closeRender(state.render);
  state.original?.bitmap.close();
  for (const job of state.jobs) if (job.thumbUrl) URL.revokeObjectURL(job.thumbUrl);
  set({
    studioOpen: false,
    render: null,
    original: null,
    jobs: [],
    activeJobId: null,
    status: 'idle',
    progress: null,
  });
  if (client) void client.request({ type: 'releaseImage' }).catch(() => undefined);
}

/** Sets the background, releasing the previous background image's bitmap if it is replaced. */
export function setBackground(next: UiBackground): void {
  const previous = get().style.background;
  get().setStyle({ background: next });
  if (previous.type === 'image' && (next.type !== 'image' || next.bitmap !== previous.bitmap)) {
    previous.bitmap.close();
  }
}

/** Uses an uploaded image as the background. */
export async function setBackgroundImage(file: File): Promise<void> {
  try {
    const bitmap = await createImageBitmap(file);
    const current = get().style.background;
    const fit = current.type === 'image' ? current.fit : 'cover';
    setBackground({ type: 'image', blob: file, bitmap, fit });
  } catch {
    get().pushToast({
      kind: 'error',
      title: "Couldn't use that image as a background",
      message: 'Try a JPG, PNG or WebP file.',
    });
  }
}

/**
 * Wires automatic re-rendering to state changes and pre-warms the engine for returning
 * visitors whose model is already cached. Call once at startup; returns an unsubscribe.
 */
export function initController(): () => void {
  return useAppStore.subscribe((state, prev) => {
    if (!autoRender || !state.original) return;
    const outlineChanged =
      state.style.outline.enabled !== prev.style.outline.enabled ||
      (state.style.outline.enabled && state.style.outline.widthPx !== prev.style.outline.widthPx);
    if (
      state.settings !== prev.settings ||
      state.history.present !== prev.history.present ||
      outlineChanged
    ) {
      scheduleRender();
    }
    if (state.hdEdges !== prev.hdEdges) void resegmentActive();
  });
}

/** Starts the engine and loads the recommended model in the background if it is cached. */
export async function prewarmIfCached(isCached: (tier: TierId) => Promise<boolean>): Promise<void> {
  try {
    const decision = await startEngine();
    if (await isCached(decision.tier)) await ensureModel();
    if (get().status !== 'error' && !get().studioOpen) set({ status: 'idle', progress: null });
  } catch {
    // Pre-warming is best-effort; the real flow reports errors when the user acts.
    set({ status: 'idle', progress: null });
  }
}
