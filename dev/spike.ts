// Dev-only spike page: validates each model tier on this machine.
// Auto mode: /dev/spike.html?auto=fast:webgpu,compatible:wasm&image=portrait-hair.jpg
import manifest from '../src/engine/models/manifest.json';

interface ModelEntry {
  id: string;
  mirrorFile: string;
  resolution: number;
}

interface RunReport {
  model: string;
  backend: string;
  image: string;
  fetchMs?: number;
  createMs?: number;
  firstRunMs?: number;
  warmRunMs?: number;
  dims?: readonly number[];
  logitRange?: [number, number];
  foregroundShare?: number;
  error?: string;
}

const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const models = manifest.models as ModelEntry[];
const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;
const log = (line: string) => {
  $('#log').textContent += `${line}\n`;
};

async function loadImage(name: string): Promise<ImageBitmap> {
  const blob = await (await fetch(`/dev/fixtures/${name}`)).blob();
  return createImageBitmap(blob, { imageOrientation: 'from-image' });
}

function preprocess(image: ImageBitmap, size: number): Float32Array {
  const canvas = new OffscreenCanvas(size, size);
  const ctx = canvas.getContext('2d', {
    willReadFrequently: true,
  }) as OffscreenCanvasRenderingContext2D;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(image, 0, 0, size, size);
  const { data } = ctx.getImageData(0, 0, size, size);
  const plane = size * size;
  const out = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) {
      out[c * plane + i] =
        ((data[i * 4 + c] as number) / 255 - (MEAN[c] as number)) / (STD[c] as number);
    }
  }
  return out;
}

function render(image: ImageBitmap, logits: Float32Array, size: number): number {
  const maskCanvas = new OffscreenCanvas(size, size);
  const maskCtx = maskCanvas.getContext('2d') as OffscreenCanvasRenderingContext2D;
  const maskData = maskCtx.createImageData(size, size);
  let fg = 0;
  for (let i = 0; i < logits.length; i++) {
    const alpha = 1 / (1 + Math.exp(-(logits[i] as number)));
    if (alpha > 0.5) fg++;
    const v = Math.round(alpha * 255);
    maskData.data[i * 4] = v;
    maskData.data[i * 4 + 1] = v;
    maskData.data[i * 4 + 2] = v;
    maskData.data[i * 4 + 3] = v;
  }
  maskCtx.putImageData(maskData, 0, 0);

  const scale = Math.min(1, 640 / image.width);
  const w = Math.round(image.width * scale);
  const h = Math.round(image.height * scale);

  const mask = $<HTMLCanvasElement>('#mask');
  mask.width = w;
  mask.height = h;
  const mctx = mask.getContext('2d') as CanvasRenderingContext2D;
  mctx.fillStyle = '#000';
  mctx.fillRect(0, 0, w, h);
  mctx.drawImage(maskCanvas, 0, 0, w, h);

  const cut = $<HTMLCanvasElement>('#cutout');
  cut.width = w;
  cut.height = h;
  const cctx = cut.getContext('2d') as CanvasRenderingContext2D;
  cctx.clearRect(0, 0, w, h);
  cctx.drawImage(image, 0, 0, w, h);
  cctx.globalCompositeOperation = 'destination-in';
  cctx.drawImage(maskCanvas, 0, 0, w, h);
  cctx.globalCompositeOperation = 'source-over';
  return fg / logits.length;
}

function call<T>(worker: Worker, message: unknown, transfer: Transferable[] = []): Promise<T> {
  return new Promise((resolve, reject) => {
    worker.onmessage = (e) => {
      if (e.data.type === 'placements') {
        log(`  placements:\n${(e.data.lines as string[]).join('\n')}`);
        return;
      }
      if (e.data.type === 'profile') {
        log(
          `  profile: gpu ${e.data.gpuMs} ms of wall ${e.data.wallMs} ms; top: ${e.data.top.join(', ')}`,
        );
        return;
      }
      if (e.data.type === 'error') reject(new Error(e.data.message));
      else resolve(e.data);
    };
    worker.onerror = (e) => reject(new Error(e.message));
    worker.postMessage(message, transfer);
  });
}

async function runOne(modelId: string, backend: string, imageName: string): Promise<RunReport> {
  const report: RunReport = { model: modelId, backend, image: imageName };
  const model = models.find((m) => m.id === modelId);
  if (!model) return { ...report, error: `unknown model ${modelId}` };
  const worker = new Worker(new URL('./spike-worker.ts', import.meta.url), { type: 'module' });
  try {
    log(`→ ${modelId} on ${backend} (${imageName})`);
    const loaded = await call<{
      fetchMs: number;
      createMs: number;
      inputNames: string[];
      outputNames: string[];
      threads: number;
    }>(worker, {
      type: 'load',
      url: `/models/${model.mirrorFile}`,
      backend,
      profile: new URLSearchParams(location.search).has('profile'),
    });
    Object.assign(report, { fetchMs: loaded.fetchMs, createMs: loaded.createMs });
    log(
      `  loaded: fetch ${loaded.fetchMs} ms, create ${loaded.createMs} ms, io ${loaded.inputNames}→${loaded.outputNames}, threads ${loaded.threads}`,
    );
    const image = await loadImage(imageName);
    const size = model.resolution;
    let result = null as { ms: number; dims: number[]; data: Float32Array } | null;
    for (const pass of ['firstRunMs', 'warmRunMs'] as const) {
      const pixels = preprocess(image, size);
      const run: { ms: number; dims: number[]; data: Float32Array } = await call(
        worker,
        { type: 'run', pixels, resolution: size },
        [pixels.buffer],
      );
      result = run;
      report[pass] = run.ms;
      log(`  ${pass}: ${run.ms} ms`);
    }
    if (result) {
      let min = Infinity;
      let max = -Infinity;
      for (const v of result.data) {
        if (v < min) min = v;
        if (v > max) max = v;
      }
      report.dims = result.dims;
      report.logitRange = [Number(min.toFixed(2)), Number(max.toFixed(2))];
      report.foregroundShare = Number(render(image, result.data, size).toFixed(3));
    }
  } catch (error) {
    report.error = (error as Error).message;
    log(`  ✗ ${report.error}`);
  } finally {
    worker.terminate();
  }
  return report;
}

async function adapterInfo(): Promise<Record<string, unknown>> {
  if (!('gpu' in navigator)) return { webgpu: false };
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return { webgpu: false, reason: 'no adapter' };
  return {
    webgpu: true,
    vendor: adapter.info.vendor,
    architecture: adapter.info.architecture,
    description: adapter.info.description,
    isFallback: adapter.info.isFallbackAdapter,
    shaderF16: adapter.features.has('shader-f16'),
    maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage,
    maxBufferSizeMB: Math.round(adapter.limits.maxBufferSize / 2 ** 20),
    maxStorageBufferBindingSizeMB: Math.round(adapter.limits.maxStorageBufferBindingSize / 2 ** 20),
  };
}

async function main(): Promise<void> {
  const info = {
    crossOriginIsolated: self.crossOriginIsolated,
    cores: navigator.hardwareConcurrency,
    ...(await adapterInfo()),
  };
  log(`env: ${JSON.stringify(info)}`);
  const params = new URLSearchParams(location.search);
  const auto = params.get('auto');
  const image = params.get('image') ?? 'portrait-hair.jpg';
  if (!auto) {
    log('Add ?auto=fast:webgpu,compatible:wasm&image=portrait-hair.jpg to run.');
    return;
  }
  const reports: RunReport[] = [];
  for (const pair of auto.split(',')) {
    const [model, backend] = pair.split(':');
    reports.push(await runOne(model ?? '', backend ?? 'webgpu', image));
  }
  $('#results').textContent = JSON.stringify({ env: info, reports }, null, 2);
  document.title = 'spike: done';
}

void main();
