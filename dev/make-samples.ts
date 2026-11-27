// Dev-only: generates landing-page before/after samples with the real engine and saves
// them to public/samples/ through the dev server. Open /dev/make-samples.html?tier=pro
import { EngineClient } from '../src/engine/client';
import { DEFAULT_REFINE_SETTINGS, type TierId } from '../src/engine/types';

const SAMPLES: ReadonlyArray<{ fixture: string; name: string }> = [
  { fixture: 'portrait-hair.jpg', name: 'portrait' },
  { fixture: 'dog-beach.jpg', name: 'dog' },
  { fixture: 'cat-fur.jpg', name: 'cat' },
  { fixture: 'car-red.jpg', name: 'car' },
];
const ORIGINAL_MAX_SIDE = 1600;

const logEl = document.querySelector('#log') as HTMLPreElement;
const log = (line: string): void => {
  logEl.textContent += `${line}\n`;
};

async function save(name: string, blob: Blob): Promise<void> {
  const response = await fetch(`/__dev/save-sample?name=${encodeURIComponent(name)}`, {
    method: 'POST',
    body: blob,
  });
  if (!response.ok) throw new Error(`save ${name}: HTTP ${response.status}`);
}

async function resizedWebp(file: Blob, maxSide: number): Promise<Blob> {
  const bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' });
  const scale = Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height));
  const canvas = new OffscreenCanvas(
    Math.round(bitmap.width * scale),
    Math.round(bitmap.height * scale),
  );
  const ctx = canvas.getContext('2d') as OffscreenCanvasRenderingContext2D;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  return canvas.convertToBlob({ type: 'image/webp', quality: 0.86 });
}

async function main(): Promise<void> {
  const tier = (new URLSearchParams(location.search).get('tier') ?? 'pro') as TierId;
  const backend = tier.startsWith('compatible') ? 'wasm' : 'webgpu';
  const client = new EngineClient();
  await client.request({ type: 'init' });
  log(`loading ${tier} on ${backend}…`);
  await client.request({
    type: 'loadModel',
    tier,
    backend,
    mirrorBase: '/models/',
    preferMirror: true,
  });
  for (const sample of SAMPLES) {
    const started = performance.now();
    const file = await (await fetch(`/dev/fixtures/${sample.fixture}`)).blob();
    await client.request({ type: 'setImage', file, previewMaxSide: 1024 });
    const seg = await client.request({ type: 'segment', hdEdges: true, maxTiles: 6 });
    const { blob } = await client.request({
      type: 'export',
      options: {
        settings: DEFAULT_REFINE_SETTINGS,
        strokes: [],
        layout: { presetId: 'original', autoCrop: false, padding: 0 },
        style: { background: { type: 'transparent' } },
        format: 'webp',
        quality: 0.9,
      },
    });
    // Processed at full resolution for quality, saved at landing-page size like the original.
    await save(`${sample.name}-cutout.webp`, await resizedWebp(blob, ORIGINAL_MAX_SIDE));
    await save(`${sample.name}-original.webp`, await resizedWebp(file, ORIGINAL_MAX_SIDE));
    log(
      `✓ ${sample.name}: ${seg.tiles} HD tiles, ${Math.round(performance.now() - started)} ms, ${Math.round(blob.size / 1024)} KB`,
    );
  }
  document.title = 'samples: done';
  log('done');
}

main().catch((error: unknown) => {
  log(`✗ ${error instanceof Error ? error.message : String(error)}`);
  document.title = 'samples: failed';
});
