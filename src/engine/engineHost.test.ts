import { describe, expect, it, vi } from 'vitest';
import { EngineHost, type HostContext, type HostDeps } from './engineHost';
import { DecodeError } from './decode/decode';
import type { Capabilities } from './capabilities';
import type { SessionHandle } from './inference/session';
import type { ExportRequestOptions } from './inference/protocol';
import {
  createMatte,
  createRgba,
  DEFAULT_REFINE_SETTINGS,
  type Matte,
  type RgbaImage,
} from './types';

const caps: Capabilities = {
  gpu: { available: true, gflops: 900 },
  threads: true,
  hardwareConcurrency: 8,
  isMobile: false,
  opfs: true,
};

function fakeBitmap(width: number, height: number): ImageBitmap {
  return { width, height, close: vi.fn() } as unknown as ImageBitmap;
}

function session(tier: 'fast' | 'pro' = 'fast'): SessionHandle {
  return {
    tier,
    backend: 'webgpu',
    resolution: 1024,
    run: vi.fn(),
    release: vi.fn(async () => undefined),
  };
}

function ctx(): HostContext & { progress: ReturnType<typeof vi.fn<HostContext['progress']>> } {
  return { signal: new AbortController().signal, progress: vi.fn<HostContext['progress']>() };
}

function solidMatte(width: number, height: number): Matte {
  const m = createMatte(width, height);
  for (let y = Math.floor(height / 4); y < Math.ceil((3 * height) / 4); y++) {
    for (let x = Math.floor(width / 4); x < Math.ceil((3 * width) / 4); x++)
      m.data[y * width + x] = 1;
  }
  return m;
}

function makeDeps(overrides: Partial<HostDeps> = {}): HostDeps {
  return {
    detect: vi.fn(async () => caps),
    select: vi.fn(() => ({
      tier: 'fast' as const,
      backend: 'webgpu' as const,
      reason: 'ok',
      alternatives: [],
    })),
    load: vi.fn(async () => ({ session: session(), createMs: 1200, fromCache: false })),
    decode: vi.fn(async () => ({
      bitmap: fakeBitmap(400, 300),
      format: 'jpeg' as const,
      width: 400,
      height: 300,
      originalWidth: 400,
      originalHeight: 300,
      downscaled: false,
    })),
    segment: vi.fn(async () => ({ matte: solidMatte(64, 64), tiles: 0 })),
    refine: vi.fn(({ guide }: { guide: RgbaImage }) => ({
      alpha: solidMatte(guide.width, guide.height),
      foreground: createRgba(guide.width, guide.height),
    })),
    toRgba: vi.fn((bitmap: ImageBitmap) => createRgba(bitmap.width, bitmap.height)),
    toBitmap: vi.fn(async (image: RgbaImage) => fakeBitmap(image.width, image.height)),
    exportImage: {
      mask: vi.fn(async () => new Blob(['m'])),
      composite: vi.fn(async () => ({ blob: new Blob(['c']), width: 10, height: 10 })),
    },
    now: (() => {
      let t = 0;
      return () => (t += 100);
    })(),
    ...overrides,
  };
}

async function ready(host: EngineHost): Promise<void> {
  await host.handle({ type: 'loadModel', tier: 'fast', backend: 'webgpu' }, ctx());
  await host.handle({ type: 'setImage', file: new Blob(['x']), previewMaxSide: 200 }, ctx());
  await host.handle({ type: 'segment', hdEdges: false }, ctx());
}

const exportOptions = (overrides: Partial<ExportRequestOptions> = {}): ExportRequestOptions => ({
  settings: DEFAULT_REFINE_SETTINGS,
  strokes: [],
  layout: { presetId: 'original', autoCrop: false, padding: 0 },
  style: { background: { type: 'transparent' } },
  format: 'png',
  quality: 0.92,
  ...overrides,
});

describe('EngineHost', () => {
  it('detects capabilities once and reuses them', async () => {
    const deps = makeDeps();
    const host = new EngineHost(deps);
    await host.handle({ type: 'init' }, ctx());
    await host.handle({ type: 'selectTier', preferred: 'pro' }, ctx());
    expect(deps.detect).toHaveBeenCalledTimes(1);
    expect(deps.select).toHaveBeenCalledWith(caps, { preferred: 'pro' });
  });

  it('loads a model, reports progress and reuses an identical session', async () => {
    const deps = makeDeps({
      load: vi.fn(async (options) => {
        options.onDownload?.({ loaded: 5, total: 10, source: 'hf', phase: 'downloading' });
        options.onWarmup?.();
        return { session: session(), createMs: 900, fromCache: false };
      }),
    });
    const host = new EngineHost(deps);
    const c = ctx();
    const first = await host.handle({ type: 'loadModel', tier: 'fast', backend: 'webgpu' }, c);
    expect(first.value).toMatchObject({ createMs: 900, fromCache: false });
    expect(c.progress).toHaveBeenCalledWith(
      expect.objectContaining({ stage: 'download', fraction: 0.5 }),
    );
    expect(c.progress).toHaveBeenCalledWith({ stage: 'warmup' });
    const again = await host.handle({ type: 'loadModel', tier: 'fast', backend: 'webgpu' }, ctx());
    expect(again.value).toMatchObject({ createMs: 0, fromCache: true });
    expect(deps.load).toHaveBeenCalledTimes(1);
  });

  it('releases the previous session when switching tiers', async () => {
    const first = session('fast');
    const deps = makeDeps({
      load: vi
        .fn()
        .mockResolvedValueOnce({ session: first, createMs: 1, fromCache: false })
        .mockResolvedValueOnce({ session: session('pro'), createMs: 1, fromCache: false }),
    });
    const host = new EngineHost(deps);
    await host.handle({ type: 'loadModel', tier: 'fast', backend: 'webgpu' }, ctx());
    await host.handle({ type: 'loadModel', tier: 'pro', backend: 'webgpu' }, ctx());
    expect(first.release).toHaveBeenCalledOnce();
  });

  it('decodes an image and builds a preview no larger than requested', async () => {
    const deps = makeDeps();
    const host = new EngineHost(deps);
    const reply = await host.handle(
      { type: 'setImage', file: new Blob(['x']), previewMaxSide: 200 },
      ctx(),
    );
    expect(reply.value).toMatchObject({
      width: 400,
      height: 300,
      format: 'jpeg',
      previewWidth: 200,
      previewHeight: 150,
    });
    expect(reply.transfer).toHaveLength(1);
    await host.handle({ type: 'loadModel', tier: 'fast', backend: 'webgpu' }, ctx());
    await host.handle({ type: 'segment', hdEdges: false }, ctx());
    await host.handle({ type: 'render', settings: DEFAULT_REFINE_SETTINGS, strokes: [] }, ctx());
    const refineArgs = (deps.refine as ReturnType<typeof vi.fn>).mock.calls[0]?.[0];
    expect(refineArgs.guide.width).toBe(200);
    expect(refineArgs.guide.height).toBe(150);
    expect(refineArgs.scale).toBeCloseTo(0.5);
  });

  it('maps decode failures to decode-failed', async () => {
    const deps = makeDeps({
      decode: vi.fn(async () => {
        throw new DecodeError('TIFF is not supported', 'unsupported');
      }),
    });
    await expect(
      new EngineHost(deps).handle(
        { type: 'setImage', file: new Blob(), previewMaxSide: 100 },
        ctx(),
      ),
    ).rejects.toMatchObject({ code: 'decode-failed', message: 'TIFF is not supported' });
  });

  it('requires a model, an image and a matte in order', async () => {
    const host = new EngineHost(makeDeps());
    await expect(host.handle({ type: 'segment', hdEdges: false }, ctx())).rejects.toMatchObject({
      code: 'no-model',
    });
    await host.handle({ type: 'loadModel', tier: 'fast', backend: 'webgpu' }, ctx());
    await expect(host.handle({ type: 'segment', hdEdges: false }, ctx())).rejects.toMatchObject({
      code: 'no-image',
    });
    await host.handle({ type: 'setImage', file: new Blob(['x']), previewMaxSide: 100 }, ctx());
    await expect(
      host.handle({ type: 'render', settings: DEFAULT_REFINE_SETTINGS, strokes: [] }, ctx()),
    ).rejects.toMatchObject({ code: 'no-matte' });
  });

  it('classifies inference failures and aborts', async () => {
    const failing = makeDeps({
      segment: vi.fn().mockRejectedValue(new Error('GPUDevice was lost')),
    });
    const host = new EngineHost(failing);
    await host.handle({ type: 'loadModel', tier: 'fast', backend: 'webgpu' }, ctx());
    await host.handle({ type: 'setImage', file: new Blob(['x']), previewMaxSide: 100 }, ctx());
    await expect(host.handle({ type: 'segment', hdEdges: true }, ctx())).rejects.toMatchObject({
      code: 'inference-failed',
      reason: 'device-lost',
    });

    const aborting = makeDeps({
      segment: vi.fn().mockRejectedValue(new DOMException('stop', 'AbortError')),
    });
    const host2 = new EngineHost(aborting);
    await host2.handle({ type: 'loadModel', tier: 'fast', backend: 'webgpu' }, ctx());
    await host2.handle({ type: 'setImage', file: new Blob(['x']), previewMaxSide: 100 }, ctx());
    await expect(host2.handle({ type: 'segment', hdEdges: true }, ctx())).rejects.toMatchObject({
      code: 'cancelled',
    });
  });

  it('renders bitmaps, bounds and an outline only when requested', async () => {
    const deps = makeDeps();
    const host = new EngineHost(deps);
    await ready(host);
    const plain = await host.handle(
      { type: 'render', settings: DEFAULT_REFINE_SETTINGS, strokes: [] },
      ctx(),
    );
    expect(plain.transfer).toHaveLength(2);
    expect(plain.value).toMatchObject({ width: 200, height: 150 });
    expect((plain.value as { bounds: unknown }).bounds).toMatchObject({ x: 50, y: 37 });
    const outlined = await host.handle(
      { type: 'render', settings: DEFAULT_REFINE_SETTINGS, strokes: [], outlineWidthPx: 8 },
      ctx(),
    );
    expect(outlined.transfer).toHaveLength(3);
  });

  it('exports a composition or a bare mask at full resolution', async () => {
    const deps = makeDeps();
    const host = new EngineHost(deps);
    await ready(host);
    const c = ctx();
    await host.handle({ type: 'export', options: exportOptions() }, c);
    const refineArgs = (deps.refine as ReturnType<typeof vi.fn>).mock.calls.at(-1)?.[0];
    expect(refineArgs.guide.width).toBe(400);
    expect(refineArgs.scale).toBe(1);
    expect(deps.exportImage.composite).toHaveBeenCalledOnce();
    expect(c.progress).toHaveBeenCalledWith({ stage: 'encode' });
    await host.handle({ type: 'export', options: exportOptions({ maskOnly: true }) }, ctx());
    expect(deps.exportImage.mask).toHaveBeenCalledOnce();
  });

  it('wraps unexpected export errors', async () => {
    const deps = makeDeps({
      exportImage: {
        mask: vi.fn(),
        composite: vi.fn().mockRejectedValue(new Error('webp unsupported')),
      },
    });
    const host = new EngineHost(deps);
    await ready(host);
    await expect(
      host.handle({ type: 'export', options: exportOptions() }, ctx()),
    ).rejects.toMatchObject({
      code: 'export-failed',
      message: 'webp unsupported',
    });
  });

  it('releases the image and session on dispose', async () => {
    const s = session();
    const bitmap = fakeBitmap(400, 300);
    const deps = makeDeps({
      load: vi.fn(async () => ({ session: s, createMs: 1, fromCache: false })),
      decode: vi.fn(async () => ({
        bitmap,
        format: 'png' as const,
        width: 400,
        height: 300,
        originalWidth: 400,
        originalHeight: 300,
        downscaled: false,
      })),
    });
    const host = new EngineHost(deps);
    await ready(host);
    await host.handle({ type: 'dispose' }, ctx());
    expect(s.release).toHaveBeenCalledOnce();
    expect(bitmap.close).toHaveBeenCalled();
    await expect(
      host.handle({ type: 'render', settings: DEFAULT_REFINE_SETTINGS, strokes: [] }, ctx()),
    ).rejects.toMatchObject({ code: 'no-image' });
  });
});
