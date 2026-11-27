import { describe, expect, it, vi } from 'vitest';
import { loadModel, storeKey, type ModelLoaderDeps } from './modelLoader';
import { DownloadError } from './models/downloader';
import { getModel } from './models/manifest';
import { MemoryChunkStore } from './models/store';
import type { SessionHandle } from './inference/session';

function fakeSession(): SessionHandle {
  return {
    tier: 'fast',
    backend: 'webgpu',
    resolution: 1024,
    run: async () => new Float32Array(),
    release: async () => undefined,
  };
}

function deps(
  overrides: Partial<ModelLoaderDeps> = {},
): ModelLoaderDeps & { store: MemoryChunkStore } {
  const store = new MemoryChunkStore();
  let clock = 0;
  return {
    store,
    openStore: vi.fn(async () => store),
    download: vi.fn(async () => new Uint8Array([1, 2, 3])),
    create: vi.fn(async () => fakeSession()),
    now: () => (clock += 250),
    ...overrides,
  };
}

describe('storeKey', () => {
  it('strips the .onnx extension', () => {
    expect(storeKey(getModel('fast'))).toBe('birefnet-lite-1024-fp16-40598960');
  });
});

describe('loadModel', () => {
  it('rejects a backend the tier cannot run on', async () => {
    await expect(loadModel({ tier: 'fast', backend: 'wasm' }, deps())).rejects.toMatchObject({
      code: 'internal',
    });
  });

  it('downloads, creates a session and reports timing', async () => {
    const d = deps();
    const onWarmup = vi.fn();
    const loaded = await loadModel({ tier: 'compatible-fp32', backend: 'wasm', onWarmup }, d);
    expect(loaded.createMs).toBe(250);
    expect(loaded.fromCache).toBe(false);
    expect(onWarmup).toHaveBeenCalledOnce();
    const call = (d.download as ReturnType<typeof vi.fn>).mock.calls[0]?.[0];
    expect(call.expectedSize).toBe(getModel('compatible-fp32').size);
    expect(call.sources[0]).toContain('huggingface.co');
    expect(d.create).toHaveBeenCalledWith(expect.any(Uint8Array), {
      tier: 'compatible-fp32',
      backend: 'wasm',
      resolution: 512,
    });
  });

  it('reports fromCache when the store already holds the verified model', async () => {
    const d = deps();
    const model = getModel('fast');
    vi.spyOn(d.store, 'completeMeta').mockResolvedValue({ sha256: model.sha256, size: model.size });
    const loaded = await loadModel({ tier: 'fast', backend: 'webgpu' }, d);
    expect(loaded.fromCache).toBe(true);
  });

  it('passes mirror preferences through to the source list', async () => {
    const d = deps();
    await loadModel({ tier: 'fast', backend: 'webgpu', mirrorBase: '/m/', preferMirror: true }, d);
    const call = (d.download as ReturnType<typeof vi.fn>).mock.calls[0]?.[0];
    expect(call.sources[0]).toBe('/m/birefnet-lite-1024-fp16-40598960.onnx');
  });

  it('clears a corrupt cache and downloads once more', async () => {
    const create = vi
      .fn()
      .mockRejectedValueOnce(new Error('Load model failed: protobuf parsing failed'))
      .mockResolvedValueOnce(fakeSession());
    const d = deps({ create });
    const clear = vi.spyOn(d.store, 'clear');
    await loadModel({ tier: 'fast', backend: 'webgpu' }, d);
    expect(clear).toHaveBeenCalledOnce();
    expect(d.download).toHaveBeenCalledTimes(2);
  });

  it('gives up after a second corrupt load', async () => {
    const create = vi.fn().mockRejectedValue(new Error('Load model failed'));
    await expect(
      loadModel({ tier: 'fast', backend: 'webgpu' }, deps({ create })),
    ).rejects.toMatchObject({
      code: 'inference-failed',
    });
  });

  it('maps other session errors to inference-failed with a reason', async () => {
    const create = vi.fn().mockRejectedValue(new Error('no available backend found'));
    await expect(
      loadModel({ tier: 'fast', backend: 'webgpu' }, deps({ create })),
    ).rejects.toMatchObject({
      code: 'inference-failed',
      reason: 'backend-unavailable',
    });
  });

  it('maps download failures and aborts', async () => {
    const failing = vi.fn().mockRejectedValue(new DownloadError('network', 'all sources failed'));
    await expect(
      loadModel({ tier: 'fast', backend: 'webgpu' }, deps({ download: failing })),
    ).rejects.toMatchObject({
      code: 'download-failed',
    });
    const aborted = vi.fn().mockRejectedValue(new DownloadError('aborted', 'stop'));
    await expect(
      loadModel({ tier: 'fast', backend: 'webgpu' }, deps({ download: aborted })),
    ).rejects.toMatchObject({
      code: 'cancelled',
    });
  });
});
