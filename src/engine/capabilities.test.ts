import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  BENCHMARK_TIMEOUT_MS,
  FAST_TARGET_SECONDS,
  REFERENCE_SECONDS,
  REFERENCE_WASM_THREADS,
  WASM_PARALLEL_FRACTION,
  detectCapabilities,
  estimateSeconds,
  isGpuUsable,
  selectTier,
  wasmThreadCount,
  type Capabilities,
  type CapabilityEnv,
  type GpuInfo,
  type TierDecision,
} from './capabilities';
import { REFERENCE_GPU_GFLOPS } from './gpuBenchmark';
import manifest from './models/manifest.json';
import type { TierId } from './types';

const DESKTOP_UA =
  'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36';
const IPHONE_UA =
  'Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1';
const ANDROID_UA =
  'Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36';
const IPAD_DESKTOP_UA =
  'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15';

function sizeOf(tier: TierId): number {
  const model = manifest.models.find((m) => m.id === tier);
  if (!model) throw new Error(`missing ${tier}`);
  return model.size;
}

// ---------------------------------------------------------------------------
// detectCapabilities
// ---------------------------------------------------------------------------

interface AdapterOptions {
  vendor?: string;
  architecture?: string;
  isFallback?: boolean;
  f16?: boolean;
  storageBuffers?: number;
  maxBufferSize?: number;
}

function fakeAdapter(options: AdapterOptions = {}): GPUAdapter {
  return {
    info: {
      vendor: options.vendor ?? 'amd',
      architecture: options.architecture ?? 'gcn-5',
      device: '',
      description: '',
      isFallbackAdapter: options.isFallback ?? false,
    },
    features: new Set(options.f16 === false ? [] : ['shader-f16']),
    limits: {
      maxStorageBuffersPerShaderStage: options.storageBuffers ?? 16,
      maxBufferSize: options.maxBufferSize ?? 2 ** 31,
    },
    requestDevice: vi.fn(),
  } as unknown as GPUAdapter;
}

function fakeGpu(requestAdapter: () => Promise<GPUAdapter | null>): GPU {
  return { requestAdapter: vi.fn(requestAdapter) } as unknown as GPU;
}

function makeEnv(
  overrides: Partial<CapabilityEnv> & { nav?: Record<string, unknown> } = {},
): CapabilityEnv {
  const { nav, ...rest } = overrides;
  return {
    navigator: {
      hardwareConcurrency: 12,
      userAgent: DESKTOP_UA,
      deviceMemory: 8,
      storage: { getDirectory: vi.fn() } as unknown as StorageManager,
      ...nav,
    } as CapabilityEnv['navigator'],
    crossOriginIsolated: true,
    benchmark: vi.fn(async () => 150),
    ...rest,
  };
}

describe('detectCapabilities', () => {
  afterEach(() => {
    vi.useRealTimers();
  });

  it('reports no GPU when WebGPU is missing', async () => {
    const benchmark = vi.fn(async () => 100);
    const caps = await detectCapabilities(makeEnv({ benchmark }));
    expect(caps.gpu.available).toBe(false);
    expect(caps.gpu.reason).toMatch(/WebGPU/);
    expect(benchmark).not.toHaveBeenCalled();
  });

  it('reports no GPU when the adapter is null', async () => {
    const caps = await detectCapabilities(makeEnv({ nav: { gpu: fakeGpu(async () => null) } }));
    expect(caps.gpu.available).toBe(false);
    expect(caps.gpu.reason).toMatch(/adapter/i);
  });

  it('never throws when requestAdapter throws', async () => {
    const gpu = fakeGpu(async () => {
      throw new Error('GPU process crashed');
    });
    const caps = await detectCapabilities(makeEnv({ nav: { gpu } }));
    expect(caps.gpu.available).toBe(false);
    expect(caps.gpu.reason).toContain('GPU process crashed');
  });

  it('requests the adapter without a power preference', async () => {
    const gpu = fakeGpu(async () => fakeAdapter());
    await detectCapabilities(makeEnv({ nav: { gpu } }));
    expect(gpu.requestAdapter).toHaveBeenCalledTimes(1);
    expect(gpu.requestAdapter).toHaveBeenCalledWith();
  });

  it('reads adapter details and benchmarks a usable adapter', async () => {
    const adapter = fakeAdapter({
      vendor: 'nvidia',
      architecture: 'ada',
      maxBufferSize: 4 * 2 ** 30,
    });
    const benchmark = vi.fn(async () => 1234);
    const caps = await detectCapabilities(
      makeEnv({ nav: { gpu: fakeGpu(async () => adapter) }, benchmark }),
    );
    expect(benchmark).toHaveBeenCalledWith(adapter);
    expect(caps.gpu).toEqual({
      available: true,
      vendor: 'nvidia',
      architecture: 'ada',
      isFallback: false,
      shaderF16: true,
      maxStorageBuffersPerShaderStage: 16,
      maxBufferSize: 4 * 2 ** 30,
      gflops: 1234,
    });
    expect(isGpuUsable(caps.gpu)).toBe(true);
  });

  it('skips the benchmark for fallback adapters', async () => {
    const benchmark = vi.fn(async () => 5);
    const gpu = fakeGpu(async () => fakeAdapter({ isFallback: true }));
    const caps = await detectCapabilities(makeEnv({ nav: { gpu }, benchmark }));
    expect(benchmark).not.toHaveBeenCalled();
    expect(caps.gpu.isFallback).toBe(true);
    expect(caps.gpu.gflops).toBeUndefined();
    expect(caps.gpu.reason).toMatch(/fallback|software/i);
    expect(isGpuUsable(caps.gpu)).toBe(false);
  });

  it('skips the benchmark when too few storage buffers are available', async () => {
    const benchmark = vi.fn(async () => 5);
    const gpu = fakeGpu(async () => fakeAdapter({ storageBuffers: 4 }));
    const caps = await detectCapabilities(makeEnv({ nav: { gpu }, benchmark }));
    expect(benchmark).not.toHaveBeenCalled();
    expect(caps.gpu.maxStorageBuffersPerShaderStage).toBe(4);
    expect(caps.gpu.reason).toMatch(/storage buffers/i);
    expect(isGpuUsable(caps.gpu)).toBe(false);
  });

  it('leaves gflops undefined when the benchmark throws', async () => {
    const benchmark = vi.fn(async () => {
      throw new Error('shader compile failed');
    });
    const caps = await detectCapabilities(
      makeEnv({ nav: { gpu: fakeGpu(async () => fakeAdapter()) }, benchmark }),
    );
    expect(caps.gpu.available).toBe(true);
    expect(caps.gpu.gflops).toBeUndefined();
  });

  it('ignores non-positive or non-finite benchmark results', async () => {
    for (const value of [0, -3, Number.NaN, Number.POSITIVE_INFINITY]) {
      const caps = await detectCapabilities(
        makeEnv({ nav: { gpu: fakeGpu(async () => fakeAdapter()) }, benchmark: async () => value }),
      );
      expect(caps.gpu.gflops).toBeUndefined();
    }
  });

  it('gives up on a benchmark that never finishes', async () => {
    vi.useFakeTimers();
    const pending = detectCapabilities(
      makeEnv({
        nav: { gpu: fakeGpu(async () => fakeAdapter()) },
        benchmark: () => new Promise<number>(() => {}),
      }),
    );
    await vi.advanceTimersByTimeAsync(BENCHMARK_TIMEOUT_MS + 1);
    const caps = await pending;
    expect(caps.gpu.available).toBe(true);
    expect(caps.gpu.gflops).toBeUndefined();
  });

  it('reads threads, cores, memory and OPFS', async () => {
    const caps = await detectCapabilities(makeEnv());
    expect(caps.threads).toBe(true);
    expect(caps.hardwareConcurrency).toBe(12);
    expect(caps.deviceMemoryGB).toBe(8);
    expect(caps.isMobile).toBe(false);
    expect(caps.opfs).toBe(true);
  });

  it('disables threads without cross-origin isolation and handles missing fields', async () => {
    const caps = await detectCapabilities({
      navigator: { userAgent: DESKTOP_UA },
      crossOriginIsolated: false,
    });
    expect(caps.threads).toBe(false);
    expect(caps.hardwareConcurrency).toBe(4);
    expect(caps.deviceMemoryGB).toBeUndefined();
    expect(caps.opfs).toBe(false);
    expect(caps.gpu.available).toBe(false);
  });

  it.each([
    ['userAgentData.mobile', { userAgentData: { mobile: true } }, true],
    [
      'userAgentData desktop wins over UA',
      { userAgentData: { mobile: false }, userAgent: ANDROID_UA },
      false,
    ],
    ['iPhone UA', { userAgent: IPHONE_UA }, true],
    ['Android UA', { userAgent: ANDROID_UA }, true],
    ['iPad with desktop UA', { userAgent: IPAD_DESKTOP_UA, maxTouchPoints: 5 }, true],
    ['Mac desktop', { userAgent: IPAD_DESKTOP_UA, maxTouchPoints: 0 }, false],
    ['Windows desktop', { userAgent: DESKTOP_UA }, false],
  ])('detects mobile from %s', async (_label, nav, expected) => {
    const caps = await detectCapabilities(makeEnv({ nav }));
    expect(caps.isMobile).toBe(expected);
  });

  it('never throws when navigator getters throw', async () => {
    const hostile = {
      get gpu(): GPU {
        throw new Error('denied');
      },
      get hardwareConcurrency(): number {
        throw new Error('denied');
      },
    };
    const caps = await detectCapabilities({
      navigator: hostile as CapabilityEnv['navigator'],
      crossOriginIsolated: true,
    });
    expect(caps.gpu.available).toBe(false);
    expect(caps.hardwareConcurrency).toBe(4);
  });

  it('works with the real globals', async () => {
    const caps = await detectCapabilities();
    expect(typeof caps.threads).toBe('boolean');
    expect(caps.hardwareConcurrency).toBeGreaterThanOrEqual(1);
  });
});

// ---------------------------------------------------------------------------
// estimateSeconds / selectTier
// ---------------------------------------------------------------------------

const USABLE_GPU: GpuInfo = {
  available: true,
  vendor: 'amd',
  architecture: 'gcn-5',
  isFallback: false,
  shaderF16: true,
  maxStorageBuffersPerShaderStage: 16,
  maxBufferSize: 2 ** 31,
};

/** The spike machine: Ryzen 5 5600G (12 threads) + Vega 7. */
const REFERENCE_CAPS: Capabilities = {
  gpu: { ...USABLE_GPU, gflops: REFERENCE_GPU_GFLOPS },
  threads: true,
  hardwareConcurrency: 12,
  deviceMemoryGB: 8,
  isMobile: false,
  opfs: true,
};

function caps(overrides: Partial<Capabilities> = {}, gpu: Partial<GpuInfo> = {}): Capabilities {
  return {
    ...REFERENCE_CAPS,
    ...overrides,
    gpu: { ...REFERENCE_CAPS.gpu, ...gpu, ...overrides.gpu },
  };
}

const NO_GPU: GpuInfo = { available: false, reason: 'WebGPU is not supported in this browser.' };

describe('wasmThreadCount', () => {
  it('mirrors the session thread policy', () => {
    expect(wasmThreadCount(caps())).toBe(8);
    expect(wasmThreadCount(caps({ hardwareConcurrency: 8 }))).toBe(6);
    expect(wasmThreadCount(caps({ hardwareConcurrency: 2 }))).toBe(1);
    expect(wasmThreadCount(caps({ hardwareConcurrency: 64 }))).toBe(8);
    expect(wasmThreadCount(caps({ threads: false }))).toBe(1);
  });
});

describe('estimateSeconds', () => {
  it('reproduces the reference measurements on the reference machine', () => {
    expect(REFERENCE_WASM_THREADS).toBe(8);
    expect(estimateSeconds('fast', 'webgpu', REFERENCE_CAPS)).toBeCloseTo(15.7, 6);
    expect(estimateSeconds('pro', 'webgpu', REFERENCE_CAPS)).toBeCloseTo(21.2, 6);
    expect(estimateSeconds('compatible', 'wasm', REFERENCE_CAPS)).toBeCloseTo(3.6, 6);
    expect(estimateSeconds('compatible-fp32', 'wasm', REFERENCE_CAPS)).toBeCloseTo(3.8, 6);
    expect(REFERENCE_SECONDS.fast.webgpu).toBe(15.7);
  });

  it('scales GPU estimates inversely with gflops', () => {
    const strong = caps({}, { gflops: REFERENCE_GPU_GFLOPS * 4 });
    expect(estimateSeconds('fast', 'webgpu', strong)).toBeCloseTo(15.7 / 4, 6);
    expect(estimateSeconds('pro', 'webgpu', strong)).toBeCloseTo(21.2 / 4, 6);
  });

  it('is undefined for GPU tiers without a benchmark result', () => {
    expect(estimateSeconds('fast', 'webgpu', caps({}, { gflops: undefined }))).toBeUndefined();
    expect(estimateSeconds('pro', 'webgpu', caps({ gpu: NO_GPU }))).toBeUndefined();
  });

  it('is undefined for combinations without a reference', () => {
    expect(estimateSeconds('fast', 'wasm', REFERENCE_CAPS)).toBeUndefined();
    expect(estimateSeconds('compatible-fp32', 'webgpu', REFERENCE_CAPS)).toBeUndefined();
  });

  it('scales WASM estimates with the available threads (Amdahl)', () => {
    const p = WASM_PARALLEL_FRACTION;
    const amdahl = (n: number): number => (1 - p + p / n) / (1 - p + p / REFERENCE_WASM_THREADS);
    const single = caps({ threads: false });
    const quad = caps({ hardwareConcurrency: 4 });
    expect(estimateSeconds('compatible', 'wasm', single)).toBeCloseTo(3.6 * amdahl(1), 6);
    expect(estimateSeconds('compatible', 'wasm', quad)).toBeCloseTo(3.6 * amdahl(2), 6);
    const values = [1, 2, 4, 8].map((n) =>
      estimateSeconds('compatible', 'wasm', caps({ hardwareConcurrency: n + 2 })),
    ) as number[];
    for (let i = 1; i < values.length; i++) expect(values[i]).toBeLessThan(values[i - 1] as number);
  });

  it('does not depend on the GPU for WASM', () => {
    expect(estimateSeconds('compatible', 'wasm', caps({ gpu: NO_GPU }))).toBeCloseTo(3.6, 6);
  });
});

function expectInvariants(decision: TierDecision): void {
  expect(decision.reason.length).toBeGreaterThan(10);
  if (decision.tier === 'fast' || decision.tier === 'pro') expect(decision.backend).toBe('webgpu');
  else expect(decision.backend).toBe('wasm');
  for (const option of decision.alternatives) {
    expect(option.tier === decision.tier && option.backend === decision.backend).toBe(false);
    expect(option.sizeBytes).toBe(sizeOf(option.tier));
    if (option.tier === 'fast' || option.tier === 'pro') expect(option.backend).toBe('webgpu');
    else expect(option.backend).toBe('wasm');
  }
}

describe('selectTier', () => {
  it('exports the fast target', () => {
    expect(FAST_TARGET_SECONDS).toBe(6);
  });

  it('uses compatible-fp32 on WASM without a GPU on desktop', () => {
    const decision = selectTier(caps({ gpu: NO_GPU }));
    expect(decision).toMatchObject({ tier: 'compatible-fp32', backend: 'wasm', alternatives: [] });
    expectInvariants(decision);
  });

  it('falls back to WASM for a fallback adapter', () => {
    const decision = selectTier(caps({}, { isFallback: true, gflops: undefined }));
    expect(decision).toMatchObject({ tier: 'compatible-fp32', backend: 'wasm', alternatives: [] });
    expectInvariants(decision);
  });

  it('falls back to WASM when the adapter has too few storage buffers', () => {
    const decision = selectTier(
      caps({}, { maxStorageBuffersPerShaderStage: 4, gflops: undefined }),
    );
    expect(decision).toMatchObject({ tier: 'compatible-fp32', backend: 'wasm', alternatives: [] });
  });

  it('picks compatible on WASM for a weak GPU like the reference iGPU', () => {
    const decision = selectTier(REFERENCE_CAPS);
    expect(decision.tier).toBe('compatible-fp32');
    expect(decision.backend).toBe('wasm');
    expect(decision.alternatives).toEqual([
      {
        tier: 'fast',
        backend: 'webgpu',
        sizeBytes: sizeOf('fast'),
        estimatedSeconds: expect.closeTo(15.7, 6),
      },
      {
        tier: 'pro',
        backend: 'webgpu',
        sizeBytes: sizeOf('pro'),
        estimatedSeconds: expect.closeTo(21.2, 6),
      },
    ]);
    expect(decision.reason).toMatch(/GPU/);
    expectInvariants(decision);
  });

  it('picks fast on WebGPU for a strong GPU', () => {
    const decision = selectTier(caps({}, { gflops: 2000 }));
    expect(decision.tier).toBe('fast');
    expect(decision.backend).toBe('webgpu');
    expect(decision.alternatives.map((o) => `${o.tier}/${o.backend}`)).toEqual([
      'pro/webgpu',
      'compatible-fp32/wasm',
    ]);
    const compat = decision.alternatives.find((o) => o.tier === 'compatible-fp32');
    expect(compat?.estimatedSeconds).toBeCloseTo(3.8, 6);
    expectInvariants(decision);
  });

  it('picks fast when its estimate is just under the target', () => {
    const gflops = (15.7 * REFERENCE_GPU_GFLOPS) / (FAST_TARGET_SECONDS - 0.01);
    expect(selectTier(caps({}, { gflops })).tier).toBe('fast');
    const slower = (15.7 * REFERENCE_GPU_GFLOPS) / (FAST_TARGET_SECONDS + 0.01);
    expect(selectTier(caps({}, { gflops: slower })).tier).toBe('compatible-fp32');
  });

  it('picks compatible when the GPU speed is unknown', () => {
    const decision = selectTier(caps({}, { gflops: undefined }));
    expect(decision.tier).toBe('compatible-fp32');
    expect(decision.alternatives.map((o) => o.tier)).toEqual(['fast', 'pro']);
    for (const option of decision.alternatives) expect(option.estimatedSeconds).toBeUndefined();
    expectInvariants(decision);
  });

  it('defaults to fp16 compatible on mobile even with a strong GPU', () => {
    const decision = selectTier(caps({ isMobile: true, deviceMemoryGB: 8 }, { gflops: 5000 }));
    expect(decision).toMatchObject({ tier: 'compatible', backend: 'wasm' });
    expect(decision.alternatives.map((o) => o.tier)).toEqual(['fast', 'pro']);
    expectInvariants(decision);
  });

  it('uses fp16 compatible on mobile without a GPU', () => {
    const decision = selectTier(caps({ isMobile: true, gpu: NO_GPU }));
    expect(decision).toMatchObject({ tier: 'compatible', backend: 'wasm', alternatives: [] });
  });

  it('uses fp16 compatible on low-memory desktops', () => {
    expect(selectTier(caps({ deviceMemoryGB: 4, gpu: NO_GPU })).tier).toBe('compatible');
    expect(selectTier(caps({ deviceMemoryGB: 2 })).tier).toBe('compatible');
    expect(selectTier(caps({ deviceMemoryGB: 8, gpu: NO_GPU })).tier).toBe('compatible-fp32');
    expect(selectTier(caps({ deviceMemoryGB: undefined, gpu: NO_GPU })).tier).toBe(
      'compatible-fp32',
    );
  });

  it('honours a preferred pro tier on a usable GPU', () => {
    const decision = selectTier(REFERENCE_CAPS, { preferred: 'pro' });
    expect(decision).toMatchObject({ tier: 'pro', backend: 'webgpu' });
    expect(decision.alternatives.map((o) => `${o.tier}/${o.backend}`)).toEqual([
      'fast/webgpu',
      'compatible-fp32/wasm',
    ]);
    expect(decision.reason).toMatch(/Pro/);
    expectInvariants(decision);
  });

  it('honours a preferred fast tier even when it is slow', () => {
    const decision = selectTier(REFERENCE_CAPS, { preferred: 'fast' });
    expect(decision).toMatchObject({ tier: 'fast', backend: 'webgpu' });
    expectInvariants(decision);
  });

  it('honours a preferred fast tier on mobile with a usable GPU', () => {
    const decision = selectTier(caps({ isMobile: true }), { preferred: 'fast' });
    expect(decision).toMatchObject({ tier: 'fast', backend: 'webgpu' });
  });

  it('refuses a preferred fast tier without a usable GPU', () => {
    const decision = selectTier(caps({ gpu: NO_GPU }), { preferred: 'fast' });
    expect(decision).toMatchObject({ tier: 'compatible-fp32', backend: 'wasm', alternatives: [] });
    expect(decision.reason).toMatch(/Fast/);
    expectInvariants(decision);
  });

  it('refuses a preferred pro tier on a fallback adapter', () => {
    const decision = selectTier(caps({}, { isFallback: true }), { preferred: 'pro' });
    expect(decision).toMatchObject({ tier: 'compatible-fp32', backend: 'wasm' });
    expect(decision.reason).toMatch(/Pro/);
  });

  it('refuses fp16 GPU tiers when the adapter lacks shader-f16', () => {
    const decision = selectTier(caps({}, { shaderF16: false, gflops: 5000 }), {
      preferred: 'fast',
    });
    expect(decision).toMatchObject({ tier: 'compatible-fp32', backend: 'wasm', alternatives: [] });
  });

  it('honours an explicit compatible variant', () => {
    expect(selectTier(REFERENCE_CAPS, { preferred: 'compatible' })).toMatchObject({
      tier: 'compatible',
      backend: 'wasm',
    });
    const mobile = selectTier(caps({ isMobile: true, gpu: NO_GPU }), {
      preferred: 'compatible-fp32',
    });
    expect(mobile).toMatchObject({ tier: 'compatible-fp32', backend: 'wasm' });
    expectInvariants(mobile);
  });

  it('lists the device compatible variant as the alternative to a preferred GPU tier', () => {
    const decision = selectTier(caps({ isMobile: true }), { preferred: 'pro' });
    expect(decision.alternatives.map((o) => o.tier)).toEqual(['fast', 'compatible']);
  });

  it('keeps the invariants across a matrix of devices and preferences', () => {
    const gpus: GpuInfo[] = [
      NO_GPU,
      { ...USABLE_GPU, gflops: 50 },
      { ...USABLE_GPU, gflops: 150 },
      { ...USABLE_GPU, gflops: 3000 },
      { ...USABLE_GPU },
      { ...USABLE_GPU, isFallback: true },
      { ...USABLE_GPU, maxStorageBuffersPerShaderStage: 4 },
    ];
    const preferences: Array<TierId | undefined> = [
      undefined,
      'fast',
      'pro',
      'compatible',
      'compatible-fp32',
    ];
    for (const gpu of gpus) {
      for (const isMobile of [false, true]) {
        for (const deviceMemoryGB of [undefined, 2, 8]) {
          for (const preferred of preferences) {
            const decision = selectTier(
              { ...REFERENCE_CAPS, gpu, isMobile, deviceMemoryGB },
              preferred ? { preferred } : undefined,
            );
            expectInvariants(decision);
          }
        }
      }
    }
  });
});
