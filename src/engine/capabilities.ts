/**
 * Device capability detection and model tier selection. Calibrated against the Phase 0
 * spike (docs/SPIKE.md): on the reference iGPU the CPU (WASM) Compatible tier beat both
 * WebGPU tiers, so the GPU is only chosen when a micro-benchmark says it is fast enough.
 */
import { REFERENCE_GPU_GFLOPS, benchmarkGpu } from './gpuBenchmark';
import manifest from './models/manifest.json';
import type { Backend, TierId } from './types';

/** What we know about the WebGPU adapter. `available` means an adapter was obtained. */
export interface GpuInfo {
  available: boolean;
  vendor?: string;
  architecture?: string;
  isFallback?: boolean;
  shaderF16?: boolean;
  maxStorageBuffersPerShaderStage?: number;
  maxBufferSize?: number;
  /** Benchmark throughput; undefined when not measured or the benchmark failed. */
  gflops?: number;
  /** Why the GPU is unavailable or unusable, when it is. */
  reason?: string;
}

/** Detected device capabilities. */
export interface Capabilities {
  gpu: GpuInfo;
  /** Multithreaded WASM is possible (cross-origin isolated, so SharedArrayBuffer exists). */
  threads: boolean;
  hardwareConcurrency: number;
  deviceMemoryGB?: number;
  isMobile: boolean;
  /** Origin Private File System is available. */
  opfs: boolean;
}

/** Injectable environment for `detectCapabilities` (defaults to the real globals). */
export interface CapabilityEnv {
  navigator: Partial<Navigator> & {
    gpu?: GPU;
    deviceMemory?: number;
    userAgentData?: { mobile?: boolean };
  };
  crossOriginIsolated: boolean;
  benchmark?: (adapter: GPUAdapter) => Promise<number>;
}

/** A runnable tier/backend combination. */
export interface TierOption {
  tier: TierId;
  backend: Backend;
  sizeBytes: number;
  estimatedSeconds?: number;
}

/** Result of `selectTier`. */
export interface TierDecision {
  tier: TierId;
  backend: Backend;
  reason: string;
  alternatives: TierOption[];
}

/** WebGPU tiers need at least this many storage buffers per shader stage. */
export const MIN_STORAGE_BUFFERS_PER_STAGE = 8;
/** The benchmark is abandoned (gflops undefined) after this long. */
export const BENCHMARK_TIMEOUT_MS = 5000;
/** Assumed core count when the browser does not report one (matches the session setup). */
export const DEFAULT_HARDWARE_CONCURRENCY = 4;
/** The Fast tier is chosen automatically only when its estimate is at most this. */
export const FAST_TARGET_SECONDS = 6;
/** WASM threads used for the reference measurements. */
export const REFERENCE_WASM_THREADS = 8;
/** Upper bound on WASM threads (mirrors inference/session.ts). */
export const MAX_WASM_THREADS = 8;
/** Parallelisable share of WASM inference time, for Amdahl scaling across thread counts. */
export const WASM_PARALLEL_FRACTION = 0.9;
/** Devices reporting at most this much memory get the smaller fp16 Compatible model. */
export const LOW_MEMORY_GB = 4;

/** Warm inference seconds measured on the reference machine (docs/SPIKE.md). */
export const REFERENCE_SECONDS: Readonly<
  Record<TierId, Readonly<Partial<Record<Backend, number>>>>
> = {
  fast: { webgpu: 15.7 },
  pro: { webgpu: 21.2 },
  compatible: { wasm: 3.6, webgpu: 6.1 },
  'compatible-fp32': { wasm: 3.8 },
};

const TIER_LABELS: Readonly<Record<TierId, string>> = {
  fast: 'Fast',
  pro: 'Pro',
  compatible: 'Compatible',
  'compatible-fp32': 'Compatible',
};

type Nav = CapabilityEnv['navigator'];

// ---------------------------------------------------------------------------
// Detection
// ---------------------------------------------------------------------------

/** Reads a value, treating a throwing getter as "absent". */
function safeGet<T>(read: () => T): T | undefined {
  try {
    return read();
  } catch {
    return undefined;
  }
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function defaultEnv(): CapabilityEnv {
  const scope = globalThis as { navigator?: Nav; crossOriginIsolated?: boolean };
  return {
    navigator: scope.navigator ?? {},
    crossOriginIsolated: scope.crossOriginIsolated === true,
  };
}

/** True when the adapter can run the WebGPU tiers (unknown limits count as fine). */
export function isGpuUsable(gpu: GpuInfo): boolean {
  const buffers = gpu.maxStorageBuffersPerShaderStage;
  return (
    gpu.available &&
    gpu.isFallback !== true &&
    (buffers === undefined || buffers >= MIN_STORAGE_BUFFERS_PER_STAGE)
  );
}

function describeAdapter(adapter: GPUAdapter): GpuInfo {
  const info = (adapter as { info?: Partial<GPUAdapterInfo> }).info;
  const legacyFallback = (adapter as { isFallbackAdapter?: boolean }).isFallbackAdapter;
  return {
    available: true,
    ...(info?.vendor ? { vendor: info.vendor } : {}),
    ...(info?.architecture ? { architecture: info.architecture } : {}),
    isFallback: info?.isFallbackAdapter ?? legacyFallback ?? false,
    shaderF16: adapter.features.has('shader-f16'),
    maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage,
    maxBufferSize: adapter.limits.maxBufferSize,
  };
}

function unusableReason(gpu: GpuInfo): string | undefined {
  if (gpu.isFallback) return 'Only a software (fallback) GPU adapter is available.';
  const buffers = gpu.maxStorageBuffersPerShaderStage ?? 0;
  if (buffers < MIN_STORAGE_BUFFERS_PER_STAGE) {
    return `The GPU allows only ${buffers} storage buffers per shader stage; ${MIN_STORAGE_BUFFERS_PER_STAGE} are needed.`;
  }
  return undefined;
}

/** Runs the benchmark with a timeout; any failure or nonsense result yields undefined. */
async function runBenchmark(
  benchmark: (adapter: GPUAdapter) => Promise<number>,
  adapter: GPUAdapter,
): Promise<number | undefined> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeout = new Promise<undefined>((resolve) => {
    timer = setTimeout(() => resolve(undefined), BENCHMARK_TIMEOUT_MS);
  });
  try {
    const result = await Promise.race([benchmark(adapter), timeout]);
    return typeof result === 'number' && Number.isFinite(result) && result > 0 ? result : undefined;
  } catch {
    return undefined;
  } finally {
    clearTimeout(timer);
  }
}

async function detectGpu(
  nav: Nav,
  benchmark: (adapter: GPUAdapter) => Promise<number>,
): Promise<GpuInfo> {
  const gpu = safeGet(() => nav.gpu);
  if (!gpu || typeof gpu.requestAdapter !== 'function') {
    return { available: false, reason: 'WebGPU is not supported in this browser.' };
  }
  let adapter: GPUAdapter | null;
  try {
    // No powerPreference: it is ignored on Windows and can hide the only adapter elsewhere.
    adapter = await gpu.requestAdapter();
  } catch (error) {
    return {
      available: false,
      reason: `The WebGPU adapter request failed: ${errorMessage(error)}`,
    };
  }
  if (!adapter) {
    return {
      available: false,
      reason: 'No WebGPU adapter is available (the GPU may be blocklisted or disabled).',
    };
  }
  let info: GpuInfo;
  try {
    info = describeAdapter(adapter);
  } catch (error) {
    return {
      available: false,
      reason: `The WebGPU adapter could not be read: ${errorMessage(error)}`,
    };
  }
  const unusable = unusableReason(info);
  if (unusable) return { ...info, reason: unusable };
  const gflops = await runBenchmark(benchmark, adapter);
  return gflops === undefined ? info : { ...info, gflops };
}

function readHardwareConcurrency(nav: Nav): number {
  const cores = safeGet(() => nav.hardwareConcurrency);
  return typeof cores === 'number' && Number.isInteger(cores) && cores >= 1
    ? cores
    : DEFAULT_HARDWARE_CONCURRENCY;
}

function readDeviceMemory(nav: Nav): number | undefined {
  const memory = safeGet(() => nav.deviceMemory);
  return typeof memory === 'number' && Number.isFinite(memory) && memory > 0 ? memory : undefined;
}

function detectMobile(nav: Nav): boolean {
  const hint = safeGet(() => nav.userAgentData?.mobile);
  if (typeof hint === 'boolean') return hint;
  const ua = safeGet(() => nav.userAgent) ?? '';
  if (/Android|iPhone|iPad|iPod|Mobile|Silk|Kindle/i.test(ua)) return true;
  // iPadOS reports a desktop Mac UA; touch support gives it away (window navigator only).
  const touchPoints = safeGet(() => nav.maxTouchPoints) ?? 0;
  return /Macintosh/.test(ua) && touchPoints > 1;
}

function detectOpfs(nav: Nav): boolean {
  return typeof safeGet(() => nav.storage?.getDirectory) === 'function';
}

/**
 * Detects device capabilities; never throws (failures become `gpu.available = false` with a
 * reason). Requests the adapter without a powerPreference. The GPU benchmark runs only for
 * a usable adapter (not fallback, at least 8 storage buffers per stage); if it fails or
 * exceeds BENCHMARK_TIMEOUT_MS, `gpu.gflops` stays undefined.
 */
export async function detectCapabilities(env: CapabilityEnv = defaultEnv()): Promise<Capabilities> {
  const nav = env.navigator;
  const benchmark = env.benchmark ?? ((adapter: GPUAdapter) => benchmarkGpu(adapter));
  const gpu = await detectGpu(nav, benchmark);
  const deviceMemoryGB = readDeviceMemory(nav);
  return {
    gpu,
    threads: env.crossOriginIsolated === true,
    hardwareConcurrency: readHardwareConcurrency(nav),
    ...(deviceMemoryGB !== undefined ? { deviceMemoryGB } : {}),
    isMobile: detectMobile(nav),
    opfs: detectOpfs(nav),
  };
}

// ---------------------------------------------------------------------------
// Estimates
// ---------------------------------------------------------------------------

/** WASM threads the inference session will use (same policy as inference/session.ts). */
export function wasmThreadCount(caps: Capabilities): number {
  if (!caps.threads) return 1;
  const cores = Number.isFinite(caps.hardwareConcurrency)
    ? Math.floor(caps.hardwareConcurrency)
    : DEFAULT_HARDWARE_CONCURRENCY;
  return Math.min(MAX_WASM_THREADS, Math.max(1, cores - 2));
}

function amdahl(threads: number): number {
  return 1 - WASM_PARALLEL_FRACTION + WASM_PARALLEL_FRACTION / threads;
}

/**
 * Estimated warm inference seconds, scaled from REFERENCE_SECONDS by benchmark GFLOPS
 * (WebGPU) or by WASM thread count with Amdahl's law (WASM). Undefined when there is no
 * reference for the combination or the GPU speed is unknown.
 */
export function estimateSeconds(
  tier: TierId,
  backend: Backend,
  caps: Capabilities,
): number | undefined {
  const reference = REFERENCE_SECONDS[tier][backend];
  if (reference === undefined) return undefined;
  if (backend === 'wasm') {
    return reference * (amdahl(wasmThreadCount(caps)) / amdahl(REFERENCE_WASM_THREADS));
  }
  const gflops = caps.gpu.gflops;
  if (!caps.gpu.available || gflops === undefined || !Number.isFinite(gflops) || gflops <= 0)
    return undefined;
  return reference * (REFERENCE_GPU_GFLOPS / gflops);
}

// ---------------------------------------------------------------------------
// Tier selection
// ---------------------------------------------------------------------------

function modelSize(tier: TierId): number {
  const model = manifest.models.find((m) => m.id === tier);
  if (!model) throw new Error(`Model "${tier}" is missing from models/manifest.json`);
  return model.size;
}

/** The fp16 GPU tiers need a usable adapter with 16-bit shader support. */
function canRunGpuTiers(caps: Capabilities): boolean {
  return isGpuUsable(caps.gpu) && caps.gpu.shaderF16 !== false;
}

/** Compatible variant for this device: fp16 on mobile / low memory, fp32 elsewhere. */
export function compatibleTierFor(caps: Capabilities): 'compatible' | 'compatible-fp32' {
  const lowMemory = caps.deviceMemoryGB !== undefined && caps.deviceMemoryGB <= LOW_MEMORY_GB;
  return caps.isMobile || lowMemory ? 'compatible' : 'compatible-fp32';
}

/** Backend a tier would run on here, or null when it is not feasible on this device. */
function backendFor(tier: TierId, caps: Capabilities): Backend | null {
  if (tier === 'fast' || tier === 'pro') return canRunGpuTiers(caps) ? 'webgpu' : null;
  return 'wasm';
}

function toOption(tier: TierId, backend: Backend, caps: Capabilities): TierOption {
  const estimatedSeconds = estimateSeconds(tier, backend, caps);
  return {
    tier,
    backend,
    sizeBytes: modelSize(tier),
    ...(estimatedSeconds !== undefined ? { estimatedSeconds } : {}),
  };
}

function alternativesTo(chosen: TierId, caps: Capabilities): TierOption[] {
  const compatible = compatibleTierFor(caps);
  const tiers: TierId[] = canRunGpuTiers(caps) ? ['fast', 'pro', compatible] : [compatible];
  return tiers
    .filter((tier) => tier !== chosen)
    .map((tier) => toOption(tier, backendFor(tier, caps) ?? 'wasm', caps));
}

function formatSeconds(seconds: number): string {
  return seconds < 10 ? `${seconds.toFixed(1)} s` : `${Math.round(seconds)} s`;
}

function gpuLimitation(caps: Capabilities): string {
  if (caps.gpu.reason) return caps.gpu.reason;
  if (caps.gpu.shaderF16 === false) return "Your GPU doesn't support 16-bit shaders.";
  return 'No usable GPU was found.';
}

interface Choice {
  readonly tier: TierId;
  readonly backend: Backend;
  readonly reason: string;
}

function automaticChoice(caps: Capabilities): Choice {
  const compatible = compatibleTierFor(caps);
  const cpu = (reason: string): Choice => ({ tier: compatible, backend: 'wasm', reason });
  if (!canRunGpuTiers(caps)) {
    return cpu(`${gpuLimitation(caps)} Compatible runs on the CPU instead.`);
  }
  if (caps.isMobile) return cpu('Compatible is the most reliable choice on mobile devices.');
  const fast = estimateSeconds('fast', 'webgpu', caps);
  if (fast === undefined) {
    return cpu("Your GPU's speed couldn't be measured, so Compatible runs on the CPU.");
  }
  if (fast <= FAST_TARGET_SECONDS) {
    return {
      tier: 'fast',
      backend: 'webgpu',
      reason: `Your GPU should run Fast in about ${formatSeconds(fast)} per image.`,
    };
  }
  return cpu(
    `Your GPU would need about ${formatSeconds(fast)} per image for Fast, so Compatible runs on the CPU.`,
  );
}

/**
 * Picks the model tier and backend. A preferred tier is honoured when feasible (WebGPU
 * tiers need a usable GPU with shader-f16; Fast/Pro never run on WASM). Compatible always
 * runs on WASM: 'compatible' (fp16) on mobile or deviceMemoryGB <= 4, else 'compatible-fp32'.
 * Without a usable GPU, or on mobile, Compatible is chosen; otherwise Fast on WebGPU when
 * its estimate is <= FAST_TARGET_SECONDS, else Compatible. `alternatives` lists the other
 * feasible options with download sizes and estimates.
 */
export function selectTier(caps: Capabilities, prefs?: { preferred?: TierId }): TierDecision {
  const preferred = prefs?.preferred;
  const preferredBackend = preferred ? backendFor(preferred, caps) : null;
  if (preferred && preferredBackend) {
    return {
      tier: preferred,
      backend: preferredBackend,
      reason: `Using ${TIER_LABELS[preferred]}, as you chose.`,
      alternatives: alternativesTo(preferred, caps),
    };
  }
  const choice = automaticChoice(caps);
  const reason = preferred
    ? `${TIER_LABELS[preferred]} needs a capable GPU, which isn't available here, so ${TIER_LABELS[choice.tier]} runs on the CPU instead.`
    : choice.reason;
  return {
    tier: choice.tier,
    backend: choice.backend,
    reason,
    alternatives: alternativesTo(choice.tier, caps),
  };
}
