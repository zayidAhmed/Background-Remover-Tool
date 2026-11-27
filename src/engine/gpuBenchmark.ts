/**
 * Short WebGPU fp32 matrix-multiply micro-benchmark. Its GFLOPS figure lets tier selection
 * tell a capable discrete GPU from an integrated one, where the CPU (WASM) path can be
 * faster (see docs/SPIKE.md).
 */

/** GFLOPS this benchmark achieves on the reference iGPU (AMD Vega 7); calibrate in the browser. */
export const REFERENCE_GPU_GFLOPS: number = 150;

/** Matrix side length (N×N · N×N). */
export const MATMUL_SIZE = 512;
/** Workgroup tile side; the kernel runs TILE×TILE invocations per workgroup. */
const TILE = 16;
const DEFAULT_BUDGET_MS = 300;
/** Stop growing a submission once it takes this long (amortises submit/readback latency). */
const TARGET_SUBMIT_MS = 25;
const MAX_DISPATCHES_PER_SUBMIT = 64;
/** Hard cap on timed submissions, so a stalled clock cannot loop forever. */
const MAX_SUBMITS = 256;
/** Mirrors GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST (the globals are absent outside browsers). */
const STORAGE_COPY_DST = 0x0080 | 0x0008;

/** Thrown when the benchmark cannot run or produces no usable timing. */
export class GpuBenchmarkError extends Error {
  constructor(message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'GpuBenchmarkError';
  }
}

/** Floating-point operations for `count` N×N matrix multiplies (one multiply-add = 2 FLOPs). */
export function matmulFlops(n: number, count: number): number {
  return 2 * n * n * n * count;
}

/**
 * Throughput in GFLOPS for `flops` operations completed in `elapsedMs` milliseconds.
 * @throws RangeError for non-positive or non-finite timings, or negative FLOP counts.
 */
export function computeGflops(flops: number, elapsedMs: number): number {
  if (!Number.isFinite(elapsedMs) || elapsedMs <= 0) {
    throw new RangeError(`computeGflops: elapsed time must be positive, got ${elapsedMs}`);
  }
  if (!Number.isFinite(flops) || flops < 0) {
    throw new RangeError(`computeGflops: FLOP count must be non-negative, got ${flops}`);
  }
  return flops / (elapsedMs * 1e6);
}

/**
 * WGSL for a shared-memory tiled C = A·B over N×N row-major f32 matrices, one output
 * element per invocation. Dispatch with (N / tile, N / tile) workgroups.
 * @throws RangeError when `n` is not a positive multiple of `tile`.
 */
export function buildMatmulShader(n: number, tile: number): string {
  if (!Number.isInteger(n) || !Number.isInteger(tile) || tile <= 0 || n <= 0 || n % tile !== 0) {
    throw new RangeError(`buildMatmulShader: ${n} must be a positive multiple of ${tile}`);
  }
  return /* wgsl */ `
const N: u32 = ${n}u;
const TILE: u32 = ${tile}u;

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;

var<workgroup> tileA: array<f32, ${tile * tile}>;
var<workgroup> tileB: array<f32, ${tile * tile}>;

@compute @workgroup_size(${tile}, ${tile})
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = gid.y;
  let col = gid.x;
  let slot = lid.y * TILE + lid.x;
  var acc: f32 = 0.0;
  for (var t: u32 = 0u; t < N; t = t + TILE) {
    tileA[slot] = a[row * N + t + lid.x];
    tileB[slot] = b[(t + lid.y) * N + col];
    workgroupBarrier();
    for (var k: u32 = 0u; k < TILE; k = k + 1u) {
      acc = fma(tileA[lid.y * TILE + k], tileB[k * TILE + lid.x], acc);
    }
    workgroupBarrier();
  }
  c[row * N + col] = acc;
}
`;
}

interface MatmulKernel {
  readonly pipeline: GPUComputePipeline;
  readonly bindGroup: GPUBindGroup;
}

function createInputs(device: GPUDevice): GPUBuffer[] {
  const values = new Float32Array(MATMUL_SIZE * MATMUL_SIZE);
  for (let i = 0; i < values.length; i++) values[i] = ((i % 13) - 6) / 64;
  return [0, 1, 2].map((index) => {
    const buffer = device.createBuffer({ size: values.byteLength, usage: STORAGE_COPY_DST });
    if (index < 2) device.queue.writeBuffer(buffer, 0, values);
    return buffer;
  });
}

async function createKernel(device: GPUDevice): Promise<MatmulKernel> {
  const buffers = createInputs(device);
  const module = device.createShaderModule({ code: buildMatmulShader(MATMUL_SIZE, TILE) });
  let pipeline: GPUComputePipeline;
  try {
    pipeline = await device.createComputePipelineAsync({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
  } catch (cause) {
    throw new GpuBenchmarkError('The benchmark shader failed to compile.', { cause });
  }
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
  });
  return { pipeline, bindGroup };
}

function submitDispatches(device: GPUDevice, kernel: MatmulKernel, count: number): void {
  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(kernel.pipeline);
  pass.setBindGroup(0, kernel.bindGroup);
  const groups = MATMUL_SIZE / TILE;
  for (let i = 0; i < count; i++) pass.dispatchWorkgroups(groups, groups);
  pass.end();
  device.queue.submit([encoder.finish()]);
}

/** Waits for submitted work, failing fast if the device is lost meanwhile. */
function workWaiter(device: GPUDevice): () => Promise<void> {
  // Mapped to a resolved value so a later loss (e.g. destroy()) never becomes an unhandled rejection.
  const lost = device.lost.then((info) => info);
  return async () => {
    const outcome = await Promise.race([device.queue.onSubmittedWorkDone().then(() => null), lost]);
    if (outcome)
      throw new GpuBenchmarkError(`The GPU device was lost: ${outcome.message || outcome.reason}`);
  };
}

/** Builds the kernel and runs one warm-up dispatch inside error scopes. */
async function prepare(device: GPUDevice, waitForWork: () => Promise<void>): Promise<MatmulKernel> {
  device.pushErrorScope('out-of-memory');
  device.pushErrorScope('validation');
  let kernel: MatmulKernel | null = null;
  let failure: unknown = null;
  try {
    kernel = await createKernel(device);
    submitDispatches(device, kernel, 1);
    await waitForWork();
  } catch (error) {
    failure = error;
  }
  // Always pop both scopes so the device's scope stack stays balanced.
  const validation = await device.popErrorScope();
  const outOfMemory = await device.popErrorScope();
  if (failure !== null || kernel === null) throw failure;
  const gpuError = validation ?? outOfMemory;
  if (gpuError) throw new GpuBenchmarkError(`GPU benchmark error: ${gpuError.message}`);
  return kernel;
}

/**
 * Runs the matmul kernel on `device` until about `budgetMs` (per `now`) has elapsed,
 * doubling the dispatches per submission until each takes ~25 ms, and returns the best
 * observed GFLOPS. Does not destroy the device.
 * @throws GpuBenchmarkError on GPU errors, device loss, or when no timing could be taken.
 */
export async function measureMatmul(
  device: GPUDevice,
  budgetMs: number,
  now: () => number,
): Promise<number> {
  const waitForWork = workWaiter(device);
  const kernel = await prepare(device, waitForWork);

  let perSubmit = 1;
  let best = 0;
  const start = now();
  for (let submits = 0; submits < MAX_SUBMITS; submits++) {
    const t0 = now();
    submitDispatches(device, kernel, perSubmit);
    await waitForWork();
    const elapsed = now() - t0;
    if (elapsed > 0)
      best = Math.max(best, computeGflops(matmulFlops(MATMUL_SIZE, perSubmit), elapsed));
    if (elapsed < TARGET_SUBMIT_MS && perSubmit < MAX_DISPATCHES_PER_SUBMIT) perSubmit *= 2;
    if (now() - start >= budgetMs) break;
  }
  if (best <= 0) throw new GpuBenchmarkError('The GPU benchmark could not be timed.');
  return best;
}

/**
 * Runs a short fp32 matrix-multiply compute benchmark (512×512, 16×16 workgroups, repeated
 * dispatches for ~`budgetMs`, timed with `queue.onSubmittedWorkDone`) and returns achieved
 * GFLOPS. Creates and destroys its own GPUDevice, which consumes `adapter`.
 * @throws RangeError for an invalid budget; GpuBenchmarkError on any GPU failure.
 */
export async function benchmarkGpu(
  adapter: GPUAdapter,
  budgetMs: number = DEFAULT_BUDGET_MS,
): Promise<number> {
  if (!Number.isFinite(budgetMs) || budgetMs <= 0) {
    throw new RangeError(`benchmarkGpu: budget must be a positive number of ms, got ${budgetMs}`);
  }
  let device: GPUDevice;
  try {
    device = await adapter.requestDevice();
  } catch (cause) {
    throw new GpuBenchmarkError('Could not create a GPU device for the benchmark.', { cause });
  }
  try {
    return await measureMatmul(device, budgetMs, () => performance.now());
  } catch (cause) {
    throw cause instanceof GpuBenchmarkError
      ? cause
      : new GpuBenchmarkError('The GPU benchmark failed.', { cause });
  } finally {
    device.destroy();
  }
}
