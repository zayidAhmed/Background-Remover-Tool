import { describe, expect, it, vi } from 'vitest';
import {
  GpuBenchmarkError,
  MATMUL_SIZE,
  REFERENCE_GPU_GFLOPS,
  benchmarkGpu,
  buildMatmulShader,
  computeGflops,
  matmulFlops,
  measureMatmul,
} from './gpuBenchmark';

interface FakeDeviceOptions {
  /** Simulated GPU time per dispatch, in ms of the fake clock. */
  readonly msPerDispatch?: number;
  /** Real delay before onSubmittedWorkDone resolves (for benchmarkGpu with the real clock). */
  readonly realDelayMs?: number;
  readonly validationError?: string;
  readonly lost?: boolean;
  readonly pipelineError?: Error;
}

function createFakeDevice(options: FakeDeviceOptions = {}) {
  const clock = { t: 0 };
  let inFlight = 0;
  const submits: number[] = [];
  const device = {
    lost: options.lost
      ? Promise.resolve({ reason: 'unknown', message: 'GPU hung' })
      : new Promise<GPUDeviceLostInfo>(() => {}),
    createBuffer: vi.fn(() => ({ destroy: vi.fn() })),
    createShaderModule: vi.fn(() => ({})),
    createComputePipelineAsync: vi.fn(async () => {
      if (options.pipelineError) throw options.pipelineError;
      return { getBindGroupLayout: vi.fn(() => ({})) };
    }),
    createBindGroup: vi.fn(() => ({})),
    createCommandEncoder: vi.fn(() => {
      let dispatches = 0;
      return {
        beginComputePass: () => ({
          setPipeline: vi.fn(),
          setBindGroup: vi.fn(),
          dispatchWorkgroups: vi.fn((x: number, y: number) => {
            expect([x, y]).toEqual([MATMUL_SIZE / 16, MATMUL_SIZE / 16]);
            dispatches++;
          }),
          end: vi.fn(),
        }),
        finish: () => ({ dispatches }),
      };
    }),
    queue: {
      writeBuffer: vi.fn(),
      submit: vi.fn((buffers: Array<{ dispatches: number }>) => {
        for (const b of buffers) {
          inFlight += b.dispatches;
          submits.push(b.dispatches);
        }
      }),
      onSubmittedWorkDone: vi.fn(async () => {
        if (options.realDelayMs)
          await new Promise((resolve) => setTimeout(resolve, options.realDelayMs));
        clock.t += inFlight * (options.msPerDispatch ?? 1);
        inFlight = 0;
      }),
    },
    pushErrorScope: vi.fn(),
    popErrorScope: vi.fn(async () =>
      options.validationError ? { message: options.validationError } : null,
    ),
    destroy: vi.fn(),
  };
  return { device, clock, submits, gpuDevice: device as unknown as GPUDevice };
}

function adapterFor(gpuDevice: GPUDevice): GPUAdapter {
  return { requestDevice: vi.fn(async () => gpuDevice) } as unknown as GPUAdapter;
}

describe('pure helpers', () => {
  it('exposes the reference GFLOPS', () => {
    expect(REFERENCE_GPU_GFLOPS).toBe(150);
  });

  it('counts 2·n³ FLOPs per matrix multiply', () => {
    expect(matmulFlops(512, 1)).toBe(268_435_456);
    expect(matmulFlops(512, 3)).toBe(3 * 268_435_456);
    expect(matmulFlops(2, 1)).toBe(16);
  });

  it('converts FLOPs and milliseconds to GFLOPS', () => {
    expect(computeGflops(268_435_456, 100)).toBeCloseTo(2.68435456, 9);
    expect(computeGflops(1e9, 1000)).toBe(1);
  });

  it('rejects invalid timings', () => {
    expect(() => computeGflops(1e9, 0)).toThrow(RangeError);
    expect(() => computeGflops(1e9, -1)).toThrow(RangeError);
    expect(() => computeGflops(1e9, Number.NaN)).toThrow(RangeError);
    expect(() => computeGflops(-1, 10)).toThrow(RangeError);
  });

  it('builds a tiled WGSL kernel for the configured size', () => {
    const wgsl = buildMatmulShader(MATMUL_SIZE, 16);
    expect(wgsl).toContain('@workgroup_size(16, 16)');
    expect(wgsl).toContain(`${MATMUL_SIZE}u`);
    expect(wgsl).toContain('workgroupBarrier()');
    expect(() => buildMatmulShader(500, 16)).toThrow(RangeError);
  });
});

describe('measureMatmul', () => {
  it('reports the throughput of the simulated device', async () => {
    const { clock, submits, gpuDevice } = createFakeDevice({ msPerDispatch: 2 });
    const gflops = await measureMatmul(gpuDevice, 200, () => clock.t);
    expect(gflops).toBeCloseTo(matmulFlops(MATMUL_SIZE, 1) / 2e6, 6);
    expect(submits[0]).toBe(1);
    expect(submits.length).toBeGreaterThan(2);
    expect(Math.max(...submits)).toBeGreaterThan(1);
    expect(clock.t).toBeGreaterThanOrEqual(200);
  });

  it('stops after the budget even on a slow device', async () => {
    const { clock, submits, gpuDevice } = createFakeDevice({ msPerDispatch: 500 });
    const gflops = await measureMatmul(gpuDevice, 100, () => clock.t);
    expect(submits).toEqual([1, 1]);
    expect(gflops).toBeCloseTo(matmulFlops(MATMUL_SIZE, 1) / 500e6, 6);
  });

  it('throws when the device reports a validation error', async () => {
    const { clock, gpuDevice } = createFakeDevice({ validationError: 'Invalid ShaderModule' });
    await expect(measureMatmul(gpuDevice, 50, () => clock.t)).rejects.toThrow(
      /Invalid ShaderModule/,
    );
  });

  it('throws when pipeline creation fails', async () => {
    const { clock, gpuDevice } = createFakeDevice({
      pipelineError: new Error('GPUPipelineError: bad'),
    });
    await expect(measureMatmul(gpuDevice, 50, () => clock.t)).rejects.toBeInstanceOf(
      GpuBenchmarkError,
    );
  });

  it('throws when the device is lost', async () => {
    const { clock, gpuDevice } = createFakeDevice({ lost: true, realDelayMs: 5 });
    await expect(measureMatmul(gpuDevice, 50, () => clock.t)).rejects.toThrow(/lost/i);
  });

  it('throws when the clock never advances', async () => {
    const { gpuDevice } = createFakeDevice({ msPerDispatch: 0 });
    await expect(measureMatmul(gpuDevice, 50, () => 0)).rejects.toBeInstanceOf(GpuBenchmarkError);
  });
});

describe('benchmarkGpu', () => {
  it('creates, measures and destroys its own device', async () => {
    const { device, gpuDevice } = createFakeDevice({ realDelayMs: 2 });
    const adapter = adapterFor(gpuDevice);
    const gflops = await benchmarkGpu(adapter, 15);
    expect(gflops).toBeGreaterThan(0);
    expect(Number.isFinite(gflops)).toBe(true);
    expect(adapter.requestDevice).toHaveBeenCalledTimes(1);
    expect(device.destroy).toHaveBeenCalledTimes(1);
  });

  it('destroys the device when measuring fails', async () => {
    const { device, gpuDevice } = createFakeDevice({ validationError: 'boom' });
    await expect(benchmarkGpu(adapterFor(gpuDevice), 15)).rejects.toBeInstanceOf(GpuBenchmarkError);
    expect(device.destroy).toHaveBeenCalledTimes(1);
  });

  it('wraps requestDevice failures', async () => {
    const adapter = {
      requestDevice: vi.fn(async () => {
        throw new Error('adapter consumed');
      }),
    } as unknown as GPUAdapter;
    const error = await benchmarkGpu(adapter, 15).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(GpuBenchmarkError);
    expect((error as GpuBenchmarkError).cause).toBeInstanceOf(Error);
  });

  it('rejects invalid budgets', async () => {
    const { gpuDevice } = createFakeDevice();
    await expect(benchmarkGpu(adapterFor(gpuDevice), 0)).rejects.toThrow(RangeError);
    await expect(benchmarkGpu(adapterFor(gpuDevice), Number.NaN)).rejects.toThrow(RangeError);
  });
});
