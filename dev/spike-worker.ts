/// <reference lib="webworker" />
// Dev-only spike: loads one ONNX model and runs it, reporting timings.
import * as ort from 'onnxruntime-web/webgpu';

type Backend = 'webgpu' | 'wasm';
type Request =
  | { type: 'load'; url: string; backend: Backend; profile?: boolean }
  | { type: 'run'; pixels: Float32Array; resolution: number };

interface KernelStat {
  count: number;
  ms: number;
}
const kernelStats = new Map<string, KernelStat>();
let profiling = false;

// Let ORT resolve its runtime files relative to its own module (Vite serves/bundles them).
ort.env.wasm.numThreads = self.crossOriginIsolated
  ? Math.min(8, Math.max(1, (navigator.hardwareConcurrency || 4) - 2))
  : 1;
ort.env.logLevel = 'warning';

let session: ort.InferenceSession | null = null;

function post(message: Record<string, unknown>, transfer: Transferable[] = []): void {
  (self as unknown as DedicatedWorkerGlobalScope).postMessage(message, transfer);
}

self.onmessage = async (event: MessageEvent<Request>) => {
  const request = event.data;
  try {
    if (request.type === 'load') {
      if (session) {
        await session.release();
        session = null;
      }
      profiling = Boolean(request.profile);
      if (profiling) {
        const placements: string[] = [];
        for (const level of ['log', 'info', 'warn', 'error', 'debug'] as const) {
          const original = console[level].bind(console);
          console[level] = (...args: unknown[]) => {
            const text = args.map(String).join(' ');
            if (/VerifyEachNodeIsAssignedToAnEp/.test(text))
              placements.push(text.replace(/^.*AnEp\]\s*/, ''));
            else if (!/\[V:onnxruntime/.test(text)) original(...args);
          };
        }
        (self as unknown as { __placements: string[] }).__placements = placements;
        setTimeout(() => {
          // Summarise op types per provider section: "Node(s) placed on [X]" then "OpType (name)" lines.
          const summary: Record<string, Record<string, number>> = {};
          let provider = '';
          for (const line of placements) {
            const header = /placed on \[(\w+)\]/.exec(line);
            if (header) {
              provider = header[1] as string;
              summary[provider] = {};
              continue;
            }
            const op = /^\s*(\w+)\s*\(([^)]*)\)/.exec(line);
            if (op && provider) {
              const section = /\/(bb|decoder|squeeze_module)[/.]?([\w.]*)/.exec(op[2] as string);
              const key = `${op[1]}@${section ? section[1] : 'other'}`;
              const bucket = summary[provider] as Record<string, number>;
              bucket[key] = (bucket[key] ?? 0) + 1;
            }
          }
          const cpu = Object.entries(summary.CPUExecutionProvider ?? {}).sort(
            (a, b) => b[1] - a[1],
          );
          post({
            type: 'placements',
            lines: [
              `CPU ops: ${cpu.map(([k, n]) => `${k}=${n}`).join(', ')}`,
              ...placements.slice(0, 40),
            ],
          });
        }, 12000);
        ort.env.webgpu.profiling = {
          mode: 'default',
          ondata: (d) => {
            const key = d.kernelType;
            const stat = kernelStats.get(key) ?? { count: 0, ms: 0 };
            kernelStats.set(key, {
              count: stat.count + 1,
              ms: stat.ms + Number(d.endTime - d.startTime) / 1e6,
            });
          },
        };
      }
      const t0 = performance.now();
      const buffer = await (await fetch(request.url)).arrayBuffer();
      const t1 = performance.now();
      session = await ort.InferenceSession.create(new Uint8Array(buffer), {
        executionProviders: [request.backend],
        graphOptimizationLevel: 'all',
        ...(profiling ? { logSeverityLevel: 0 as const, logVerbosityLevel: 0 } : {}),
      });
      const t2 = performance.now();
      post({
        type: 'loaded',
        fetchMs: Math.round(t1 - t0),
        createMs: Math.round(t2 - t1),
        inputNames: session.inputNames,
        outputNames: session.outputNames,
        threads: ort.env.wasm.numThreads,
      });
      return;
    }

    if (!session) throw new Error('No session loaded');
    const { resolution, pixels } = request;
    const input = new ort.Tensor('float32', pixels, [1, 3, resolution, resolution]);
    const inputName = session.inputNames[0] as string;
    const outputName = session.outputNames[0] as string;
    kernelStats.clear();
    const t0 = performance.now();
    const outputs = await session.run({ [inputName]: input });
    const ms = performance.now() - t0;
    if (profiling) {
      const top = [...kernelStats.entries()]
        .sort((a, b) => b[1].ms - a[1].ms)
        .slice(0, 12)
        .map(([k, s]) => `${k}×${s.count}=${Math.round(s.ms)}ms`);
      const gpuMs = [...kernelStats.values()].reduce((sum, s) => sum + s.ms, 0);
      post({ type: 'profile', gpuMs: Math.round(gpuMs), wallMs: Math.round(ms), top });
    }
    const tensor = outputs[outputName] as ort.Tensor;
    const data = (await tensor.getData()) as Float32Array;
    const copy = new Float32Array(data);
    tensor.dispose();
    post({ type: 'result', ms: Math.round(ms), dims: tensor.dims, data: copy }, [copy.buffer]);
  } catch (error) {
    const err = error as Error;
    post({ type: 'error', message: err?.message ?? String(error), stack: err?.stack });
  }
};
