/**
 * Thin wrapper around an ONNX Runtime Web inference session for a BiRefNet model.
 * Runs inside the engine worker. ORT resolves its WASM/MJS runtime files relative to
 * its own module URL, so Vite serves them in dev and bundles them in production.
 */
import * as ort from 'onnxruntime-web/webgpu';
import type { Backend, TierId } from '../types';

export interface SessionHandle {
  readonly tier: TierId;
  readonly backend: Backend;
  readonly resolution: number;
  /** Runs the model on NCHW float32 input of shape [1,3,S,S]; returns raw logits (length S*S). */
  run(input: Float32Array): Promise<Float32Array>;
  release(): Promise<void>;
}

export interface CreateSessionOptions {
  readonly tier: TierId;
  readonly backend: Backend;
  readonly resolution: number;
}

let configured = false;

/** Configures ORT globals once: threads (needs cross-origin isolation) and quiet logging. */
function configureRuntime(): void {
  if (configured) return;
  const isolated = typeof self !== 'undefined' && self.crossOriginIsolated === true;
  const cores = typeof navigator !== 'undefined' ? navigator.hardwareConcurrency || 4 : 4;
  ort.env.wasm.numThreads = isolated ? Math.min(8, Math.max(1, cores - 2)) : 1;
  ort.env.logLevel = 'error';
  configured = true;
}

/** Creates a session from verified model bytes. Throws ORT's error unchanged for classification. */
export async function createSession(
  bytes: Uint8Array,
  options: CreateSessionOptions,
): Promise<SessionHandle> {
  configureRuntime();
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: [options.backend],
    graphOptimizationLevel: 'all',
  });
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  if (!inputName || !outputName) {
    await session.release();
    throw new Error('Load model failed: model has no inputs or outputs');
  }
  const size = options.resolution;

  return {
    tier: options.tier,
    backend: options.backend,
    resolution: size,
    async run(input: Float32Array): Promise<Float32Array> {
      if (input.length !== 3 * size * size) {
        throw new RangeError(`Model input must be 3×${size}×${size}, got ${input.length} values`);
      }
      const tensor = new ort.Tensor('float32', input, [1, 3, size, size]);
      const outputs = await session.run({ [inputName]: tensor });
      const output = outputs[outputName];
      if (!output) throw new Error(`Model returned no "${outputName}" output`);
      try {
        const data = (await output.getData()) as Float32Array;
        if (data.length !== size * size) {
          throw new Error(`Unexpected model output length ${data.length}`);
        }
        return new Float32Array(data);
      } finally {
        output.dispose();
        tensor.dispose();
      }
    },
    release: () => session.release(),
  };
}
