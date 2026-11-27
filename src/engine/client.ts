/**
 * Main-thread client for the engine worker: promise-based, typed requests with progress
 * callbacks and AbortSignal cancellation. The worker (and with it ONNX Runtime) is only
 * created on first use, keeping the landing page light.
 */
import {
  EngineError,
  type EngineRequest,
  type EngineResponseMap,
  type ProgressEvent,
  type RequestEnvelope,
  type RequestType,
  type WorkerMessage,
} from './inference/protocol';

export interface RequestOptions {
  readonly signal?: AbortSignal;
  readonly onProgress?: (event: ProgressEvent) => void;
  readonly transfer?: Transferable[];
}

interface Pending {
  readonly resolve: (value: unknown) => void;
  readonly reject: (error: EngineError) => void;
  readonly onProgress: ((event: ProgressEvent) => void) | undefined;
  readonly cleanup: () => void;
}

/** Minimal Worker surface so the client can be tested with a fake. */
export interface WorkerLike {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  terminate(): void;
  onmessage: ((event: MessageEvent<WorkerMessage>) => void) | null;
  onerror: ((event: ErrorEvent) => void) | null;
}

export type WorkerFactory = () => WorkerLike;

const defaultFactory: WorkerFactory = () =>
  new Worker(new URL('./worker.ts', import.meta.url), {
    type: 'module',
    name: 'imageforge-engine',
  }) as WorkerLike;

export class EngineClient {
  private worker: WorkerLike | null = null;
  private nextId = 1;
  private readonly pending = new Map<number, Pending>();
  private readonly listeners = new Set<(event: ProgressEvent) => void>();
  private readonly factory: WorkerFactory;

  constructor(factory: WorkerFactory = defaultFactory) {
    this.factory = factory;
  }

  /** Subscribes to every progress event; returns an unsubscribe function. */
  onProgress(listener: (event: ProgressEvent) => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  /** Sends a typed request and resolves with its typed result. */
  request<T extends RequestType>(
    request: Extract<EngineRequest, { type: T }>,
    options: RequestOptions = {},
  ): Promise<EngineResponseMap[T]> {
    const worker = this.ensureWorker();
    const id = this.nextId++;
    return new Promise<EngineResponseMap[T]>((resolve, reject) => {
      if (options.signal?.aborted) {
        reject(new EngineError('cancelled', 'Cancelled'));
        return;
      }
      const onAbort = (): void => this.cancel(id);
      options.signal?.addEventListener('abort', onAbort, { once: true });
      this.pending.set(id, {
        resolve: resolve as (value: unknown) => void,
        reject,
        onProgress: options.onProgress,
        cleanup: () => options.signal?.removeEventListener('abort', onAbort),
      });
      const envelope: RequestEnvelope = { id, request };
      worker.postMessage(envelope, options.transfer ?? []);
    });
  }

  /** Asks the worker to cancel a request (queued requests are dropped immediately). */
  cancel(targetId: number): void {
    if (!this.worker || !this.pending.has(targetId)) return;
    const envelope: RequestEnvelope = { id: this.nextId++, request: { type: 'cancel', targetId } };
    this.worker.postMessage(envelope);
  }

  /** Terminates the worker and rejects everything in flight. */
  terminate(): void {
    this.worker?.terminate();
    this.worker = null;
    this.failAll(new EngineError('cancelled', 'Engine stopped'));
  }

  private ensureWorker(): WorkerLike {
    if (this.worker) return this.worker;
    const worker = this.factory();
    worker.onmessage = (event) => this.handleMessage(event.data);
    worker.onerror = (event) => {
      event.preventDefault?.();
      this.worker?.terminate();
      this.worker = null;
      this.failAll(
        new EngineError('internal', event.message || 'The engine crashed. Please try again.'),
      );
    };
    this.worker = worker;
    return worker;
  }

  private handleMessage(message: WorkerMessage): void {
    const pending = this.pending.get(message.requestId);
    if (message.type === 'progress') {
      pending?.onProgress?.(message);
      for (const listener of this.listeners) listener(message);
      return;
    }
    if (!pending) return;
    this.pending.delete(message.requestId);
    pending.cleanup();
    if (message.type === 'result') pending.resolve(message.value);
    else pending.reject(new EngineError(message.code, message.message, message.reason));
  }

  private failAll(error: EngineError): void {
    for (const [id, pending] of this.pending) {
      pending.cleanup();
      pending.reject(error);
      this.pending.delete(id);
    }
  }
}
