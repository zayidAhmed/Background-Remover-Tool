/// <reference lib="webworker" />
/**
 * Engine worker entry: message plumbing only. Requests run one at a time in arrival order
 * (heavy GPU/CPU work must not interleave); a queued `render` is replaced by a newer one so
 * slider drags never build a backlog. `cancel` is handled immediately.
 */
import { EngineHost } from './engineHost';
import {
  EngineError,
  type EngineRequest,
  type ErrorMessage,
  type ProgressEvent,
  type RequestEnvelope,
  type ResultMessage,
} from './inference/protocol';

declare const self: DedicatedWorkerGlobalScope;

interface QueuedJob {
  readonly id: number;
  readonly request: EngineRequest;
  readonly controller: AbortController;
}

const host = new EngineHost();
const queue: QueuedJob[] = [];
const running = new Map<number, AbortController>();
let busy = false;

function postError(requestId: number, error: unknown): void {
  const engineError =
    error instanceof EngineError
      ? error
      : new EngineError('internal', error instanceof Error ? error.message : String(error));
  const message: ErrorMessage = {
    type: 'error',
    requestId,
    code: engineError.code,
    message: engineError.message,
    ...(engineError.reason !== undefined ? { reason: engineError.reason } : {}),
  };
  self.postMessage(message);
}

async function runJob(job: QueuedJob): Promise<void> {
  running.set(job.id, job.controller);
  try {
    if (job.controller.signal.aborted) throw new EngineError('cancelled', 'Cancelled');
    const reply = await host.handle(job.request, {
      signal: job.controller.signal,
      progress: (event) => {
        const message: ProgressEvent = { type: 'progress', requestId: job.id, ...event };
        self.postMessage(message);
      },
    });
    const message: ResultMessage = { type: 'result', requestId: job.id, value: reply.value };
    self.postMessage(message, reply.transfer);
  } catch (error) {
    postError(job.id, error);
  } finally {
    running.delete(job.id);
  }
}

async function drain(): Promise<void> {
  if (busy) return;
  busy = true;
  try {
    for (let job = queue.shift(); job; job = queue.shift()) await runJob(job);
  } finally {
    busy = false;
  }
}

function cancel(targetId: number): boolean {
  const index = queue.findIndex((job) => job.id === targetId);
  if (index >= 0) {
    const [job] = queue.splice(index, 1);
    if (job) postError(job.id, new EngineError('cancelled', 'Cancelled'));
    return true;
  }
  const controller = running.get(targetId);
  controller?.abort();
  return controller !== undefined;
}

self.onmessage = (event: MessageEvent<RequestEnvelope>) => {
  const { id, request } = event.data;
  if (request.type === 'cancel') {
    const message: ResultMessage<'cancel'> = {
      type: 'result',
      requestId: id,
      value: { cancelled: cancel(request.targetId) },
    };
    self.postMessage(message);
    return;
  }
  if (request.type === 'render') {
    // Latest render wins: drop renders still waiting in the queue.
    for (let i = queue.length - 1; i >= 0; i--) {
      const queued = queue[i];
      if (queued?.request.type === 'render') {
        queue.splice(i, 1);
        postError(queued.id, new EngineError('cancelled', 'Superseded by a newer render'));
      }
    }
  }
  queue.push({ id, request, controller: new AbortController() });
  void drain();
};
