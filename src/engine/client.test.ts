import { describe, expect, it, vi } from 'vitest';
import { EngineClient, type WorkerLike } from './client';
import { EngineError, type RequestEnvelope, type WorkerMessage } from './inference/protocol';

class FakeWorker implements WorkerLike {
  readonly posted: Array<{ message: unknown; transfer?: Transferable[] }> = [];
  onmessage: ((event: MessageEvent<WorkerMessage>) => void) | null = null;
  onerror: ((event: ErrorEvent) => void) | null = null;
  terminated = false;

  postMessage(message: unknown, transfer?: Transferable[]): void {
    this.posted.push({ message, ...(transfer ? { transfer } : {}) });
  }

  terminate(): void {
    this.terminated = true;
  }

  emit(message: WorkerMessage): void {
    this.onmessage?.({ data: message } as MessageEvent<WorkerMessage>);
  }

  lastEnvelope(): RequestEnvelope {
    return this.posted.at(-1)?.message as RequestEnvelope;
  }
}

function setup(): {
  client: EngineClient;
  workers: FakeWorker[];
  factory: ReturnType<typeof vi.fn>;
} {
  const workers: FakeWorker[] = [];
  const factory = vi.fn(() => {
    const worker = new FakeWorker();
    workers.push(worker);
    return worker;
  });
  return { client: new EngineClient(factory), workers, factory };
}

describe('EngineClient', () => {
  it('creates the worker lazily on the first request', () => {
    const { client, factory } = setup();
    expect(factory).not.toHaveBeenCalled();
    void client.request({ type: 'init' });
    expect(factory).toHaveBeenCalledTimes(1);
    void client.request({ type: 'init' });
    expect(factory).toHaveBeenCalledTimes(1);
  });

  it('resolves a request with the matching result and ignores other ids', async () => {
    const { client, workers } = setup();
    const promise = client.request({ type: 'segment', hdEdges: false });
    const worker = workers[0] as FakeWorker;
    const { id } = worker.lastEnvelope();
    worker.emit({ type: 'result', requestId: id + 100, value: { ms: 1, tiles: 0 } });
    worker.emit({ type: 'result', requestId: id, value: { ms: 42, tiles: 3 } });
    await expect(promise).resolves.toEqual({ ms: 42, tiles: 3 });
  });

  it('passes transferables through to postMessage', () => {
    const { client, workers } = setup();
    const buffer = new ArrayBuffer(8);
    void client.request({ type: 'init' }, { transfer: [buffer] });
    expect(workers[0]?.posted[0]?.transfer).toEqual([buffer]);
  });

  it('forwards progress to the request callback and global listeners', async () => {
    const { client, workers } = setup();
    const perRequest = vi.fn();
    const global = vi.fn();
    const unsubscribe = client.onProgress(global);
    const promise = client.request({ type: 'segment', hdEdges: true }, { onProgress: perRequest });
    const worker = workers[0] as FakeWorker;
    const { id } = worker.lastEnvelope();
    worker.emit({ type: 'progress', requestId: id, stage: 'inference', fraction: 0.5 });
    unsubscribe();
    worker.emit({ type: 'progress', requestId: id, stage: 'inference', fraction: 1 });
    worker.emit({ type: 'result', requestId: id, value: { ms: 1, tiles: 0 } });
    await promise;
    expect(perRequest).toHaveBeenCalledTimes(2);
    expect(global).toHaveBeenCalledTimes(1);
    expect(global.mock.calls[0]?.[0]).toMatchObject({ stage: 'inference', fraction: 0.5 });
  });

  it('rejects with an EngineError carrying the worker error code', async () => {
    const { client, workers } = setup();
    const promise = client.request({ type: 'render', settings: {} as never, strokes: [] });
    const worker = workers[0] as FakeWorker;
    worker.emit({
      type: 'error',
      requestId: worker.lastEnvelope().id,
      code: 'no-matte',
      message: 'nope',
    });
    await expect(promise).rejects.toMatchObject({
      name: 'EngineError',
      code: 'no-matte',
      message: 'nope',
    });
  });

  it('sends a cancel request when the signal aborts', () => {
    const { client, workers } = setup();
    const controller = new AbortController();
    void client
      .request({ type: 'segment', hdEdges: false }, { signal: controller.signal })
      .catch(() => undefined);
    const worker = workers[0] as FakeWorker;
    const { id } = worker.lastEnvelope();
    controller.abort();
    expect(worker.lastEnvelope().request).toEqual({ type: 'cancel', targetId: id });
  });

  it('rejects immediately when the signal is already aborted', async () => {
    const { client } = setup();
    const controller = new AbortController();
    controller.abort();
    await expect(
      client.request({ type: 'init' }, { signal: controller.signal }),
    ).rejects.toBeInstanceOf(EngineError);
  });

  it('fails all pending requests when the worker crashes, then recreates it', async () => {
    const { client, workers, factory } = setup();
    const a = client.request({ type: 'init' });
    const b = client.request({ type: 'segment', hdEdges: false });
    const worker = workers[0] as FakeWorker;
    worker.onerror?.({ message: 'boom', preventDefault: () => undefined } as ErrorEvent);
    await expect(a).rejects.toMatchObject({ code: 'internal', message: 'boom' });
    await expect(b).rejects.toMatchObject({ code: 'internal' });
    expect(worker.terminated).toBe(true);
    void client.request({ type: 'init' });
    expect(factory).toHaveBeenCalledTimes(2);
  });

  it('terminate rejects in-flight requests as cancelled', async () => {
    const { client, workers } = setup();
    const promise = client.request({ type: 'init' });
    client.terminate();
    await expect(promise).rejects.toMatchObject({ code: 'cancelled' });
    expect(workers[0]?.terminated).toBe(true);
  });

  it('cancel is a no-op for unknown requests', () => {
    const { client, workers } = setup();
    void client.request({ type: 'init' });
    const before = workers[0]?.posted.length;
    client.cancel(999);
    expect(workers[0]?.posted.length).toBe(before);
  });
});
