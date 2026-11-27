import { createHash } from 'node:crypto';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { Mock } from 'vitest';
import { DownloadError, defaultRetryDelayMs, downloadModel } from './downloader';
import type { DownloadOptions, DownloadProgress } from './downloader';
import { MemoryChunkStore } from './store';
import type { ChunkStore } from './store';

// ---------------------------------------------------------------------------
// Test fixtures: deterministic content and a Range-aware mock server.
// ---------------------------------------------------------------------------

const SIZE = 1000;
const content = Uint8Array.from({ length: SIZE }, (_, i) => (i * 31 + 7) & 0xff);
const SHA = createHash('sha256').update(content).digest('hex');
const HF = 'https://huggingface.co/org/repo/resolve/abc/onnx/model.onnx';
const MIRROR = '/models/model.onnx';

interface RouteOptions {
  /** Bytes served by this route (defaults to the reference content). */
  readonly body?: Uint8Array;
  /** Forced status for every request (e.g. 404). */
  readonly status?: number;
  /** Respond 200 with the full body even when a Range header is sent. */
  readonly ignoreRange?: boolean;
  /** Respond 416 to every ranged request. */
  readonly rangeStatus?: 416;
  /** Reject the fetch promise itself (connection failure) for these request numbers. */
  readonly rejectRequests?: readonly number[];
  /** Error the body stream after this many bytes, per request number on this route. */
  readonly failAfter?: Readonly<Record<number, number>>;
  /** Keep the stream open forever after the delivered bytes. */
  readonly hangAfter?: number;
  /** Override the Content-Range start reported on 206 responses. */
  readonly contentRangeStart?: number;
  readonly chunkSize?: number;
}

interface RecordedRequest {
  readonly url: string;
  readonly range: string | null;
}

function bodyStream(
  data: Uint8Array,
  chunkSize: number,
  failAfter?: number,
  hangAfter?: number,
): ReadableStream<Uint8Array> {
  let offset = 0;
  return new ReadableStream<Uint8Array>({
    pull(controller): Promise<void> | void {
      if (hangAfter !== undefined && offset >= hangAfter) return new Promise<void>(() => undefined);
      if (failAfter !== undefined && offset >= failAfter) {
        controller.error(new TypeError('network connection lost'));
        return;
      }
      if (offset >= data.byteLength) {
        controller.close();
        return;
      }
      const limit = Math.min(data.byteLength, failAfter ?? Infinity, hangAfter ?? Infinity);
      const end = Math.min(offset + chunkSize, limit);
      controller.enqueue(data.slice(offset, end));
      offset = end;
    },
  });
}

function createServer(routes: Readonly<Record<string, RouteOptions>>): {
  fetchFn: Mock<typeof fetch>;
  requests: RecordedRequest[];
} {
  const requests: RecordedRequest[] = [];
  const counts = new Map<string, number>();
  const fetchFn = vi.fn<typeof fetch>(async (input, init) => {
    const url = String(input);
    const range = new Headers(init?.headers).get('range');
    requests.push({ url, range });
    const n = counts.get(url) ?? 0;
    counts.set(url, n + 1);
    const route = routes[url];
    if (!route) return new Response(null, { status: 404 });
    if (route.rejectRequests?.includes(n)) throw new TypeError('Failed to fetch');
    if (route.status !== undefined) return new Response(null, { status: route.status });

    const body = route.body ?? content;
    const chunkSize = route.chunkSize ?? 64;
    const match = /^bytes=(\d+)-$/.exec(range ?? '');
    if (match && !route.ignoreRange) {
      const start = Number(match[1]);
      if (route.rangeStatus === 416 || start >= body.byteLength) {
        return new Response(null, {
          status: 416,
          headers: { 'Content-Range': `bytes */${body.byteLength}` },
        });
      }
      const reported = route.contentRangeStart ?? start;
      return new Response(
        bodyStream(body.subarray(start), chunkSize, route.failAfter?.[n], route.hangAfter),
        {
          status: 206,
          headers: {
            'Content-Range': `bytes ${reported}-${body.byteLength - 1}/${body.byteLength}`,
          },
        },
      );
    }
    return new Response(bodyStream(body, chunkSize, route.failAfter?.[n], route.hangAfter), {
      status: 200,
    });
  });
  return { fetchFn, requests };
}

function options(
  store: ChunkStore,
  fetchFn: typeof fetch,
  extra: Partial<DownloadOptions> = {},
): DownloadOptions {
  return {
    sources: [HF, MIRROR],
    expectedSize: SIZE,
    sha256: SHA,
    store,
    fetchFn,
    retryDelayMs: () => 0,
    ...extra,
  };
}

async function storeWith(bytes: Uint8Array): Promise<MemoryChunkStore> {
  const store = new MemoryChunkStore();
  await store.append(bytes);
  return store;
}

function corrupted(): Uint8Array {
  const copy = content.slice();
  copy[500] = (copy[500] ?? 0) ^ 0xff;
  return copy;
}

afterEach(() => {
  vi.unstubAllGlobals();
});

// ---------------------------------------------------------------------------

describe('downloadModel: happy paths', () => {
  it('downloads, verifies and marks the store complete', async () => {
    const store = new MemoryChunkStore();
    const { fetchFn, requests } = createServer({ [HF]: {} });

    const result = await downloadModel(options(store, fetchFn));

    expect(result).toEqual(content);
    expect(requests).toEqual([{ url: HF, range: null }]);
    expect(await store.completeMeta()).toEqual({ sha256: SHA, size: SIZE });
    expect(await store.readAll()).toEqual(content);
  });

  it('returns a completed store without touching the network', async () => {
    const store = await storeWith(content);
    await store.markComplete({ sha256: SHA, size: SIZE });
    const fetchFn = vi.fn<typeof fetch>();

    expect(await downloadModel(options(store, fetchFn))).toEqual(content);
    expect(fetchFn).not.toHaveBeenCalled();
  });

  it('accepts an upper-case expected digest', async () => {
    const store = await storeWith(content);
    await store.markComplete({ sha256: SHA, size: SIZE });
    const fetchFn = vi.fn<typeof fetch>();
    expect(await downloadModel(options(store, fetchFn, { sha256: SHA.toUpperCase() }))).toEqual(
      content,
    );
  });

  it('discards a completed store whose digest belongs to another file', async () => {
    const store = await storeWith(content);
    await store.markComplete({ sha256: 'f'.repeat(64), size: SIZE });
    const { fetchFn, requests } = createServer({ [HF]: {} });

    expect(await downloadModel(options(store, fetchFn))).toEqual(content);
    expect(requests).toEqual([{ url: HF, range: null }]);
  });

  it('uses globalThis.fetch when no fetchFn is given', async () => {
    const { fetchFn } = createServer({ [HF]: {} });
    vi.stubGlobal('fetch', fetchFn);
    const { fetchFn: _omit, ...rest } = options(new MemoryChunkStore(), fetchFn);
    expect(await downloadModel(rest)).toEqual(content);
    expect(fetchFn).toHaveBeenCalledTimes(1);
  });
});

describe('downloadModel: resume', () => {
  it('resumes a partial store with a Range request (206)', async () => {
    const store = await storeWith(content.subarray(0, 400));
    const { fetchFn, requests } = createServer({ [HF]: {} });

    expect(await downloadModel(options(store, fetchFn))).toEqual(content);
    expect(requests).toEqual([{ url: HF, range: 'bytes=400-' }]);
  });

  it('restarts cleanly when the server ignores Range (200)', async () => {
    const store = await storeWith(new Uint8Array(400).fill(0xee));
    const { fetchFn } = createServer({ [HF]: { ignoreRange: true } });

    expect(await downloadModel(options(store, fetchFn))).toEqual(content);
    expect(await store.readAll()).toEqual(content);
    expect(await store.completeMeta()).toEqual({ sha256: SHA, size: SIZE });
  });

  it('verifies a fully stored but unmarked download on 416', async () => {
    const store = await storeWith(content);
    const { fetchFn, requests } = createServer({ [HF]: {} });

    expect(await downloadModel(options(store, fetchFn))).toEqual(content);
    expect(requests).toEqual([{ url: HF, range: `bytes=${SIZE}-` }]);
    expect(await store.completeMeta()).toEqual({ sha256: SHA, size: SIZE });
  });

  it('clears and restarts on 416 when the stored size is not the expected size', async () => {
    const store = await storeWith(content.subarray(0, 400));
    const { fetchFn, requests } = createServer({ [HF]: { rangeStatus: 416 } });

    expect(await downloadModel(options(store, fetchFn))).toEqual(content);
    expect(requests).toEqual([
      { url: HF, range: 'bytes=400-' },
      { url: HF, range: null },
    ]);
  });

  it('discards a store that is larger than the expected size', async () => {
    const store = await storeWith(new Uint8Array(SIZE + 5));
    const { fetchFn, requests } = createServer({ [HF]: {} });

    expect(await downloadModel(options(store, fetchFn))).toEqual(content);
    expect(requests).toEqual([{ url: HF, range: null }]);
  });
});

describe('downloadModel: retries and fallback', () => {
  it('retries a mid-stream failure on the same source, resuming from the stored size', async () => {
    const store = new MemoryChunkStore();
    const retryDelayMs = vi.fn(() => 0);
    const { fetchFn, requests } = createServer({ [HF]: { failAfter: { 0: 320 } } });

    expect(await downloadModel(options(store, fetchFn, { retryDelayMs }))).toEqual(content);
    expect(requests).toEqual([
      { url: HF, range: null },
      { url: HF, range: 'bytes=320-' },
    ]);
    expect(retryDelayMs).toHaveBeenCalledWith(0);
  });

  it('keeps retrying while each attempt makes forward progress', async () => {
    const store = new MemoryChunkStore();
    const failAfter = { 0: 192, 1: 192, 2: 192, 3: 192, 4: 192 };
    const { fetchFn, requests } = createServer({ [HF]: { failAfter } });

    const result = await downloadModel(options(store, fetchFn, { maxRetriesPerSource: 1 }));
    expect(result).toEqual(content);
    expect(requests.every((r) => r.url === HF)).toBe(true);
    expect(requests.length).toBeGreaterThan(2);
  });

  it('moves to the next source after maxRetriesPerSource failed retries', async () => {
    const store = new MemoryChunkStore();
    const { fetchFn, requests } = createServer({
      [HF]: { rejectRequests: [0, 1, 2, 3, 4] },
      [MIRROR]: {},
    });

    expect(await downloadModel(options(store, fetchFn, { maxRetriesPerSource: 2 }))).toEqual(
      content,
    );
    expect(requests.map((r) => r.url)).toEqual([HF, HF, HF, MIRROR]);
  });

  it('defaults to three retries per source', async () => {
    const store = new MemoryChunkStore();
    const { fetchFn, requests } = createServer({
      [HF]: { rejectRequests: [0, 1, 2, 3, 4] },
      [MIRROR]: {},
    });

    await downloadModel(options(store, fetchFn));
    expect(requests.filter((r) => r.url === HF)).toHaveLength(4);
  });

  it('falls back to the mirror immediately on HTTP 404', async () => {
    const store = new MemoryChunkStore();
    const { fetchFn, requests } = createServer({ [HF]: { status: 404 }, [MIRROR]: {} });

    expect(await downloadModel(options(store, fetchFn))).toEqual(content);
    expect(requests.map((r) => r.url)).toEqual([HF, MIRROR]);
  });

  it('resumes on the mirror with bytes the first source already stored', async () => {
    const store = new MemoryChunkStore();
    const { fetchFn, requests } = createServer({
      [HF]: { failAfter: { 0: 256 } },
      [MIRROR]: {},
    });

    expect(await downloadModel(options(store, fetchFn, { maxRetriesPerSource: 0 }))).toEqual(
      content,
    );
    expect(requests).toEqual([
      { url: HF, range: null },
      { url: MIRROR, range: 'bytes=256-' },
    ]);
  });

  it('clears the store on an integrity mismatch and falls back', async () => {
    const store = new MemoryChunkStore();
    const clear = vi.spyOn(store, 'clear');
    const { fetchFn, requests } = createServer({ [HF]: { body: corrupted() }, [MIRROR]: {} });

    expect(await downloadModel(options(store, fetchFn))).toEqual(content);
    expect(clear).toHaveBeenCalled();
    expect(requests).toEqual([
      { url: HF, range: null },
      { url: MIRROR, range: null },
    ]);
  });

  it('stops reading a body that exceeds the expected size', async () => {
    const store = new MemoryChunkStore();
    const oversized = new Uint8Array(SIZE * 4);
    const { fetchFn } = createServer({ [HF]: { body: oversized }, [MIRROR]: {} });

    expect(await downloadModel(options(store, fetchFn))).toEqual(content);
  });

  it('rejects a 206 whose Content-Range does not start at the requested offset', async () => {
    const store = await storeWith(content.subarray(0, 400));
    const { fetchFn, requests } = createServer({ [HF]: { contentRangeStart: 0 }, [MIRROR]: {} });

    expect(await downloadModel(options(store, fetchFn))).toEqual(content);
    expect(requests).toEqual([
      { url: HF, range: 'bytes=400-' },
      { url: MIRROR, range: 'bytes=400-' },
    ]);
  });

  it('throws the last error when every source fails (integrity last)', async () => {
    const store = new MemoryChunkStore();
    const { fetchFn } = createServer({ [HF]: { status: 404 }, [MIRROR]: { body: corrupted() } });

    const error = await downloadModel(options(store, fetchFn)).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(DownloadError);
    expect(error).toMatchObject({ code: 'integrity', source: MIRROR });
    expect(await store.size()).toBe(0);
  });

  it('throws the last error when every source fails (http last)', async () => {
    const store = new MemoryChunkStore();
    const { fetchFn } = createServer({ [HF]: { body: corrupted() }, [MIRROR]: { status: 503 } });

    await expect(downloadModel(options(store, fetchFn))).rejects.toMatchObject({
      name: 'DownloadError',
      code: 'http',
      status: 503,
      source: MIRROR,
    });
  });

  it('reports network failures with code "network" once retries are exhausted', async () => {
    const store = new MemoryChunkStore();
    const { fetchFn } = createServer({ [HF]: { rejectRequests: [0] } });

    await expect(
      downloadModel(options(store, fetchFn, { sources: [HF], maxRetriesPerSource: 0 })),
    ).rejects.toMatchObject({ code: 'network', source: HF });
  });

  it('fails fast with code "storage" without trying other sources', async () => {
    const store = new MemoryChunkStore();
    vi.spyOn(store, 'append').mockRejectedValue(new DOMException('full', 'QuotaExceededError'));
    const { fetchFn, requests } = createServer({ [HF]: {}, [MIRROR]: {} });

    await expect(downloadModel(options(store, fetchFn))).rejects.toMatchObject({ code: 'storage' });
    expect(requests).toHaveLength(1);
  });
});

describe('downloadModel: abort', () => {
  it('throws "aborted" promptly and keeps the partial data', async () => {
    const store = new MemoryChunkStore();
    const controller = new AbortController();
    // The mock ignores the signal and never ends the stream, so only the
    // downloader's own abort handling can settle the promise.
    const { fetchFn } = createServer({ [HF]: { hangAfter: 128, chunkSize: 128 } });

    const pending = downloadModel(options(store, fetchFn, { signal: controller.signal }));
    await vi.waitFor(async () => expect(await store.size()).toBe(128));
    const abortedAt = performance.now();
    controller.abort();

    await expect(pending).rejects.toMatchObject({ code: 'aborted', source: HF });
    expect(performance.now() - abortedAt).toBeLessThan(1000);
    expect(await store.size()).toBe(128);
    expect(await store.completeMeta()).toBeNull();
  });

  it('rejects immediately when the signal is already aborted', async () => {
    const fetchFn = vi.fn<typeof fetch>();
    const signal = AbortSignal.abort();
    await expect(
      downloadModel(options(new MemoryChunkStore(), fetchFn, { signal })),
    ).rejects.toMatchObject({ code: 'aborted' });
    expect(fetchFn).not.toHaveBeenCalled();
  });

  it('interrupts a retry back-off wait', async () => {
    const controller = new AbortController();
    const { fetchFn } = createServer({ [HF]: { rejectRequests: [0, 1] } });
    const pending = downloadModel(
      options(new MemoryChunkStore(), fetchFn, {
        signal: controller.signal,
        retryDelayMs: () => 60_000,
      }),
    );
    await vi.waitFor(() => expect(fetchFn).toHaveBeenCalledTimes(1));
    controller.abort();
    await expect(pending).rejects.toMatchObject({ code: 'aborted' });
    expect(fetchFn).toHaveBeenCalledTimes(1);
  });
});

describe('downloadModel: progress', () => {
  it('emits monotonic, throttled events ending with loaded === total', async () => {
    const events: DownloadProgress[] = [];
    const { fetchFn } = createServer({ [HF]: { chunkSize: 10 } });

    await downloadModel(
      options(new MemoryChunkStore(), fetchFn, { onProgress: (p) => events.push(p) }),
    );

    expect(events[0]).toMatchObject({ phase: 'connecting', loaded: 0, total: SIZE, source: HF });
    for (let i = 1; i < events.length; i++) {
      expect(events[i]?.loaded).toBeGreaterThanOrEqual(events[i - 1]?.loaded ?? 0);
    }
    expect(events.every((e) => e.total === SIZE)).toBe(true);
    expect(events.at(-1)).toMatchObject({ phase: 'verifying', loaded: SIZE, total: SIZE });
    // 100 chunks arrive within a few ms; throttling must collapse them.
    expect(events.filter((e) => e.phase === 'downloading').length).toBeLessThanOrEqual(3);
  });

  it('starts progress at the resumed offset', async () => {
    const events: DownloadProgress[] = [];
    const store = await storeWith(content.subarray(0, 400));
    const { fetchFn } = createServer({ [HF]: {} });

    await downloadModel(options(store, fetchFn, { onProgress: (p) => events.push(p) }));
    expect(events[0]).toMatchObject({ phase: 'connecting', loaded: 400 });
    expect(events.at(-1)).toMatchObject({ phase: 'verifying', loaded: SIZE });
  });
});

describe('downloadModel: option validation', () => {
  const store = new MemoryChunkStore();
  const fetchFn = vi.fn<typeof fetch>();

  it.each<[string, Partial<DownloadOptions>, ErrorConstructor]>([
    ['empty sources', { sources: [] }, TypeError],
    ['blank source', { sources: [''] }, TypeError],
    ['bad digest', { sha256: 'xyz' }, TypeError],
    ['zero size', { expectedSize: 0 }, RangeError],
    ['fractional size', { expectedSize: 1.5 }, RangeError],
    ['negative retries', { maxRetriesPerSource: -1 }, RangeError],
  ])('rejects %s', async (_label, extra, type) => {
    await expect(downloadModel(options(store, fetchFn, extra))).rejects.toThrow(type);
    expect(fetchFn).not.toHaveBeenCalled();
  });
});

describe('defaultRetryDelayMs', () => {
  it('backs off exponentially from 500 ms and caps at 8 s', () => {
    expect([0, 1, 2, 3, 4, 5, 10].map(defaultRetryDelayMs)).toEqual([
      500, 1000, 2000, 4000, 8000, 8000, 8000,
    ]);
  });
});

describe('DownloadError', () => {
  it('carries code, source, status and cause', () => {
    const cause = new Error('root');
    const error = new DownloadError('http', 'HTTP 500', { source: HF, status: 500, cause });
    expect(error).toBeInstanceOf(Error);
    expect(error.name).toBe('DownloadError');
    expect(error.code).toBe('http');
    expect(error.source).toBe(HF);
    expect(error.status).toBe(500);
    expect(error.cause).toBe(cause);
  });
});
