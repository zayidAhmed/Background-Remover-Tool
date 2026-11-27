/**
 * Resumable, integrity-checked model downloader. Streams a model into a
 * {@link ChunkStore}, resuming with HTTP Range requests, retrying flaky
 * connections, falling back across sources and verifying size + SHA-256.
 */
import { createSHA256 } from 'hash-wasm';
import type { IHasher } from 'hash-wasm';
import type { ChunkStore } from './store';

/** Failure category of a {@link DownloadError}. */
export type DownloadErrorCode = 'network' | 'http' | 'integrity' | 'aborted' | 'storage';

/** Extra context attached to a {@link DownloadError}. */
export interface DownloadErrorOptions {
  /** URL that was being downloaded. */
  readonly source?: string;
  /** HTTP status for code 'http'. */
  readonly status?: number;
  readonly cause?: unknown;
}

/** Typed download failure. */
export class DownloadError extends Error {
  override readonly name = 'DownloadError';
  readonly code: DownloadErrorCode;
  readonly source?: string;
  readonly status?: number;

  constructor(code: DownloadErrorCode, message: string, options: DownloadErrorOptions = {}) {
    super(message, options.cause === undefined ? undefined : { cause: options.cause });
    this.code = code;
    this.source = options.source;
    this.status = options.status;
  }
}

/** Download lifecycle phase reported through {@link DownloadProgress}. */
export type DownloadPhase = 'connecting' | 'downloading' | 'verifying';

/** Progress snapshot. `loaded` restarts from 0 when a source forces a fresh download. */
export interface DownloadProgress {
  loaded: number;
  total: number;
  source: string;
  phase: DownloadPhase;
}

/** Options for {@link downloadModel}. */
export interface DownloadOptions {
  /** URLs tried in order. */
  sources: readonly string[];
  /** Exact byte size of the file. */
  expectedSize: number;
  /** Hex SHA-256 of the file (case-insensitive). */
  sha256: string;
  /** Where bytes are persisted; shared across sources so progress is never lost. */
  store: ChunkStore;
  fetchFn?: typeof fetch;
  /** Throttled to one call per 100 ms per phase; phase changes and the final update always fire. */
  onProgress?: (p: DownloadProgress) => void;
  signal?: AbortSignal;
  /** Consecutive network retries per source without forward progress (default 3). */
  maxRetriesPerSource?: number;
  /** Back-off before retry number `attempt` (0-based); default 500 ms * 2^attempt capped at 8 s. */
  retryDelayMs?: (attempt: number) => number;
}

/** Default value of {@link DownloadOptions.maxRetriesPerSource}. */
export const DEFAULT_MAX_RETRIES_PER_SOURCE = 3;
/** Minimum interval between progress callbacks within one phase. */
export const PROGRESS_INTERVAL_MS = 100;

const RETRY_BASE_MS = 500;
const RETRY_CAP_MS = 8000;
const SHA256_HEX = /^[0-9a-f]{64}$/i;
const CONTENT_RANGE_START = /^bytes (\d+)-/;

/** Default back-off: 500 ms * 2^attempt, capped at 8 s. */
export function defaultRetryDelayMs(attempt: number): number {
  return Math.min(RETRY_BASE_MS * 2 ** attempt, RETRY_CAP_MS);
}

type Reporter = (loaded: number, source: string, phase: DownloadPhase, force?: boolean) => void;

/** Hash state that has consumed exactly the first `bytes` bytes of the store. */
interface HashState {
  readonly hasher: IHasher;
  bytes: number;
}

/** Per-call state; `hash` is carried across attempts to avoid re-hashing the prefix. */
interface Context {
  readonly store: ChunkStore;
  readonly expectedSize: number;
  readonly sha256: string;
  readonly fetchFn: typeof fetch;
  readonly signal: AbortSignal | undefined;
  readonly report: Reporter;
  hash: HashState | null;
}

const defaultFetch: typeof fetch = (input, init) => globalThis.fetch(input, init);

function assertOptions(options: DownloadOptions): void {
  const { sources, expectedSize, sha256, maxRetriesPerSource } = options;
  if (
    !Array.isArray(sources) ||
    sources.length === 0 ||
    sources.some((s) => typeof s !== 'string' || s === '')
  ) {
    throw new TypeError('downloadModel needs at least one non-empty source URL');
  }
  if (!Number.isSafeInteger(expectedSize) || expectedSize <= 0) {
    throw new RangeError(`expectedSize must be a positive integer, got ${expectedSize}`);
  }
  if (typeof sha256 !== 'string' || !SHA256_HEX.test(sha256)) {
    throw new TypeError('sha256 must be 64 hex characters');
  }
  if (
    maxRetriesPerSource !== undefined &&
    (!Number.isSafeInteger(maxRetriesPerSource) || maxRetriesPerSource < 0)
  ) {
    throw new RangeError(
      `maxRetriesPerSource must be a non-negative integer, got ${maxRetriesPerSource}`,
    );
  }
}

function createReporter(onProgress: DownloadOptions['onProgress'], total: number): Reporter {
  if (!onProgress) return () => undefined;
  let last: DownloadProgress | null = null;
  let lastAt = Number.NEGATIVE_INFINITY;
  return (loaded, source, phase, force = false) => {
    const now = performance.now();
    const prev = last;
    if (prev && prev.phase === phase && prev.source === source) {
      if (prev.loaded === loaded) return;
      if (!force && now - lastAt < PROGRESS_INTERVAL_MS) return;
    }
    last = { loaded, total, source, phase };
    lastAt = now;
    onProgress({ ...last });
  };
}

function abortedError(source?: string, cause?: unknown): DownloadError {
  return new DownloadError('aborted', 'Download aborted', { source, cause });
}

function throwIfAborted(signal: AbortSignal | undefined, source?: string): void {
  if (signal?.aborted) throw abortedError(source, signal.reason);
}

/** Rejects as soon as `signal` aborts, even if `promise` never settles. */
function raceAbort<T>(
  promise: Promise<T>,
  signal: AbortSignal | undefined,
  source: string,
): Promise<T> {
  if (!signal) return promise;
  if (signal.aborted) return Promise.reject(abortedError(source, signal.reason));
  return new Promise<T>((resolve, reject) => {
    const onAbort = (): void => reject(abortedError(source, signal.reason));
    signal.addEventListener('abort', onAbort, { once: true });
    promise.then(
      (value) => {
        signal.removeEventListener('abort', onAbort);
        resolve(value);
      },
      (error: unknown) => {
        signal.removeEventListener('abort', onAbort);
        reject(error);
      },
    );
  });
}

function sleep(ms: number, signal: AbortSignal | undefined): Promise<void> {
  return raceAbort(
    new Promise<void>((resolve) => {
      const timer = setTimeout(resolve, ms);
      signal?.addEventListener('abort', () => clearTimeout(timer), { once: true });
    }),
    signal,
    '',
  );
}

function describe(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

/** Maps a fetch/stream failure to 'aborted' (if the signal fired) or `code`. */
function transferError(
  error: unknown,
  ctx: Context,
  source: string,
  message: string,
): DownloadError {
  if (error instanceof DownloadError) return error;
  if (ctx.signal?.aborted) return abortedError(source, error);
  return new DownloadError('network', `${message}: ${describe(error)}`, { source, cause: error });
}

async function storageOp<T>(task: () => Promise<T>, source?: string): Promise<T> {
  try {
    return await task();
  } catch (error) {
    if (error instanceof DownloadError) throw error;
    throw new DownloadError('storage', `Model storage failed: ${describe(error)}`, {
      source,
      cause: error,
    });
  }
}

function discardBody(response: Response): void {
  response.body?.cancel().catch(() => undefined);
}

async function resetStore(ctx: Context, source?: string): Promise<void> {
  ctx.hash = null;
  await storageOp(() => ctx.store.clear(), source);
}

async function integrityFailure(
  ctx: Context,
  source: string,
  message: string,
): Promise<DownloadError> {
  await resetStore(ctx, source);
  return new DownloadError('integrity', message, { source });
}

/** Returns a hasher that has consumed exactly the first `offset` stored bytes. */
async function hashUpTo(ctx: Context, offset: number, source: string): Promise<HashState> {
  if (ctx.hash && ctx.hash.bytes === offset) return ctx.hash;
  const hasher = await createSHA256();
  if (offset > 0) {
    const prefix = await storageOp(() => ctx.store.readAll(), source);
    if (prefix.byteLength !== offset) {
      throw new DownloadError(
        'storage',
        `Store holds ${prefix.byteLength} bytes, expected ${offset}`,
        { source },
      );
    }
    hasher.update(prefix);
  }
  ctx.hash = { hasher, bytes: offset };
  return ctx.hash;
}

async function request(ctx: Context, source: string, offset: number): Promise<Response> {
  throwIfAborted(ctx.signal, source);
  ctx.report(offset, source, 'connecting');
  const headers: Record<string, string> = offset > 0 ? { Range: `bytes=${offset}-` } : {};
  const { fetchFn, signal } = ctx;
  try {
    return await raceAbort(fetchFn(source, { headers, signal, cache: 'no-store' }), signal, source);
  } catch (error) {
    throw transferError(error, ctx, source, `Could not connect to ${source}`);
  }
}

function assertRangeStart(response: Response, offset: number, source: string): void {
  const match = CONTENT_RANGE_START.exec(response.headers.get('Content-Range') ?? '');
  if (match && Number(match[1]) !== offset) {
    discardBody(response);
    throw new DownloadError(
      'http',
      `Server returned range starting at ${match[1]}, expected ${offset}`,
      {
        source,
        status: response.status,
      },
    );
  }
}

/** Streams `response` into the store from `offset`, hashing as it goes. */
async function streamBody(
  ctx: Context,
  source: string,
  response: Response,
  offset: number,
): Promise<void> {
  const hash = await hashUpTo(ctx, offset, source);
  if (!response.body) return;
  const reader = response.body.getReader();
  let loaded = offset;
  ctx.report(loaded, source, 'downloading');
  try {
    for (;;) {
      let chunk: ReadableStreamReadResult<Uint8Array>;
      try {
        chunk = await raceAbort(reader.read(), ctx.signal, source);
      } catch (error) {
        throw transferError(error, ctx, source, 'Connection lost');
      }
      if (chunk.done) break;
      const { value } = chunk;
      if (loaded + value.byteLength > ctx.expectedSize) {
        throw await integrityFailure(
          ctx,
          source,
          `Response is larger than ${ctx.expectedSize} bytes`,
        );
      }
      await storageOp(() => ctx.store.append(value), source);
      hash.hasher.update(value);
      hash.bytes += value.byteLength;
      loaded += value.byteLength;
      ctx.report(loaded, source, 'downloading');
    }
  } catch (error) {
    reader.cancel().catch(() => undefined);
    throw error;
  }
  ctx.report(loaded, source, 'downloading', true);
}

/** Verifies the stored bytes, marks the store complete and returns them. */
async function finish(ctx: Context, source: string): Promise<Uint8Array> {
  const size = await storageOp(() => ctx.store.size(), source);
  ctx.report(size, source, 'verifying', true);
  if (size !== ctx.expectedSize) {
    throw await integrityFailure(ctx, source, `Expected ${ctx.expectedSize} bytes, got ${size}`);
  }
  const { hasher } = await hashUpTo(ctx, size, source);
  const digest = hasher.digest('hex');
  ctx.hash = null;
  if (digest !== ctx.sha256) {
    throw await integrityFailure(ctx, source, `SHA-256 mismatch (got ${digest})`);
  }
  await storageOp(() => ctx.store.markComplete({ sha256: ctx.sha256, size }), source);
  return storageOp(() => ctx.store.readAll(), source);
}

/** One request/stream cycle against `source`, resuming from the stored size. */
async function attempt(ctx: Context, source: string): Promise<Uint8Array> {
  let offset = await storageOp(() => ctx.store.size(), source);
  if (offset > ctx.expectedSize) {
    await resetStore(ctx, source);
    offset = 0;
  }
  let response = await request(ctx, source, offset);
  if (response.status === 416 && offset > 0) {
    discardBody(response);
    if (offset === ctx.expectedSize) return finish(ctx, source);
    await resetStore(ctx, source);
    offset = 0;
    response = await request(ctx, source, 0);
  }
  if (!response.ok) {
    discardBody(response);
    throw new DownloadError('http', `HTTP ${response.status} from ${source}`, {
      source,
      status: response.status,
    });
  }
  if (offset > 0 && response.status !== 206) {
    await resetStore(ctx, source); // Server ignored Range: start over with this body.
    offset = 0;
  } else if (offset > 0) {
    assertRangeStart(response, offset, source);
  }
  await streamBody(ctx, source, response, offset);
  return finish(ctx, source);
}

/**
 * Tries one source, retrying network failures with back-off. The retry budget
 * resets whenever an attempt grew the store, so long downloads on flaky links
 * keep going while a dead source is abandoned after `maxRetries` retries.
 */
async function downloadFromSource(
  ctx: Context,
  source: string,
  maxRetries: number,
  retryDelayMs: (attempt: number) => number,
): Promise<Uint8Array> {
  let retries = 0;
  let highWater = await storageOp(() => ctx.store.size(), source);
  for (;;) {
    try {
      return await attempt(ctx, source);
    } catch (error) {
      if (!(error instanceof DownloadError) || error.code !== 'network') throw error;
      const size = await storageOp(() => ctx.store.size(), source);
      if (size > highWater) {
        highWater = size;
        retries = 0;
      }
      if (retries >= maxRetries) throw error;
      await sleep(retryDelayMs(retries), ctx.signal);
      retries += 1;
    }
  }
}

/** Returns the stored bytes if the store already holds this exact verified file. */
async function loadCompleted(ctx: Context): Promise<Uint8Array | null> {
  const meta = await storageOp(() => ctx.store.completeMeta());
  if (!meta) return null;
  if (meta.sha256.toLowerCase() === ctx.sha256 && meta.size === ctx.expectedSize) {
    const bytes = await storageOp(() => ctx.store.readAll());
    if (bytes.byteLength === ctx.expectedSize) return bytes;
  }
  await resetStore(ctx);
  return null;
}

/**
 * Downloads (or loads from a completed store) and returns the verified bytes.
 *
 * - A store whose completion record matches `sha256` and `expectedSize` is returned without network access.
 * - A partial store resumes with `Range: bytes=<size>-` (206 appends, 200 restarts, 416 verifies or restarts).
 * - Network failures retry the same source; HTTP errors and integrity failures move to the next source
 *   (integrity failures clear the store first). Storage failures and aborts end the download immediately.
 * - Aborting keeps the partial data for a later resume.
 * @throws {DownloadError} The last source's error when every source fails, or 'aborted' / 'storage'.
 * @throws {TypeError | RangeError} When the options are malformed.
 */
export async function downloadModel(options: DownloadOptions): Promise<Uint8Array> {
  assertOptions(options);
  const ctx: Context = {
    store: options.store,
    expectedSize: options.expectedSize,
    sha256: options.sha256.toLowerCase(),
    fetchFn: options.fetchFn ?? defaultFetch,
    signal: options.signal,
    report: createReporter(options.onProgress, options.expectedSize),
    hash: null,
  };
  throwIfAborted(ctx.signal);
  const cached = await loadCompleted(ctx);
  if (cached) return cached;

  const maxRetries = options.maxRetriesPerSource ?? DEFAULT_MAX_RETRIES_PER_SOURCE;
  const retryDelayMs = options.retryDelayMs ?? defaultRetryDelayMs;
  let lastError: DownloadError | null = null;
  for (const source of options.sources) {
    try {
      return await downloadFromSource(ctx, source, maxRetries, retryDelayMs);
    } catch (error) {
      if (!(error instanceof DownloadError) || error.code === 'aborted' || error.code === 'storage')
        throw error;
      lastError = error;
    }
  }
  throw lastError ?? new DownloadError('network', 'No download source succeeded');
}
