/**
 * Byte storage for model downloads. {@link MemoryChunkStore} keeps bytes in memory;
 * {@link createOpfsStore} persists them in the Origin Private File System so an
 * interrupted download resumes after a reload and a finished model loads offline.
 */

/** Completion record written once a download has been verified. */
export interface CompleteMeta {
  readonly sha256: string;
  readonly size: number;
}

/** Append-only byte store for one model download (resumable). */
export interface ChunkStore {
  /** Number of bytes stored so far (including any not yet flushed to disk). */
  size(): Promise<number>;
  /** Appends a copy of `chunk`; invalidates any completion record. */
  append(chunk: Uint8Array): Promise<void>;
  /** Returns all stored bytes as a new array. */
  readAll(): Promise<Uint8Array>;
  /** Drops all bytes and the completion record. */
  clear(): Promise<void>;
  /** Records that the stored bytes are a verified, complete download. */
  markComplete(meta: CompleteMeta): Promise<void>;
  /** The completion record, or null if absent or inconsistent with the stored size. */
  completeMeta(): Promise<CompleteMeta | null>;
}

/** Thrown when the backing storage misbehaves (short file, stalled write, missing API). */
export class StorageError extends Error {
  override readonly name = 'StorageError';
}

/** Validates completion metadata and returns a clean copy. */
function toCompleteMeta(meta: CompleteMeta): CompleteMeta {
  const { sha256, size } = meta;
  if (typeof sha256 !== 'string' || sha256 === '' || !Number.isSafeInteger(size) || size < 0) {
    throw new TypeError(
      'Completion metadata needs a non-empty sha256 and a non-negative integer size',
    );
  }
  return { sha256, size };
}

/** In-memory {@link ChunkStore}; used in tests and when OPFS is unavailable. */
export class MemoryChunkStore implements ChunkStore {
  private readonly chunks: Uint8Array[] = [];
  private bytes = 0;
  private meta: CompleteMeta | null = null;

  /** {@inheritDoc ChunkStore.size} */
  async size(): Promise<number> {
    return this.bytes;
  }

  /** {@inheritDoc ChunkStore.append} */
  async append(chunk: Uint8Array): Promise<void> {
    if (chunk.byteLength === 0) return;
    // Private buffer list: push keeps appends O(1) over thousands of network chunks.
    this.chunks.push(chunk.slice());
    this.bytes += chunk.byteLength;
    this.meta = null;
  }

  /** {@inheritDoc ChunkStore.readAll} */
  async readAll(): Promise<Uint8Array> {
    const out = new Uint8Array(this.bytes);
    let offset = 0;
    for (const chunk of this.chunks) {
      out.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return out;
  }

  /** {@inheritDoc ChunkStore.clear} */
  async clear(): Promise<void> {
    this.chunks.length = 0;
    this.bytes = 0;
    this.meta = null;
  }

  /** {@inheritDoc ChunkStore.markComplete} */
  async markComplete(meta: CompleteMeta): Promise<void> {
    this.meta = toCompleteMeta(meta);
  }

  /** {@inheritDoc ChunkStore.completeMeta} */
  async completeMeta(): Promise<CompleteMeta | null> {
    return this.meta && this.meta.size === this.bytes ? { ...this.meta } : null;
  }
}

// ---------------------------------------------------------------------------
// OPFS: minimal structural types (lib.dom lacks the worker-only and async-iterable
// members), so tests can inject an in-memory fake.
// ---------------------------------------------------------------------------

/** The subset of `File` the store reads. */
export interface OpfsFile {
  readonly size: number;
  arrayBuffer(): Promise<ArrayBuffer>;
  text(): Promise<string>;
}

/** The subset of `FileSystemWritableFileStream` the store uses. */
export interface OpfsWritable {
  seek(position: number): Promise<void>;
  write(data: Uint8Array): Promise<void>;
  close(): Promise<void>;
  abort?(reason?: unknown): Promise<void>;
}

/** The subset of `FileSystemSyncAccessHandle` (dedicated workers only) the store uses. */
export interface OpfsSyncAccessHandle {
  write(buffer: Uint8Array, options: { at: number }): number;
  truncate(size: number): void;
  flush(): void;
  close(): void;
}

/** The subset of `FileSystemFileHandle` the store uses. */
export interface OpfsFileHandle {
  getFile(): Promise<OpfsFile>;
  createWritable?(options?: { keepExistingData?: boolean }): Promise<OpfsWritable>;
  createSyncAccessHandle?(): Promise<OpfsSyncAccessHandle>;
}

/** The subset of `FileSystemDirectoryHandle` the store uses. */
export interface OpfsDirectoryHandle {
  getDirectoryHandle(name: string, options?: { create?: boolean }): Promise<OpfsDirectoryHandle>;
  getFileHandle(name: string, options?: { create?: boolean }): Promise<OpfsFileHandle>;
  removeEntry(name: string): Promise<void>;
  keys(): AsyncIterable<string>;
}

/** Resolves the OPFS root directory, or null when OPFS is unavailable. */
export type OpfsRootProvider = () => Promise<OpfsDirectoryHandle | null>;

/** Options for {@link createOpfsStore}. */
export interface OpfsStoreOptions {
  /** Flush threshold in bytes (defaults depend on the write API, both >= 8 MB). */
  readonly flushBytes?: number;
}

/** Info about one cached model, as returned by {@link listCachedModels}. */
export interface CachedModelInfo {
  key: string;
  bytes: number;
  complete: boolean;
}

/** OPFS directory that holds model files. */
export const OPFS_DIRECTORY = 'models';
/** Flush batch when writing through a sync access handle (cheap in-place writes). */
export const OPFS_FLUSH_BYTES = 8 * 1024 * 1024;
/**
 * Flush batch for `createWritable`: each commit copies the whole file into a swap
 * file in Chromium, so fewer, larger commits keep the total I/O bounded.
 */
export const OPFS_WRITABLE_FLUSH_BYTES = 32 * 1024 * 1024;

const KEY_PATTERN = /^[A-Za-z0-9][\w.-]{0,127}$/;
const CACHE_FILE_PATTERN = /^(.+)\.(bin|json)$/;
const EMPTY = new Uint8Array(0);

type WriteMode = 'sync' | 'writable';

function storageManager(): StorageManager | undefined {
  return typeof navigator === 'undefined'
    ? undefined
    : (navigator.storage as StorageManager | undefined);
}

const defaultRootProvider: OpfsRootProvider = async () => {
  const storage = storageManager();
  if (!storage || typeof storage.getDirectory !== 'function') return null;
  // The real handle implements OpfsDirectoryHandle; lib.dom just lacks keys().
  return (await storage.getDirectory()) as unknown as OpfsDirectoryHandle;
};

let rootProvider: OpfsRootProvider = defaultRootProvider;

/** Overrides how the OPFS root is obtained (tests); pass null to restore the default. */
export function setOpfsRootProvider(provider: OpfsRootProvider | null): void {
  rootProvider = provider ?? defaultRootProvider;
}

async function resolveRoot(): Promise<OpfsDirectoryHandle | null> {
  try {
    return await rootProvider();
  } catch {
    // getDirectory() rejects in e.g. Firefox private windows: OPFS is unavailable.
    return null;
  }
}

function assertValidKey(key: string): void {
  if (!KEY_PATTERN.test(key)) throw new RangeError(`Invalid model cache key "${key}"`);
}

const dataFileName = (key: string): string => `${key}.bin`;
const metaFileName = (key: string): string => `${key}.json`;

function errorName(error: unknown): string | undefined {
  if (typeof error !== 'object' || error === null || !('name' in error)) return undefined;
  return typeof error.name === 'string' ? error.name : undefined;
}

const isNotFound = (error: unknown): boolean => errorName(error) === 'NotFoundError';

async function getExistingFile(
  dir: OpfsDirectoryHandle,
  name: string,
): Promise<OpfsFileHandle | null> {
  try {
    return await dir.getFileHandle(name);
  } catch (error) {
    if (isNotFound(error)) return null;
    throw error;
  }
}

async function removeIfExists(dir: OpfsDirectoryHandle, name: string): Promise<void> {
  try {
    await dir.removeEntry(name);
  } catch (error) {
    if (!isNotFound(error)) throw error;
  }
}

function parseMeta(text: string): CompleteMeta | null {
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    return null; // Corrupt metadata means "not complete"; the download is re-verified.
  }
  if (typeof value !== 'object' || value === null) return null;
  const { sha256, size } = value as Partial<Record<keyof CompleteMeta, unknown>>;
  if (typeof sha256 !== 'string' || typeof size !== 'number') return null;
  try {
    return toCompleteMeta({ sha256, size });
  } catch {
    return null;
  }
}

async function readMeta(dir: OpfsDirectoryHandle, key: string): Promise<CompleteMeta | null> {
  const handle = await getExistingFile(dir, metaFileName(key));
  return handle ? parseMeta(await (await handle.getFile()).text()) : null;
}

// ---------------------------------------------------------------------------
// Low-level writes, one open/close per batch so no lock is held between flushes.
// ---------------------------------------------------------------------------

function detectMode(handle: OpfsFileHandle): WriteMode | null {
  if (typeof handle.createSyncAccessHandle === 'function') return 'sync';
  if (typeof handle.createWritable === 'function') return 'writable';
  return null;
}

function writeAllSync(access: OpfsSyncAccessHandle, data: Uint8Array, at: number): void {
  let written = 0;
  while (written < data.byteLength) {
    const n = access.write(data.subarray(written), { at: at + written });
    if (n <= 0) throw new StorageError('OPFS write made no progress');
    written += n;
  }
}

async function withSyncHandle(
  handle: OpfsFileHandle,
  task: (access: OpfsSyncAccessHandle) => void,
): Promise<void> {
  if (!handle.createSyncAccessHandle) throw new StorageError('Sync access handles are unavailable');
  const access = await handle.createSyncAccessHandle();
  try {
    task(access);
    access.flush();
  } finally {
    access.close();
  }
}

async function withWritable(
  handle: OpfsFileHandle,
  keepExistingData: boolean,
  task: (writable: OpfsWritable) => Promise<void>,
): Promise<void> {
  if (!handle.createWritable) throw new StorageError('Writable file streams are unavailable');
  const writable = await handle.createWritable({ keepExistingData });
  try {
    await task(writable);
  } catch (error) {
    try {
      await writable.abort?.(error);
    } catch {
      // The original write error is the one worth reporting.
    }
    throw error;
  }
  await writable.close();
}

async function writeAt(
  handle: OpfsFileHandle,
  mode: WriteMode,
  data: Uint8Array,
  at: number,
): Promise<void> {
  if (mode === 'sync') return withSyncHandle(handle, (access) => writeAllSync(access, data, at));
  return withWritable(handle, true, async (writable) => {
    await writable.seek(at);
    await writable.write(data);
  });
}

async function replaceContents(
  handle: OpfsFileHandle,
  mode: WriteMode,
  data: Uint8Array,
): Promise<void> {
  if (mode === 'sync') {
    return withSyncHandle(handle, (access) => {
      access.truncate(0);
      writeAllSync(access, data, 0);
    });
  }
  return withWritable(handle, false, async (writable) => {
    if (data.byteLength > 0) await writable.write(data);
  });
}

/** Runs async tasks one at a time, in call order, even if a task fails. */
class SerialQueue {
  private tail: Promise<unknown> = Promise.resolve();

  run<T>(task: () => Promise<T>): Promise<T> {
    const result = this.tail.then(task);
    this.tail = result.catch(() => undefined);
    return result;
  }
}

interface OpfsStoreInit {
  readonly dir: OpfsDirectoryHandle;
  readonly key: string;
  readonly dataHandle: OpfsFileHandle;
  readonly mode: WriteMode;
  readonly flushBytes: number;
  readonly persisted: number;
  readonly meta: CompleteMeta | null;
}

class OpfsChunkStore implements ChunkStore {
  private readonly queue = new SerialQueue();
  private persisted: number;
  private meta: CompleteMeta | null;
  private batch: Uint8Array | null = null;
  private batchUsed = 0;

  constructor(private readonly init: OpfsStoreInit) {
    this.persisted = init.persisted;
    this.meta = init.meta;
  }

  size(): Promise<number> {
    return this.queue.run(async () => this.persisted + this.batchUsed);
  }

  append(chunk: Uint8Array): Promise<void> {
    return this.queue.run(() => this.appendNow(chunk));
  }

  readAll(): Promise<Uint8Array> {
    return this.queue.run(async () => {
      await this.flushNow();
      return this.readPersisted();
    });
  }

  clear(): Promise<void> {
    return this.queue.run(async () => {
      this.batchUsed = 0;
      await replaceContents(this.init.dataHandle, this.init.mode, EMPTY);
      this.persisted = 0;
      this.meta = null;
      await removeIfExists(this.init.dir, metaFileName(this.init.key));
    });
  }

  markComplete(meta: CompleteMeta): Promise<void> {
    return this.queue.run(async () => {
      const record = toCompleteMeta(meta);
      await this.flushNow();
      const handle = await this.init.dir.getFileHandle(metaFileName(this.init.key), {
        create: true,
      });
      await replaceContents(
        handle,
        this.init.mode,
        new TextEncoder().encode(JSON.stringify(record)),
      );
      this.meta = record;
      this.batch = null; // Release the batch buffer; a finished download rarely grows.
    });
  }

  completeMeta(): Promise<CompleteMeta | null> {
    return this.queue.run(async () =>
      this.meta && this.meta.size === this.persisted + this.batchUsed ? { ...this.meta } : null,
    );
  }

  private async appendNow(chunk: Uint8Array): Promise<void> {
    if (chunk.byteLength === 0) return;
    if (this.meta) {
      this.meta = null;
      await removeIfExists(this.init.dir, metaFileName(this.init.key));
    }
    this.batch ??= new Uint8Array(this.init.flushBytes);
    const batch = this.batch;
    let offset = 0;
    while (offset < chunk.byteLength) {
      const take = Math.min(chunk.byteLength - offset, batch.byteLength - this.batchUsed);
      batch.set(chunk.subarray(offset, offset + take), this.batchUsed);
      this.batchUsed += take;
      offset += take;
      if (this.batchUsed === batch.byteLength) await this.flushNow();
    }
  }

  private async flushNow(): Promise<void> {
    if (!this.batch || this.batchUsed === 0) return;
    await writeAt(
      this.init.dataHandle,
      this.init.mode,
      this.batch.subarray(0, this.batchUsed),
      this.persisted,
    );
    this.persisted += this.batchUsed;
    this.batchUsed = 0;
  }

  private async readPersisted(): Promise<Uint8Array> {
    const file = await this.init.dataHandle.getFile();
    if (file.size < this.persisted) {
      throw new StorageError(`Cached model file shrank (${file.size} < ${this.persisted} bytes)`);
    }
    const bytes = new Uint8Array(await file.arrayBuffer());
    return bytes.byteLength === this.persisted ? bytes : bytes.slice(0, this.persisted);
  }
}

async function openModelsDir(create: boolean): Promise<OpfsDirectoryHandle | null> {
  const root = await resolveRoot();
  if (!root) return null;
  try {
    return await root.getDirectoryHandle(OPFS_DIRECTORY, { create });
  } catch (error) {
    if (!create && isNotFound(error)) return null;
    throw error;
  }
}

function resolveFlushBytes(mode: WriteMode, requested: number | undefined): number {
  if (requested === undefined)
    return mode === 'sync' ? OPFS_FLUSH_BYTES : OPFS_WRITABLE_FLUSH_BYTES;
  if (!Number.isSafeInteger(requested) || requested <= 0) {
    throw new RangeError(`flushBytes must be a positive integer, got ${requested}`);
  }
  return requested;
}

async function openOpfsStore(
  key: string,
  flushBytes: number | undefined,
): Promise<ChunkStore | null> {
  const dir = await openModelsDir(true);
  if (!dir) return null;
  const dataHandle = await dir.getFileHandle(dataFileName(key), { create: true });
  const mode = detectMode(dataHandle);
  if (!mode) return null;
  const persisted = (await dataHandle.getFile()).size;
  const meta = await readMeta(dir, key);
  return new OpfsChunkStore({
    dir,
    key,
    dataHandle,
    mode,
    flushBytes: resolveFlushBytes(mode, flushBytes),
    persisted,
    meta,
  });
}

/**
 * OPFS-backed store under directory "models": data file `${key}.bin`, metadata
 * `${key}.json`. Uses FileSystemSyncAccessHandle when available (workers) else
 * createWritable({ keepExistingData: true }) with seek. Buffers appends and flushes
 * in >= 8 MB batches (and on readAll/markComplete). Operations on one instance are
 * serialised. Returns null if navigator.storage.getDirectory is unavailable or
 * throws, or if the files cannot be opened for writing.
 * @throws {RangeError} When `key` is not a safe file-name stem or `flushBytes` is invalid.
 */
export async function createOpfsStore(
  key: string,
  options: OpfsStoreOptions = {},
): Promise<ChunkStore | null> {
  assertValidKey(key);
  if (options.flushBytes !== undefined) resolveFlushBytes('sync', options.flushBytes);
  try {
    return await openOpfsStore(key, options.flushBytes);
  } catch {
    // Quota, security or lock failures while opening: callers fall back to memory.
    return null;
  }
}

async function describeCachedModel(
  dir: OpfsDirectoryHandle,
  key: string,
): Promise<CachedModelInfo> {
  const dataHandle = await getExistingFile(dir, dataFileName(key));
  const bytes = dataHandle ? (await dataHandle.getFile()).size : 0;
  const meta = await readMeta(dir, key);
  return { key, bytes, complete: meta !== null && meta.size === bytes };
}

/** Lists model downloads present in OPFS (partial and complete), sorted by key. */
export async function listCachedModels(): Promise<CachedModelInfo[]> {
  const dir = await openModelsDir(false);
  if (!dir) return [];
  const keys = new Set<string>();
  for await (const name of dir.keys()) {
    const match = CACHE_FILE_PATTERN.exec(name);
    if (match?.[1] && KEY_PATTERN.test(match[1])) keys.add(match[1]);
  }
  return Promise.all([...keys].sort().map((key) => describeCachedModel(dir, key)));
}

/**
 * Deletes a cached model's data and metadata files; a no-op when absent or when
 * OPFS is unavailable. Open stores for the same key become stale.
 * @throws {RangeError} When `key` is not a safe file-name stem.
 */
export async function deleteCachedModel(key: string): Promise<void> {
  assertValidKey(key);
  const dir = await openModelsDir(false);
  if (!dir) return;
  await removeIfExists(dir, dataFileName(key));
  await removeIfExists(dir, metaFileName(key));
}

/** navigator.storage.persist() wrapper; returns false if unsupported. */
export async function requestPersistentStorage(): Promise<boolean> {
  const storage = storageManager();
  if (!storage || typeof storage.persist !== 'function') return false;
  try {
    if (typeof storage.persisted === 'function' && (await storage.persisted())) return true;
    return await storage.persist();
  } catch {
    return false; // Browsers may reject outside a user gesture; treat as "not granted".
  }
}
