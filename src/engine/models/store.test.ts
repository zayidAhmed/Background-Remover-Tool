import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  MemoryChunkStore,
  OPFS_DIRECTORY,
  OPFS_FLUSH_BYTES,
  createOpfsStore,
  deleteCachedModel,
  listCachedModels,
  requestPersistentStorage,
  setOpfsRootProvider,
} from './store';
import type { ChunkStore } from './store';

// ---------------------------------------------------------------------------
// In-memory fake of the parts of the OPFS API the store uses.
// ---------------------------------------------------------------------------

function notFound(name: string): DOMException {
  return new DOMException(`${name} not found`, 'NotFoundError');
}

function resized(bytes: Uint8Array, size: number): Uint8Array {
  const out = new Uint8Array(size);
  out.set(bytes.subarray(0, Math.min(size, bytes.byteLength)));
  return out;
}

function writeInto(bytes: Uint8Array, chunk: Uint8Array, at: number): Uint8Array {
  const out =
    at + chunk.byteLength > bytes.byteLength ? resized(bytes, at + chunk.byteLength) : bytes;
  out.set(chunk, at);
  return out;
}

class FakeFile {
  constructor(private readonly bytes: Uint8Array) {}
  get size(): number {
    return this.bytes.byteLength;
  }
  async arrayBuffer(): Promise<ArrayBuffer> {
    return this.bytes.slice().buffer;
  }
  async text(): Promise<string> {
    return new TextDecoder().decode(this.bytes);
  }
}

class FakeWritable {
  private buffer: Uint8Array;
  private position = 0;

  constructor(
    private readonly file: FakeFileHandle,
    keepExistingData: boolean,
  ) {
    this.buffer = keepExistingData ? file.data.slice() : new Uint8Array(0);
  }
  async seek(position: number): Promise<void> {
    this.position = position;
  }
  async write(chunk: Uint8Array): Promise<void> {
    this.buffer = writeInto(this.buffer, chunk, this.position);
    this.position += chunk.byteLength;
    this.file.writeSizes.push(chunk.byteLength);
  }
  async truncate(size: number): Promise<void> {
    this.buffer = resized(this.buffer, size);
    this.position = Math.min(this.position, size);
  }
  async close(): Promise<void> {
    this.file.data = this.buffer;
  }
  async abort(): Promise<void> {
    this.buffer = new Uint8Array(0);
  }
}

class FakeSyncHandle {
  constructor(private readonly file: FakeFileHandle) {
    if (file.locked) throw new DOMException('locked', 'NoModificationAllowedError');
    file.locked = true;
  }
  write(chunk: Uint8Array, options: { at: number }): number {
    this.file.data = writeInto(this.file.data, chunk, options.at);
    this.file.writeSizes.push(chunk.byteLength);
    return chunk.byteLength;
  }
  truncate(size: number): void {
    this.file.data = resized(this.file.data, size);
  }
  flush(): void {}
  close(): void {
    this.file.locked = false;
  }
}

class FakeFileHandle {
  data: Uint8Array = new Uint8Array(0);
  locked = false;
  readonly writeSizes: number[] = [];
  readonly createSyncAccessHandle?: () => Promise<FakeSyncHandle>;
  readonly createWritable?: (options?: { keepExistingData?: boolean }) => Promise<FakeWritable>;

  constructor(mode: FakeMode) {
    if (mode === 'sync' || mode === 'both') {
      this.createSyncAccessHandle = async () => new FakeSyncHandle(this);
    }
    if (mode === 'writable' || mode === 'both') {
      this.createWritable = async (options) =>
        new FakeWritable(this, options?.keepExistingData ?? false);
    }
  }
  async getFile(): Promise<FakeFile> {
    if (this.locked) throw new DOMException('locked', 'NoModificationAllowedError');
    return new FakeFile(this.data.slice());
  }
}

type FakeMode = 'sync' | 'writable' | 'both' | 'none';

class FakeDirectory {
  readonly files = new Map<string, FakeFileHandle>();
  readonly dirs = new Map<string, FakeDirectory>();

  constructor(private readonly mode: FakeMode) {}

  async getDirectoryHandle(name: string, options?: { create?: boolean }): Promise<FakeDirectory> {
    const existing = this.dirs.get(name);
    if (existing) return existing;
    if (!options?.create) throw notFound(name);
    const dir = new FakeDirectory(this.mode);
    this.dirs.set(name, dir);
    return dir;
  }
  async getFileHandle(name: string, options?: { create?: boolean }): Promise<FakeFileHandle> {
    const existing = this.files.get(name);
    if (existing) return existing;
    if (!options?.create) throw notFound(name);
    const file = new FakeFileHandle(this.mode);
    this.files.set(name, file);
    return file;
  }
  async removeEntry(name: string): Promise<void> {
    if (!this.files.delete(name) && !this.dirs.delete(name)) throw notFound(name);
  }
  async *keys(): AsyncGenerator<string> {
    yield* [...this.files.keys(), ...this.dirs.keys()];
  }
}

function installFakeRoot(mode: FakeMode = 'sync'): FakeDirectory {
  const root = new FakeDirectory(mode);
  setOpfsRootProvider(async () => root);
  return root;
}

function modelsDir(root: FakeDirectory): FakeDirectory {
  const dir = root.dirs.get(OPFS_DIRECTORY);
  if (!dir) throw new Error('models directory was not created');
  return dir;
}

function fileBytes(root: FakeDirectory, name: string): Uint8Array {
  const file = modelsDir(root).files.get(name);
  if (!file) throw new Error(`${name} missing`);
  return file.data;
}

async function openStore(key: string, flushBytes?: number): Promise<ChunkStore> {
  const store = await createOpfsStore(key, flushBytes === undefined ? {} : { flushBytes });
  if (!store) throw new Error('expected an OPFS store');
  return store;
}

const bytes = (...values: number[]): Uint8Array => Uint8Array.from(values);
const META = { sha256: 'a'.repeat(64), size: 6 };

afterEach(() => {
  setOpfsRootProvider(null);
  vi.unstubAllGlobals();
});

// ---------------------------------------------------------------------------

describe('MemoryChunkStore', () => {
  it('starts empty', async () => {
    const store = new MemoryChunkStore();
    expect(await store.size()).toBe(0);
    expect(await store.readAll()).toEqual(new Uint8Array(0));
    expect(await store.completeMeta()).toBeNull();
  });

  it('appends chunks in order and reports the total size', async () => {
    const store = new MemoryChunkStore();
    await store.append(bytes(1, 2));
    await store.append(bytes(3));
    await store.append(new Uint8Array(0));
    expect(await store.size()).toBe(3);
    expect(Array.from(await store.readAll())).toEqual([1, 2, 3]);
  });

  it('copies appended chunks so later caller mutation has no effect', async () => {
    const store = new MemoryChunkStore();
    const chunk = bytes(9, 9);
    await store.append(chunk);
    chunk[0] = 0;
    const all = await store.readAll();
    all[1] = 0;
    expect(Array.from(await store.readAll())).toEqual([9, 9]);
  });

  it('records and returns completion metadata as a copy', async () => {
    const store = new MemoryChunkStore();
    await store.append(bytes(1, 2, 3, 4, 5, 6));
    await store.markComplete(META);
    const meta = await store.completeMeta();
    expect(meta).toEqual(META);
    expect(meta).not.toBe(META);
  });

  it('ignores completion metadata that disagrees with the stored size', async () => {
    const store = new MemoryChunkStore();
    await store.append(bytes(1, 2));
    await store.markComplete(META);
    expect(await store.completeMeta()).toBeNull();
  });

  it('invalidates completion when more bytes are appended', async () => {
    const store = new MemoryChunkStore();
    await store.append(bytes(1, 2, 3, 4, 5, 6));
    await store.markComplete(META);
    await store.append(bytes(7));
    expect(await store.completeMeta()).toBeNull();
  });

  it('clear() drops bytes and metadata', async () => {
    const store = new MemoryChunkStore();
    await store.append(bytes(1, 2, 3, 4, 5, 6));
    await store.markComplete(META);
    await store.clear();
    expect(await store.size()).toBe(0);
    expect(await store.completeMeta()).toBeNull();
  });

  it('rejects malformed completion metadata', async () => {
    const store = new MemoryChunkStore();
    await expect(store.markComplete({ sha256: '', size: 1 })).rejects.toThrow(TypeError);
    await expect(store.markComplete({ sha256: 'ab', size: -1 })).rejects.toThrow(TypeError);
  });
});

describe('createOpfsStore availability', () => {
  it('returns null when the storage API is missing', async () => {
    vi.stubGlobal('navigator', {});
    expect(await createOpfsStore('fast')).toBeNull();
  });

  it('returns null when navigator.storage.getDirectory throws', async () => {
    vi.stubGlobal('navigator', {
      storage: { getDirectory: () => Promise.reject(new DOMException('denied', 'SecurityError')) },
    });
    expect(await createOpfsStore('fast')).toBeNull();
  });

  it('uses navigator.storage.getDirectory by default', async () => {
    const root = new FakeDirectory('sync');
    vi.stubGlobal('navigator', { storage: { getDirectory: async () => root } });
    const store = await createOpfsStore('fast');
    expect(store).not.toBeNull();
    expect(root.dirs.has(OPFS_DIRECTORY)).toBe(true);
  });

  it('returns null when an injected root provider throws', async () => {
    setOpfsRootProvider(() => Promise.reject(new Error('boom')));
    expect(await createOpfsStore('fast')).toBeNull();
  });

  it('returns null when file handles support neither writing API', async () => {
    installFakeRoot('none');
    expect(await createOpfsStore('fast')).toBeNull();
  });

  it.each(['', '..', '.hidden', 'a/b', 'a\\b', 'x'.repeat(200)])(
    'rejects invalid key %j',
    async (key) => {
      installFakeRoot();
      await expect(createOpfsStore(key)).rejects.toThrow(RangeError);
    },
  );

  it('flushes in batches of at least 8 MB by default', async () => {
    expect(OPFS_FLUSH_BYTES).toBeGreaterThanOrEqual(8 * 1024 * 1024);
    const root = installFakeRoot();
    const store = await openStore('fast');
    await store.append(new Uint8Array(1024 * 1024));
    expect(fileBytes(root, 'fast.bin').byteLength).toBe(0);
    expect(await store.size()).toBe(1024 * 1024);
  });
});

describe.each(['sync', 'writable'] as const)('OPFS store (%s writes)', (mode) => {
  it('buffers appends and flushes full batches to `${key}.bin`', async () => {
    const root = installFakeRoot(mode);
    const store = await openStore('fast', 4);
    await store.append(bytes(1, 2, 3));
    expect(fileBytes(root, 'fast.bin').byteLength).toBe(0);
    expect(await store.size()).toBe(3);

    await store.append(bytes(4, 5, 6));
    expect(Array.from(fileBytes(root, 'fast.bin'))).toEqual([1, 2, 3, 4]);
    expect(await store.size()).toBe(6);
    expect(modelsDir(root).files.get('fast.bin')?.writeSizes).toEqual([4]);
  });

  it('splits a chunk larger than the batch across several flushes', async () => {
    const root = installFakeRoot(mode);
    const store = await openStore('fast', 4);
    await store.append(bytes(1, 2, 3, 4, 5, 6, 7, 8, 9));
    expect(Array.from(fileBytes(root, 'fast.bin'))).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
    expect(Array.from(await store.readAll())).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9]);
  });

  it('readAll() flushes pending bytes', async () => {
    const root = installFakeRoot(mode);
    const store = await openStore('fast', 64);
    await store.append(bytes(1, 2));
    await store.append(bytes(3));
    expect(Array.from(await store.readAll())).toEqual([1, 2, 3]);
    expect(Array.from(fileBytes(root, 'fast.bin'))).toEqual([1, 2, 3]);
  });

  it('resumes from the persisted size in a new store instance', async () => {
    installFakeRoot(mode);
    const first = await openStore('pro', 64);
    await first.append(bytes(1, 2, 3));
    await first.readAll();

    const second = await openStore('pro', 64);
    expect(await second.size()).toBe(3);
    await second.append(bytes(4));
    expect(Array.from(await second.readAll())).toEqual([1, 2, 3, 4]);
  });

  it('markComplete() flushes and persists metadata to `${key}.json`', async () => {
    const root = installFakeRoot(mode);
    const store = await openStore('fast', 64);
    await store.append(bytes(1, 2, 3, 4, 5, 6));
    await store.markComplete(META);

    expect(fileBytes(root, 'fast.bin').byteLength).toBe(6);
    const json: unknown = JSON.parse(new TextDecoder().decode(fileBytes(root, 'fast.json')));
    expect(json).toMatchObject(META);
    expect(await store.completeMeta()).toEqual(META);

    const reopened = await openStore('fast', 64);
    expect(await reopened.completeMeta()).toEqual(META);
  });

  it('treats metadata as stale when the data file size disagrees', async () => {
    const root = installFakeRoot(mode);
    const store = await openStore('fast', 64);
    await store.append(bytes(1, 2, 3, 4, 5, 6));
    await store.markComplete(META);
    const dataFile = modelsDir(root).files.get('fast.bin');
    if (dataFile) dataFile.data = bytes(1, 2);

    const reopened = await openStore('fast', 64);
    expect(await reopened.completeMeta()).toBeNull();
  });

  it('treats unparseable metadata as incomplete', async () => {
    const root = installFakeRoot(mode);
    const store = await openStore('fast', 64);
    await store.append(bytes(1, 2, 3, 4, 5, 6));
    await store.markComplete(META);
    const metaFile = modelsDir(root).files.get('fast.json');
    if (metaFile) metaFile.data = new TextEncoder().encode('{not json');

    const reopened = await openStore('fast', 64);
    expect(await reopened.completeMeta()).toBeNull();
  });

  it('appending after completion removes the metadata file', async () => {
    const root = installFakeRoot(mode);
    const store = await openStore('fast', 64);
    await store.append(bytes(1, 2, 3, 4, 5, 6));
    await store.markComplete(META);
    await store.append(bytes(7));
    expect(await store.completeMeta()).toBeNull();
    expect(modelsDir(root).files.has('fast.json')).toBe(false);
  });

  it('clear() empties the data file, drops pending bytes and removes metadata', async () => {
    const root = installFakeRoot(mode);
    const store = await openStore('fast', 4);
    await store.append(bytes(1, 2, 3, 4, 5, 6));
    await store.markComplete(META);
    await store.append(bytes(7));
    await store.clear();

    expect(await store.size()).toBe(0);
    expect(await store.completeMeta()).toBeNull();
    expect(fileBytes(root, 'fast.bin').byteLength).toBe(0);
    expect(modelsDir(root).files.has('fast.json')).toBe(false);
    await store.append(bytes(8));
    expect(Array.from(await store.readAll())).toEqual([8]);
  });

  it('serialises concurrent appends', async () => {
    installFakeRoot(mode);
    const store = await openStore('fast', 2);
    await Promise.all([
      store.append(bytes(1, 2, 3)),
      store.append(bytes(4, 5)),
      store.append(bytes(6)),
    ]);
    expect(Array.from(await store.readAll())).toEqual([1, 2, 3, 4, 5, 6]);
  });
});

describe('listCachedModels / deleteCachedModel', () => {
  it('returns an empty list when OPFS is unavailable', async () => {
    vi.stubGlobal('navigator', {});
    expect(await listCachedModels()).toEqual([]);
  });

  it('returns an empty list before anything was cached', async () => {
    installFakeRoot();
    expect(await listCachedModels()).toEqual([]);
  });

  it('lists partial and complete downloads sorted by key', async () => {
    const root = installFakeRoot();
    const pro = await openStore('pro', 64);
    await pro.append(bytes(1, 2, 3));
    await pro.readAll();
    const fast = await openStore('fast', 64);
    await fast.append(bytes(1, 2, 3, 4, 5, 6));
    await fast.markComplete(META);
    await modelsDir(root).getFileHandle('notes.txt', { create: true });
    await modelsDir(root).getFileHandle('fast.bin.crswap', { create: true });

    expect(await listCachedModels()).toEqual([
      { key: 'fast', bytes: 6, complete: true },
      { key: 'pro', bytes: 3, complete: false },
    ]);
  });

  it('lists an orphaned metadata file as an incomplete entry', async () => {
    const root = installFakeRoot();
    const store = await openStore('fast', 64);
    await store.append(bytes(1, 2, 3, 4, 5, 6));
    await store.markComplete(META);
    await modelsDir(root).removeEntry('fast.bin');
    expect(await listCachedModels()).toEqual([{ key: 'fast', bytes: 0, complete: false }]);
  });

  it('deletes both the data and metadata files', async () => {
    const root = installFakeRoot();
    const store = await openStore('fast', 64);
    await store.append(bytes(1, 2, 3, 4, 5, 6));
    await store.markComplete(META);
    await deleteCachedModel('fast');
    expect(modelsDir(root).files.size).toBe(0);
    expect(await listCachedModels()).toEqual([]);
  });

  it('deleting an unknown key or without OPFS is a no-op', async () => {
    installFakeRoot();
    await expect(deleteCachedModel('missing')).resolves.toBeUndefined();
    setOpfsRootProvider(null);
    vi.stubGlobal('navigator', {});
    await expect(deleteCachedModel('missing')).resolves.toBeUndefined();
  });

  it('rejects invalid keys', async () => {
    installFakeRoot();
    await expect(deleteCachedModel('../x')).rejects.toThrow(RangeError);
  });
});

describe('requestPersistentStorage', () => {
  it('returns false when the API is missing', async () => {
    vi.stubGlobal('navigator', {});
    expect(await requestPersistentStorage()).toBe(false);
  });

  it('returns true without prompting when storage is already persisted', async () => {
    const persist = vi.fn(async () => false);
    vi.stubGlobal('navigator', { storage: { persisted: async () => true, persist } });
    expect(await requestPersistentStorage()).toBe(true);
    expect(persist).not.toHaveBeenCalled();
  });

  it('returns the result of navigator.storage.persist()', async () => {
    vi.stubGlobal('navigator', {
      storage: { persisted: async () => false, persist: async () => true },
    });
    expect(await requestPersistentStorage()).toBe(true);
  });

  it('returns false when persist() throws', async () => {
    vi.stubGlobal('navigator', { storage: { persist: () => Promise.reject(new Error('nope')) } });
    expect(await requestPersistentStorage()).toBe(false);
  });
});
