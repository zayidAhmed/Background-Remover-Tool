/**
 * Loads a model tier: verified (resumable, cached) download, then ORT session creation.
 * If a cached file turns out to be unreadable by ORT, the cache is cleared and the model
 * is downloaded once more before giving up.
 */
import { classifyInferenceError } from './inference/errors';
import { EngineError } from './inference/protocol';
import { createSession, type SessionHandle } from './inference/session';
import { DownloadError, downloadModel, type DownloadProgress } from './models/downloader';
import { getModel, modelSources, storeKey, type ModelSpec } from './models/manifest';
import { createOpfsStore, MemoryChunkStore, type ChunkStore } from './models/store';
import type { Backend, TierId } from './types';

export interface LoadModelOptions {
  readonly tier: TierId;
  readonly backend: Backend;
  readonly mirrorBase?: string;
  readonly preferMirror?: boolean;
  readonly signal?: AbortSignal;
  readonly onDownload?: (progress: DownloadProgress) => void;
  readonly onWarmup?: () => void;
}

export interface LoadedModel {
  readonly session: SessionHandle;
  readonly createMs: number;
  readonly fromCache: boolean;
}

/** Dependencies, injectable for tests. */
export interface ModelLoaderDeps {
  readonly openStore: (key: string) => Promise<ChunkStore>;
  readonly download: typeof downloadModel;
  readonly create: typeof createSession;
  readonly now: () => number;
}

/** OPFS key for a model's cached bytes (re-exported for existing callers). */
export { storeKey } from './models/manifest';

const defaultDeps: ModelLoaderDeps = {
  openStore: async (key) => (await createOpfsStore(key)) ?? new MemoryChunkStore(),
  download: downloadModel,
  create: createSession,
  now: () => performance.now(),
};

async function fetchBytes(
  model: ModelSpec,
  store: ChunkStore,
  options: LoadModelOptions,
  deps: ModelLoaderDeps,
): Promise<Uint8Array> {
  try {
    return await deps.download({
      sources: modelSources(model, {
        ...(options.mirrorBase !== undefined ? { mirrorBase: options.mirrorBase } : {}),
        ...(options.preferMirror !== undefined ? { preferMirror: options.preferMirror } : {}),
      }),
      expectedSize: model.size,
      sha256: model.sha256,
      store,
      ...(options.onDownload ? { onProgress: options.onDownload } : {}),
      ...(options.signal ? { signal: options.signal } : {}),
    });
  } catch (error) {
    if (error instanceof DownloadError && error.code === 'aborted') {
      throw new EngineError('cancelled', 'Model download cancelled');
    }
    const detail = error instanceof Error ? error.message : String(error);
    throw new EngineError(
      'download-failed',
      `Couldn't download the ${model.label} model. ${detail}`,
    );
  }
}

/** Downloads (or reads from cache) and initialises the requested tier. */
export async function loadModel(
  options: LoadModelOptions,
  deps: ModelLoaderDeps = defaultDeps,
): Promise<LoadedModel> {
  const model = getModel(options.tier);
  if (!model.backends.includes(options.backend)) {
    throw new EngineError('internal', `${model.label} can't run on ${options.backend}`);
  }
  const store = await deps.openStore(storeKey(model));
  const cached = await store.completeMeta();
  const fromCache = cached?.sha256 === model.sha256 && cached.size === model.size;

  for (let attempt = 0; attempt < 2; attempt++) {
    const bytes = await fetchBytes(model, store, options, deps);
    options.onWarmup?.();
    const started = deps.now();
    try {
      const session = await deps.create(bytes, {
        tier: model.id,
        backend: options.backend,
        resolution: model.resolution,
      });
      return { session, createMs: Math.round(deps.now() - started), fromCache };
    } catch (error) {
      const failure = classifyInferenceError(error);
      if (failure === 'model-corrupt' && attempt === 0) {
        await store.clear();
        continue;
      }
      const detail = error instanceof Error ? error.message : String(error);
      throw new EngineError('inference-failed', detail, failure);
    }
  }
  throw new EngineError('inference-failed', 'The model file is damaged.', 'model-corrupt');
}
