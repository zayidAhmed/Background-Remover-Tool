/**
 * UI-side helpers for the model cache (OPFS), used by pre-warming and the model manager.
 */
import { getModel, MODELS, storeKey } from '../engine/models/manifest';
import { deleteCachedModel, listCachedModels, type CachedModelInfo } from '../engine/models/store';
import type { TierId } from '../engine/types';

export interface TierCacheStatus {
  readonly tier: TierId;
  readonly bytes: number;
  readonly complete: boolean;
}

/** Cache status for every tier in the manifest. Never throws. */
export async function tierCacheStatus(): Promise<TierCacheStatus[]> {
  let cached: CachedModelInfo[] = [];
  try {
    cached = await listCachedModels();
  } catch {
    cached = [];
  }
  return MODELS.map((model) => {
    const entry = cached.find((c) => c.key === storeKey(model));
    return { tier: model.id, bytes: entry?.bytes ?? 0, complete: entry?.complete ?? false };
  });
}

/** True when the tier's model is fully downloaded and verified in the cache. */
export async function isTierCached(tier: TierId): Promise<boolean> {
  const status = await tierCacheStatus();
  return status.some((s) => s.tier === tier && s.complete);
}

/** Deletes a tier's cached model. */
export function deleteTierCache(tier: TierId): Promise<void> {
  return deleteCachedModel(storeKey(getModel(tier)));
}
