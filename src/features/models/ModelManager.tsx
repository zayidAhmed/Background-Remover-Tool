/**
 * Model manager: pick a quality tier, see download sizes, speed estimates and what is cached,
 * delete cached models and ask the browser to keep them.
 */
import { useCallback, useEffect, useState } from 'react';
import { Check, CloudDownload, HardDrive, Trash } from 'lucide-react';
import { deleteTierCache, tierCacheStatus, type TierCacheStatus } from '../../app/cache';
import { startEngine, switchTier } from '../../app/controller';
import { useAppStore } from '../../app/store';
import { estimateSeconds, type Capabilities, type TierOption } from '../../engine/capabilities';
import { getModel } from '../../engine/models/manifest';
import type { Backend, TierId } from '../../engine/types';
import { Button } from '../../ui/controls';
import { Dialog } from '../../ui/Dialog';
import { BUSY_STATUSES, formatBytes, formatSeconds } from '../studio/format';
import { useStudioUi } from '../studio/studioUi';
import styles from './models.module.css';

interface StorageInfo {
  readonly usage: number;
  readonly quota: number;
  readonly persisted: boolean;
}

async function readStorage(): Promise<StorageInfo | null> {
  if (!navigator.storage?.estimate) return null;
  const [estimate, persisted] = await Promise.all([
    navigator.storage.estimate(),
    navigator.storage.persisted?.() ?? Promise.resolve(false),
  ]);
  return { usage: estimate.usage ?? 0, quota: estimate.quota ?? 0, persisted };
}

export function ModelManager() {
  const openDialog = useStudioUi((s) => s.openDialog);
  const decision = useAppStore((s) => s.decision);
  const activeModel = useAppStore((s) => s.activeModel);
  const status = useAppStore((s) => s.status);
  const [cache, setCache] = useState<readonly TierCacheStatus[]>([]);
  const [storage, setStorage] = useState<StorageInfo | null>(null);

  const refresh = useCallback(
    (): Promise<void> =>
      Promise.all([tierCacheStatus(), readStorage().catch(() => null)]).then(
        ([nextCache, nextStorage]) => {
          setCache(nextCache);
          setStorage(nextStorage);
        },
      ),
    [],
  );

  useEffect(() => {
    void startEngine().catch(() => undefined);
    void refresh();
  }, [refresh]);

  // Re-read the cache once a download finishes.
  useEffect(() => {
    if (status === 'ready' || status === 'idle') void refresh();
  }, [status, refresh]);

  const capabilities = useAppStore((s) => s.capabilities);
  const options: TierOption[] = decision
    ? [chosenOption(decision.tier, decision.backend, capabilities), ...decision.alternatives].sort(
        (a, b) => order(a.tier) - order(b.tier),
      )
    : [];
  const busy = BUSY_STATUSES.has(status) || status === 'rendering' || status === 'exporting';

  return (
    <Dialog
      title="Quality and models"
      lede={decision?.reason ?? 'Checking what your device can run…'}
      onClose={() => openDialog(null)}
      wide
    >
      <ul className={styles.list}>
        {options.map((option) => {
          const model = getModel(option.tier);
          const cached = cache.find((c) => c.tier === option.tier);
          const active = activeModel?.tier === option.tier;
          return (
            <li key={option.tier} className={styles.item} data-active={active}>
              <div className={styles.itemHead}>
                <span className={styles.name}>{model.label}</span>
                <span className={styles.chip}>{option.backend === 'webgpu' ? 'GPU' : 'CPU'}</span>
                {option.tier === decision?.tier && !active ? (
                  <span className={styles.chipAccent}>Recommended</span>
                ) : null}
                {active ? (
                  <span className={styles.chipAccent}>
                    <Check size={11} aria-hidden="true" /> In use
                  </span>
                ) : null}
              </div>
              <p className={styles.description}>{model.description}</p>
              <dl className={styles.facts}>
                <div>
                  <dt>Download</dt>
                  <dd>{formatBytes(option.sizeBytes)}</dd>
                </div>
                <div>
                  <dt>Per image</dt>
                  <dd>{formatSeconds(option.estimatedSeconds)}</dd>
                </div>
                <div>
                  <dt>On this device</dt>
                  <dd>
                    {cached?.complete
                      ? 'Saved'
                      : cached && cached.bytes > 0
                        ? `${formatBytes(cached.bytes)} (partial)`
                        : 'Not saved'}
                  </dd>
                </div>
              </dl>
              <div className={styles.actions}>
                <Button
                  size="small"
                  variant={active ? 'outline' : 'primary'}
                  disabled={active || busy}
                  icon={cached?.complete ? undefined : <CloudDownload size={13} />}
                  onClick={() => void switchTier(option.tier)}
                >
                  {active ? 'Active' : cached?.complete ? 'Use this' : 'Download and use'}
                </Button>
                {cached && cached.bytes > 0 && !active ? (
                  <Button
                    size="small"
                    variant="ghost"
                    icon={<Trash size={13} />}
                    onClick={async () => {
                      await deleteTierCache(option.tier).catch(() => undefined);
                      await refresh();
                    }}
                  >
                    Delete
                  </Button>
                ) : null}
              </div>
            </li>
          );
        })}
      </ul>

      {storage ? (
        <div className={styles.storage}>
          <HardDrive size={16} aria-hidden="true" />
          <span>
            Using {formatBytes(storage.usage)}
            {storage.quota ? ` of ${formatBytes(storage.quota)} available` : ''}.{' '}
            {storage.persisted
              ? 'Saved models are protected from automatic clean-up.'
              : 'The browser may clear saved models when space runs low.'}
          </span>
          {!storage.persisted && navigator.storage?.persist ? (
            <Button
              size="small"
              variant="outline"
              onClick={async () => {
                await navigator.storage.persist().catch(() => false);
                await refresh();
              }}
            >
              Keep models
            </Button>
          ) : null}
        </div>
      ) : null}
    </Dialog>
  );
}

const ORDER: Record<TierId, number> = { fast: 0, pro: 1, compatible: 2, 'compatible-fp32': 3 };
function order(tier: TierId): number {
  return ORDER[tier];
}

/** The recommended/current option, which selectTier does not list among the alternatives. */
function chosenOption(tier: TierId, backend: Backend, caps: Capabilities | null): TierOption {
  const estimatedSeconds = caps ? estimateSeconds(tier, backend, caps) : undefined;
  return {
    tier,
    backend,
    sizeBytes: getModel(tier).size,
    ...(estimatedSeconds !== undefined ? { estimatedSeconds } : {}),
  };
}
