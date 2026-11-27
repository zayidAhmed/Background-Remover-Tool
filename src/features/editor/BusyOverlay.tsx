/**
 * Progress card over the canvas while the engine works, plus the error card when the
 * active image failed. Announced politely to screen readers.
 */
import { Brush, CircleX, RotateCcw, Sparkles } from 'lucide-react';
import { processJob, switchTier } from '../../app/controller';
import { selectActiveJob, useAppStore } from '../../app/store';
import { getModel } from '../../engine/models/manifest';
import { Button } from '../../ui/controls';
import { statusLabel } from '../studio/format';
import styles from './editor.module.css';

export function BusyOverlay() {
  const status = useAppStore((s) => s.status);
  const progress = useAppStore((s) => s.progress);
  const decision = useAppStore((s) => s.decision);
  const activeModel = useAppStore((s) => s.activeModel);
  const job = useAppStore(selectActiveJob);
  const hasRender = useAppStore((s) => s.render !== null);
  const nothingFound = useAppStore(
    (s) =>
      s.render !== null &&
      s.render.bounds === null &&
      s.history.present.length === 0 &&
      s.tool === 'move',
  );
  const setTool = useAppStore((s) => s.setTool);
  const canPro =
    decision?.alternatives.some((a) => a.tier === 'pro') === true && activeModel?.tier !== 'pro';

  const tier = activeModel?.tier ?? decision?.tier;
  const label = statusLabel(status, progress, tier ? getModel(tier).label : undefined);
  const fraction =
    progress?.fraction ??
    (progress?.loaded !== undefined && progress.total
      ? progress.loaded / progress.total
      : undefined);

  if (job?.status === 'error' && !hasRender) {
    return (
      <div className={styles.card} data-viewport-ui role="alert">
        <CircleX size={22} className={styles.cardErrorIcon} aria-hidden="true" />
        <p className={styles.cardTitle}>Couldn’t process this image</p>
        <p className={styles.cardText}>{job.error}</p>
        <Button
          variant="primary"
          icon={<RotateCcw size={15} />}
          onClick={() => void processJob(job.id)}
        >
          Try again
        </Button>
      </div>
    );
  }

  if (nothingFound && status === 'ready') {
    return (
      <div className={styles.card} data-viewport-ui role="status">
        <p className={styles.cardTitle}>No clear subject found</p>
        <p className={styles.cardText}>
          Small or low-contrast subjects can be missed.{' '}
          {canPro ? 'Pro quality looks at more detail, or paint' : 'Paint'} the subject in with the
          Restore brush.
        </p>
        <div className={styles.cardActions}>
          {canPro ? (
            <Button
              variant="primary"
              icon={<Sparkles size={15} />}
              onClick={() => void switchTier('pro')}
            >
              Try Pro quality
            </Button>
          ) : null}
          <Button
            variant={canPro ? 'outline' : 'primary'}
            icon={<Brush size={15} />}
            onClick={() => setTool('restore')}
          >
            Use Restore brush
          </Button>
        </div>
      </div>
    );
  }

  return (
    <div className={styles.progressDock}>
      {/* Announce stage changes only, not every progress tick. */}
      <span className="visually-hidden" aria-live="polite">
        {statusLabel(status, null, tier ? getModel(tier).label : undefined) ?? ''}
      </span>
      {label ? (
        <div className={styles.progress} data-viewport-ui>
          <span className={styles.progressText}>{label}</span>
          <span
            className={styles.progressBar}
            role="progressbar"
            aria-label={label}
            aria-valuemin={0}
            aria-valuemax={100}
            {...(fraction !== undefined ? { 'aria-valuenow': Math.round(fraction * 100) } : {})}
            data-indeterminate={fraction === undefined}
          >
            <span style={{ transform: `scaleX(${fraction ?? 0.35})` }} />
          </span>
        </div>
      ) : null}
    </div>
  );
}
