/** Small formatting helpers shared by studio panels. */
import type { ProgressInfo } from '../../app/store';
import type { EngineStatus } from '../../app/store';

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 MB';
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  if (bytes < 1024 ** 3) return `${Math.round(bytes / 1024 / 1024)} MB`;
  return `${(bytes / 1024 ** 3).toFixed(1)} GB`;
}

export function formatSeconds(seconds: number | undefined): string {
  if (seconds === undefined || !Number.isFinite(seconds)) return '—';
  return seconds < 10 ? `~${seconds.toFixed(1)} s` : `~${Math.round(seconds)} s`;
}

export function formatPercent(fraction: number): string {
  return `${Math.round(fraction * 100)}%`;
}

export function formatDimensions(width: number, height: number): string {
  return `${width.toLocaleString()} × ${height.toLocaleString()}`;
}

/** Statuses during which the engine is busy and the heat scan should run. */
export const BUSY_STATUSES: ReadonlySet<EngineStatus> = new Set([
  'starting',
  'downloading',
  'warming',
  'decoding',
  'segmenting',
]);

/** Human label for the current engine activity, or null when idle. */
export function statusLabel(
  status: EngineStatus,
  progress: ProgressInfo | null,
  modelLabel?: string,
): string | null {
  switch (status) {
    case 'starting':
      return 'Checking your device…';
    case 'downloading': {
      const what = modelLabel ? `${modelLabel} model` : 'AI model';
      if (progress?.loaded !== undefined && progress.total) {
        return `Downloading the ${what} · ${formatBytes(progress.loaded)} of ${formatBytes(progress.total)}`;
      }
      return `Downloading the ${what}…`;
    }
    case 'warming':
      return 'Preparing the AI model (faster next time)…';
    case 'decoding':
      return 'Reading your image…';
    case 'segmenting':
      return progress?.detail ? `Finding the subject · ${progress.detail}` : 'Finding the subject…';
    case 'rendering':
      return 'Refining edges…';
    case 'exporting':
      return progress?.detail ? `Exporting · ${progress.detail}` : 'Exporting at full resolution…';
    default:
      return null;
  }
}
