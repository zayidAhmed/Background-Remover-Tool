/**
 * Batch queue strip along the bottom of the studio. Shown when more than one image is open.
 */
import { Archive, CircleCheck, CircleX, LoaderCircle, X } from 'lucide-react';
import { exportAllAsZip, processJob, removeJob } from '../../app/controller';
import { useAppStore, type Job } from '../../app/store';
import { Button } from '../../ui/controls';
import styles from './batch.module.css';

function StatusBadge({ job }: { readonly job: Job }) {
  if (job.status === 'processing')
    return <LoaderCircle className={styles.spin} size={14} aria-label="Processing" />;
  if (job.status === 'ready') return <CircleCheck size={14} aria-label="Done" />;
  if (job.status === 'error') return <CircleX size={14} aria-label="Failed" />;
  return null;
}

export function Filmstrip() {
  const jobs = useAppStore((s) => s.jobs);
  const activeJobId = useAppStore((s) => s.activeJobId);
  const busy = useAppStore(
    (s) => s.jobs.some((j) => j.status === 'processing') || s.status === 'exporting',
  );
  if (jobs.length < 2) return null;
  const done = jobs.filter((j) => j.status === 'ready').length;

  return (
    <section className={styles.strip} aria-label="Images in this batch">
      <ol className={styles.list}>
        {jobs.map((job, index) => (
          <li
            key={job.id}
            className={styles.item}
            data-active={job.id === activeJobId}
            data-status={job.status}
          >
            <button
              type="button"
              className={styles.thumbButton}
              aria-current={job.id === activeJobId ? 'true' : undefined}
              aria-label={`Image ${index + 1}: ${job.name}${job.status === 'error' ? ' (failed)' : ''}`}
              disabled={busy && job.id !== activeJobId}
              onClick={() => job.id !== activeJobId && void processJob(job.id)}
            >
              {job.thumbUrl ? <img src={job.thumbUrl} alt="" decoding="async" /> : null}
              <span className={styles.badge} data-status={job.status}>
                <StatusBadge job={job} />
              </span>
            </button>
            <button
              type="button"
              className={styles.remove}
              aria-label={`Remove ${job.name}`}
              disabled={busy}
              onClick={() => removeJob(job.id)}
            >
              <X size={12} aria-hidden="true" />
            </button>
          </li>
        ))}
      </ol>
      <div className={styles.summary}>
        <span className={styles.count}>
          {jobs.length} images{done > 0 ? ` · ${done} done` : ''}
        </span>
        <Button
          size="small"
          variant="outline"
          icon={<Archive size={14} />}
          disabled={busy}
          onClick={() => void exportAllAsZip()}
        >
          Download all (ZIP)
        </Button>
      </div>
    </section>
  );
}
