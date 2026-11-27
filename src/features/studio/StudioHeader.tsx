/**
 * Studio top bar: brand + file info, undo/redo, model badge, utilities, export, close.
 */
import { Cpu, Download, Gauge, Keyboard, Redo2, Undo2, X } from 'lucide-react';
import { closeStudio, exportActive } from '../../app/controller';
import { selectActiveJob, useAppStore } from '../../app/store';
import { canRedo, canUndo } from '../../engine/editing/history';
import { getModel } from '../../engine/models/manifest';
import { Button, IconButton } from '../../ui/controls';
import { formatDimensions } from './format';
import { useStudioUi } from './studioUi';
import styles from './studio.module.css';

export function StudioHeader() {
  const job = useAppStore(selectActiveJob);
  const history = useAppStore((s) => s.history);
  const undo = useAppStore((s) => s.undoStroke);
  const redo = useAppStore((s) => s.redoStroke);
  const activeModel = useAppStore((s) => s.activeModel);
  const decision = useAppStore((s) => s.decision);
  const hasRender = useAppStore((s) => s.render !== null);
  const busy = useAppStore((s) => s.status === 'exporting');
  const openDialog = useStudioUi((s) => s.openDialog);
  const mod = /Mac|iPhone|iPad/.test(navigator.platform) ? '⌘' : 'Ctrl+';

  const tier = activeModel?.tier ?? decision?.tier;
  const backend = activeModel?.backend ?? decision?.backend;
  const info = job?.info;

  return (
    <header className={styles.header}>
      <div className={styles.brand}>
        <span className={styles.mark} aria-hidden="true" />
        <span className={styles.wordmark}>ImageForge</span>
      </div>

      <div className={styles.fileInfo}>
        <h2 id="studio-title" className={styles.fileName} title={job?.name}>
          {job?.name ?? 'Studio'}
        </h2>
        {info ? (
          <span className={styles.fileMeta}>
            {formatDimensions(info.width, info.height)} · {info.format.toUpperCase()}
            {info.downscaled
              ? ` · resized from ${formatDimensions(info.originalWidth, info.originalHeight)}`
              : ''}
          </span>
        ) : null}
      </div>

      <div className={styles.headerGroup}>
        <IconButton
          label="Undo"
          shortcut={`${mod}Z`}
          icon={<Undo2 size={17} />}
          disabled={!canUndo(history)}
          onClick={undo}
        />
        <IconButton
          label="Redo"
          shortcut={`${mod}Shift+Z`}
          icon={<Redo2 size={17} />}
          disabled={!canRedo(history)}
          onClick={redo}
        />
      </div>

      <div className={styles.headerActions}>
        {tier ? (
          <button
            type="button"
            className={styles.tierBadge}
            onClick={() => openDialog('models')}
            title="Change quality model"
          >
            <Cpu size={14} aria-hidden="true" />
            <span>{getModel(tier).label}</span>
            <span className={styles.tierBackend}>{backend === 'webgpu' ? 'GPU' : 'CPU'}</span>
          </button>
        ) : null}
        <IconButton
          label="System check"
          icon={<Gauge size={17} />}
          onClick={() => openDialog('system')}
        />
        <IconButton
          label="Keyboard shortcuts"
          shortcut="?"
          icon={<Keyboard size={17} />}
          onClick={() => openDialog('shortcuts')}
        />
        <Button
          variant="primary"
          icon={<Download size={16} />}
          disabled={!hasRender || busy}
          onClick={() => void exportActive('download')}
          className={styles.downloadButton}
        >
          <span className={styles.downloadLabel}>Download</span>
        </Button>
        <IconButton label="Close studio" icon={<X size={18} />} onClick={closeStudio} />
      </div>
    </header>
  );
}
