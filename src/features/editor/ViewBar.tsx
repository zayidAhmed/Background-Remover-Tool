/**
 * Floating view controls under the canvas: view mode, preview backdrop and zoom.
 */
import { Columns2, Eye, Layers, Maximize2, Scan, ZoomIn, ZoomOut } from 'lucide-react';
import { useAppStore, type Backdrop, type ViewMode } from '../../app/store';
import { IconButton, Segmented } from '../../ui/controls';
import { useStudioUi } from '../studio/studioUi';
import { ZOOM_STEP } from './viewportMath';
import { effectiveZoom, zoomBy, zoomToActualPixels } from './zoom';
import styles from './editor.module.css';

const MODES: ReadonlyArray<{ value: ViewMode; label: string; icon: React.ReactNode }> = [
  { value: 'result', label: 'Result', icon: <Layers size={14} /> },
  { value: 'compare', label: 'Compare', icon: <Columns2 size={14} /> },
  { value: 'mask', label: 'Mask', icon: <Scan size={14} /> },
];

const BACKDROPS: ReadonlyArray<{ value: Backdrop; label: string }> = [
  { value: 'checker', label: 'Checkerboard' },
  { value: 'light', label: 'Light' },
  { value: 'dark', label: 'Dark' },
];

export function ViewBar() {
  const view = useAppStore((s) => s.view);
  const setView = useAppStore((s) => s.setView);
  const hasRender = useAppStore((s) => s.render !== null);
  const render = useAppStore((s) => s.render);
  const fullWidth = useAppStore((s) => s.jobs.find((j) => j.id === s.activeJobId)?.info?.width);
  const setPeek = useStudioUi((s) => s.setPeekOriginal);
  const stageScale = useStudioUi((s) => s.stageScale);
  const planScale = useStudioUi((s) => s.planScale);
  const effective =
    view.zoom === 'fit' || !render || !fullWidth
      ? null
      : effectiveZoom(stageScale, planScale, render.width, fullWidth);
  const actualPixels = (): void => {
    if (render && fullWidth) zoomToActualPixels(render.width, fullWidth);
  };

  return (
    <div className={styles.viewBar} data-viewport-ui>
      <Segmented
        label="View"
        value={view.mode === 'original' ? 'result' : view.mode}
        options={MODES}
        onChange={(mode) => setView({ mode })}
      />
      <IconButton
        label="Hold to see the original"
        shortcut="\\"
        icon={<Eye size={16} />}
        disabled={!hasRender}
        onPointerDown={() => setPeek(true)}
        onPointerUp={() => setPeek(false)}
        onPointerLeave={() => setPeek(false)}
        onPointerCancel={() => setPeek(false)}
        onBlur={() => setPeek(false)}
        onKeyDown={(e) => {
          if (e.key === ' ' || e.key === 'Enter') setPeek(true);
        }}
        onKeyUp={() => setPeek(false)}
      />
      <span className={styles.divider} aria-hidden="true" />
      <div className={styles.backdrops} role="group" aria-label="Preview backdrop">
        {BACKDROPS.map((b) => (
          <button
            key={b.value}
            type="button"
            aria-pressed={view.backdrop === b.value}
            aria-label={`${b.label} backdrop`}
            title={`${b.label} backdrop`}
            className={styles.backdropSwatch}
            data-backdrop={b.value}
            onClick={() => setView({ backdrop: b.value })}
          />
        ))}
      </div>
      <span className={styles.divider} aria-hidden="true" />
      <IconButton
        label="Zoom out"
        shortcut="−"
        icon={<ZoomOut size={16} />}
        onClick={() => zoomBy(1 / ZOOM_STEP)}
      />
      <button
        type="button"
        className={styles.zoomReadout}
        title="Show at 100% (actual pixels)"
        aria-label={`Zoom ${effective === null ? 'to fit' : `${Math.round(effective * 100)}%`}. Show actual pixels`}
        onClick={actualPixels}
      >
        {effective === null ? 'Fit' : `${Math.round(effective * 100)}%`}
      </button>
      <IconButton
        label="Zoom in"
        shortcut="+"
        icon={<ZoomIn size={16} />}
        onClick={() => zoomBy(ZOOM_STEP)}
      />
      <IconButton
        label="Fit to screen"
        shortcut="0"
        icon={<Maximize2 size={15} />}
        pressed={view.zoom === 'fit'}
        onClick={() => setView({ zoom: 'fit', panX: 0, panY: 0 })}
      />
    </div>
  );
}
