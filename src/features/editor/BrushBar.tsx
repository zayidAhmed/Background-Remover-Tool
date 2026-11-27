/**
 * Context bar shown above the canvas while a brush tool is active.
 */
import { RotateCcw } from 'lucide-react';
import { useAppStore } from '../../app/store';
import { Button, Slider, Toggle } from '../../ui/controls';
import styles from './editor.module.css';

export const BRUSH_RADIUS_MIN = 0.003;
export const BRUSH_RADIUS_MAX = 0.15;

export function BrushBar() {
  const tool = useAppStore((s) => s.tool);
  const brush = useAppStore((s) => s.brush);
  const setBrush = useAppStore((s) => s.setBrush);
  const strokes = useAppStore((s) => s.history.present.length);
  const clearStrokes = useAppStore((s) => s.clearStrokes);
  if (tool !== 'restore' && tool !== 'erase') return null;

  return (
    <div
      className={styles.brushBar}
      data-viewport-ui
      role="toolbar"
      aria-label={`${tool === 'restore' ? 'Restore' : 'Erase'} brush settings`}
    >
      <span className={styles.brushName} data-mode={tool}>
        {tool === 'restore' ? 'Restore' : 'Erase'}
      </span>
      <div className={styles.brushSlider}>
        <Slider
          label="Size"
          value={brush.radius}
          min={BRUSH_RADIUS_MIN}
          max={BRUSH_RADIUS_MAX}
          step={0.001}
          format={(v) => `${Math.round(v * 1000) / 10}%`}
          onChange={(radius) => setBrush({ radius })}
        />
      </div>
      <div className={styles.brushSlider}>
        <Slider
          label="Hardness"
          value={brush.hardness}
          min={0}
          max={1}
          format={(v) => `${Math.round(v * 100)}%`}
          onChange={(hardness) => setBrush({ hardness })}
        />
      </div>
      <div className={styles.brushToggle}>
        <Toggle
          label="Snap to edges"
          checked={brush.edgeAware}
          onChange={(edgeAware) => setBrush({ edgeAware })}
        />
      </div>
      <Button
        size="small"
        variant="ghost"
        icon={<RotateCcw size={13} />}
        disabled={strokes === 0}
        onClick={clearStrokes}
      >
        Clear edits
      </Button>
    </div>
  );
}
