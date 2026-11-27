/**
 * Edge refinement controls (pipeline steps 5–7). Changes re-render the matte only; the
 * model is re-run only when HD edges is toggled.
 */
import { RotateCcw, Sparkles } from 'lucide-react';
import { useAppStore } from '../../app/store';
import { getModel } from '../../engine/models/manifest';
import { DEFAULT_REFINE_SETTINGS } from '../../engine/types';
import { Button, Section, Slider, Toggle } from '../../ui/controls';
import { useStudioUi } from '../studio/studioUi';
import styles from './panels.module.css';

const SNAP_MAX = 0.012;
const HAZE_MAX = 0.35;
const SPECK_MAX = 0.005;
const SHIFT_RANGE = 12;
const FEATHER_MAX = 20;

const pct = (v: number): string => `${Math.round(v * 100)}%`;

export function RefinePanel() {
  const settings = useAppStore((s) => s.settings);
  const setSettings = useAppStore((s) => s.setSettings);
  const resetSettings = useAppStore((s) => s.resetSettings);
  const hdEdges = useAppStore((s) => s.hdEdges);
  const setHdEdges = useAppStore((s) => s.setHdEdges);
  const activeModel = useAppStore((s) => s.activeModel);
  const openDialog = useStudioUi((s) => s.openDialog);
  const isDefault = JSON.stringify(settings) === JSON.stringify(DEFAULT_REFINE_SETTINGS);

  return (
    <>
      <Section
        title="Edges"
        action={
          <Button
            size="small"
            variant="ghost"
            icon={<RotateCcw size={12} />}
            disabled={isDefault}
            onClick={resetSettings}
          >
            Reset
          </Button>
        }
      >
        <Slider
          label="Snap to image edges"
          value={settings.edgeSnap}
          min={0}
          max={SNAP_MAX}
          step={0.0005}
          format={(v) => (v === 0 ? 'Off' : pct(v / SNAP_MAX))}
          hint="Aligns the cut to real edges in your photo."
          onChange={(edgeSnap) => setSettings({ edgeSnap })}
        />
        <Slider
          label="Clean up haze"
          value={settings.hazeLow}
          min={0}
          max={HAZE_MAX}
          step={0.005}
          format={(v) => pct(v / HAZE_MAX)}
          hint="Removes faint, semi-transparent leftovers."
          onChange={(hazeLow) =>
            setSettings({ hazeLow, hazeHigh: Math.max(hazeLow + 0.05, 1 - hazeLow) })
          }
        />
        <Slider
          label="Remove specks"
          value={settings.speckArea}
          min={0}
          max={SPECK_MAX}
          step={0.0001}
          format={(v) => (v === 0 ? 'Off' : pct(v / SPECK_MAX))}
          hint="Deletes small detached islands."
          onChange={(speckArea) => setSettings({ speckArea })}
        />
        <Slider
          label="Shift edge"
          value={settings.edgeShift}
          min={-SHIFT_RANGE}
          max={SHIFT_RANGE}
          step={0.5}
          format={(v) => `${v > 0 ? '+' : ''}${v} px`}
          hint="Shrink to drop a halo, grow to keep more."
          onChange={(edgeShift) => setSettings({ edgeShift })}
        />
        <Slider
          label="Feather"
          value={settings.feather}
          min={0}
          max={FEATHER_MAX}
          step={0.5}
          format={(v) => (v === 0 ? 'Off' : `${v} px`)}
          onChange={(feather) => setSettings({ feather })}
        />
      </Section>

      <Section title="Quality">
        <Toggle
          label="Fix colour fringes"
          hint="Removes the old background’s colour from edges and hair."
          checked={settings.decontaminate}
          onChange={(decontaminate) => setSettings({ decontaminate })}
        />
        <Toggle
          label="HD edges"
          hint="Re-checks fine detail in large photos. Takes a little longer."
          checked={hdEdges}
          onChange={setHdEdges}
        />
        <div className={styles.modelRow}>
          <Sparkles size={15} aria-hidden="true" />
          <span>
            Model: <strong>{activeModel ? getModel(activeModel.tier).label : '—'}</strong>
          </span>
          <Button size="small" variant="outline" onClick={() => openDialog('models')}>
            Change
          </Button>
        </div>
      </Section>
    </>
  );
}
