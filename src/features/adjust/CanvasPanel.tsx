/**
 * Output canvas: presets (aspect ratios, marketplace sizes), auto-crop and padding.
 */
import { setBackground } from '../../app/controller';
import { selectActiveJob, useAppStore } from '../../app/store';
import { CANVAS_PRESETS, type CanvasPreset } from '../../engine/compose/layout';
import { Section, Slider, Toggle } from '../../ui/controls';
import { outputSize, presetById } from '../editor/preview';
import { formatDimensions } from '../studio/format';
import styles from './panels.module.css';

function PresetShape({ preset }: { readonly preset: CanvasPreset }) {
  const aspect =
    preset.kind === 'fixed' ? (preset.width ?? 1) / (preset.height ?? 1) : (preset.aspect ?? 4 / 3);
  const w = aspect >= 1 ? 22 : 22 * aspect;
  const h = aspect >= 1 ? 22 / aspect : 22;
  return (
    <span className={styles.presetShape} aria-hidden="true">
      <span style={{ width: w, height: h }} data-original={preset.kind === 'original'} />
    </span>
  );
}

export function CanvasPanel() {
  const layout = useAppStore((s) => s.layout);
  const setLayout = useAppStore((s) => s.setLayout);
  const background = useAppStore((s) => s.style.background);
  const render = useAppStore((s) => s.render);
  const info = useAppStore(selectActiveJob)?.info;
  const preset = presetById(layout.presetId);
  const size = render && info ? outputSize(render, layout, info) : null;

  const choose = (next: CanvasPreset): void => {
    setLayout({ presetId: next.id, ...(next.kind !== 'original' ? { autoCrop: true } : {}) });
    if (next.suggestedBackground === 'white' && background.type === 'transparent') {
      setBackground({ type: 'color', color: '#ffffff' });
    }
  };

  return (
    <Section title="Canvas">
      <div className={styles.presets} role="group" aria-label="Canvas size">
        {CANVAS_PRESETS.map((p) => (
          <button
            key={p.id}
            type="button"
            aria-pressed={p.id === preset.id}
            className={styles.preset}
            onClick={() => choose(p)}
          >
            <PresetShape preset={p} />
            <span>{p.label}</span>
          </button>
        ))}
      </div>
      <Toggle
        label="Crop to subject"
        hint="Trims empty space around the subject."
        checked={layout.autoCrop}
        onChange={(autoCrop) => setLayout({ autoCrop })}
      />
      <Slider
        label="Padding"
        value={layout.padding}
        min={0}
        max={0.4}
        step={0.01}
        disabled={!layout.autoCrop || preset.kind === 'fixed'}
        format={(v) => `${Math.round(v * 100)}%`}
        hint={
          preset.kind === 'fixed'
            ? 'Marketplace sizes keep the subject at about 85% of the frame.'
            : undefined
        }
        onChange={(padding) => setLayout({ padding })}
      />
      {size ? (
        <p className={styles.outputSize}>
          Output <strong>{formatDimensions(size.width, size.height)} px</strong>
        </p>
      ) : null}
    </Section>
  );
}
