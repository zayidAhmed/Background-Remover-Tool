/**
 * Drop shadow, ground (contact) shadow and sticker outline.
 */
import { useAppStore } from '../../app/store';
import { Section, Slider, Toggle } from '../../ui/controls';
import styles from './panels.module.css';

const pct = (v: number): string => `${Math.round(v * 100)}%`;

function ColorInput({
  label,
  value,
  onChange,
}: {
  label: string;
  value: string;
  onChange: (v: string) => void;
}) {
  return (
    <label className={styles.colorField}>
      <input
        type="color"
        value={value}
        aria-label={label}
        onChange={(e) => onChange(e.currentTarget.value)}
      />
      <span>{label}</span>
    </label>
  );
}

export function EffectsPanel() {
  const style = useAppStore((s) => s.style);
  const setStyle = useAppStore((s) => s.setStyle);
  const { dropShadow: drop, groundShadow: ground, outline } = style;

  return (
    <>
      <Section title="Drop shadow">
        <Toggle
          label="Drop shadow"
          checked={drop.enabled}
          onChange={(enabled) => setStyle({ dropShadow: { ...drop, enabled } })}
        />
        {drop.enabled ? (
          <>
            <Slider
              label="Direction"
              value={drop.angleDeg}
              min={0}
              max={360}
              step={5}
              format={(v) => `${v}°`}
              onChange={(angleDeg) => setStyle({ dropShadow: { ...drop, angleDeg } })}
            />
            <Slider
              label="Distance"
              value={drop.distance}
              min={0}
              max={0.15}
              step={0.002}
              format={pct}
              onChange={(distance) => setStyle({ dropShadow: { ...drop, distance } })}
            />
            <Slider
              label="Softness"
              value={drop.blur}
              min={0}
              max={0.15}
              step={0.002}
              format={pct}
              onChange={(blur) => setStyle({ dropShadow: { ...drop, blur } })}
            />
            <Slider
              label="Opacity"
              value={drop.opacity}
              min={0}
              max={1}
              format={pct}
              onChange={(opacity) => setStyle({ dropShadow: { ...drop, opacity } })}
            />
            <ColorInput
              label="Shadow colour"
              value={drop.color}
              onChange={(color) => setStyle({ dropShadow: { ...drop, color } })}
            />
          </>
        ) : null}
      </Section>

      <Section title="Ground shadow">
        <Toggle
          label="Contact shadow"
          hint="A soft shadow under the subject, for product shots."
          checked={ground.enabled}
          onChange={(enabled) => setStyle({ groundShadow: { ...ground, enabled } })}
        />
        {ground.enabled ? (
          <>
            <Slider
              label="Width"
              value={ground.width}
              min={0.2}
              max={1.6}
              format={pct}
              onChange={(width) => setStyle({ groundShadow: { ...ground, width } })}
            />
            <Slider
              label="Height"
              value={ground.height}
              min={0.02}
              max={0.4}
              step={0.005}
              format={pct}
              onChange={(height) => setStyle({ groundShadow: { ...ground, height } })}
            />
            <Slider
              label="Softness"
              value={ground.blur}
              min={0}
              max={0.15}
              step={0.002}
              format={pct}
              onChange={(blur) => setStyle({ groundShadow: { ...ground, blur } })}
            />
            <Slider
              label="Opacity"
              value={ground.opacity}
              min={0}
              max={1}
              format={pct}
              onChange={(opacity) => setStyle({ groundShadow: { ...ground, opacity } })}
            />
            <Slider
              label="Offset"
              value={ground.offsetY}
              min={-0.1}
              max={0.1}
              step={0.002}
              format={pct}
              onChange={(offsetY) => setStyle({ groundShadow: { ...ground, offsetY } })}
            />
          </>
        ) : null}
      </Section>

      <Section title="Outline">
        <Toggle
          label="Sticker outline"
          checked={outline.enabled}
          onChange={(enabled) => setStyle({ outline: { ...outline, enabled } })}
        />
        {outline.enabled ? (
          <>
            <Slider
              label="Width"
              value={outline.widthPx}
              min={2}
              max={120}
              step={1}
              format={(v) => `${v} px`}
              onChange={(widthPx) => setStyle({ outline: { ...outline, widthPx } })}
            />
            <ColorInput
              label="Outline colour"
              value={outline.color}
              onChange={(color) => setStyle({ outline: { ...outline, color } })}
            />
          </>
        ) : null}
      </Section>
    </>
  );
}
