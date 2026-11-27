/**
 * Background choice: transparent, solid colour, gradient, custom image or blurred original.
 */
import { useRef } from 'react';
import { ImagePlus, Pipette } from 'lucide-react';
import { setBackground, setBackgroundImage } from '../../app/controller';
import { useAppStore, type UiBackground } from '../../app/store';
import { Button, Section, Segmented, Slider } from '../../ui/controls';
import { IMAGE_ACCEPT } from '../dropzone/files';
import styles from './panels.module.css';

type Kind = UiBackground['type'];

const KINDS: ReadonlyArray<{ value: Kind; label: string }> = [
  { value: 'transparent', label: 'None' },
  { value: 'color', label: 'Colour' },
  { value: 'gradient', label: 'Gradient' },
  { value: 'image', label: 'Image' },
  { value: 'blur', label: 'Blur' },
];

export const SWATCHES: readonly string[] = [
  '#ffffff',
  '#f4efe6',
  '#e9e9ec',
  '#111114',
  '#ff6a2b',
  '#ffd166',
  '#9ad1b5',
  '#7ab8ff',
  '#c7b8ff',
  '#ff9fb2',
];

export const GRADIENTS: ReadonlyArray<{
  readonly name: string;
  readonly angleDeg: number;
  readonly stops: ReadonlyArray<{ offset: number; color: string }>;
}> = [
  {
    name: 'Ember',
    angleDeg: 135,
    stops: [
      { offset: 0, color: '#ffb36b' },
      { offset: 1, color: '#e2432a' },
    ],
  },
  {
    name: 'Studio grey',
    angleDeg: 90,
    stops: [
      { offset: 0, color: '#f5f5f7' },
      { offset: 1, color: '#c9c9ce' },
    ],
  },
  {
    name: 'Dusk',
    angleDeg: 160,
    stops: [
      { offset: 0, color: '#6a5cff' },
      { offset: 1, color: '#ff7eb3' },
    ],
  },
  {
    name: 'Mint',
    angleDeg: 120,
    stops: [
      { offset: 0, color: '#d6fff1' },
      { offset: 1, color: '#62c6a6' },
    ],
  },
  {
    name: 'Sky',
    angleDeg: 180,
    stops: [
      { offset: 0, color: '#bfe3ff' },
      { offset: 1, color: '#4d8dff' },
    ],
  },
  {
    name: 'Night',
    angleDeg: 180,
    stops: [
      { offset: 0, color: '#2b2d42' },
      { offset: 1, color: '#0b0c10' },
    ],
  },
];

function gradientCss(g: {
  angleDeg: number;
  stops: ReadonlyArray<{ offset: number; color: string }>;
}): string {
  // Canvas angle 0 = left→right; CSS 90deg = left→right.
  return `linear-gradient(${g.angleDeg + 90}deg, ${g.stops.map((s) => `${s.color} ${s.offset * 100}%`).join(', ')})`;
}

interface EyeDropperLike {
  open(): Promise<{ sRGBHex: string }>;
}

function eyeDropper(): EyeDropperLike | null {
  const Ctor = (window as unknown as { EyeDropper?: new () => EyeDropperLike }).EyeDropper;
  return Ctor ? new Ctor() : null;
}

export function BackgroundPanel() {
  const background = useAppStore((s) => s.style.background);
  const inputRef = useRef<HTMLInputElement>(null);
  const set = setBackground;

  const choose = (kind: Kind): void => {
    if (kind === background.type) return;
    if (kind === 'transparent') set({ type: 'transparent' });
    else if (kind === 'color') set({ type: 'color', color: '#ffffff' });
    else if (kind === 'gradient')
      set({ type: 'gradient', angleDeg: GRADIENTS[0]!.angleDeg, stops: GRADIENTS[0]!.stops });
    else if (kind === 'blur') set({ type: 'blur', amount: 0.02, dim: 0.1 });
    else inputRef.current?.click();
  };

  return (
    <Section title="Background">
      <Segmented
        label="Background type"
        value={background.type}
        options={KINDS}
        onChange={choose}
        block
      />
      <input
        ref={inputRef}
        type="file"
        accept={IMAGE_ACCEPT}
        className="visually-hidden"
        tabIndex={-1}
        aria-hidden="true"
        onChange={(e) => {
          const file = e.currentTarget.files?.[0];
          if (file) void setBackgroundImage(file);
          e.currentTarget.value = '';
        }}
      />

      {background.type === 'transparent' ? (
        <p className={styles.note}>Transparent. Export as PNG or WebP to keep it.</p>
      ) : null}

      {background.type === 'color' ? (
        <div className={styles.stack}>
          <div className={styles.swatches} role="group" aria-label="Colour">
            {SWATCHES.map((color) => (
              <button
                key={color}
                type="button"
                aria-pressed={background.color.toLowerCase() === color}
                aria-label={color}
                title={color}
                className={styles.swatch}
                style={{ background: color }}
                onClick={() => set({ type: 'color', color })}
              />
            ))}
          </div>
          <div className={styles.row}>
            <label className={styles.colorField}>
              <input
                type="color"
                value={background.color}
                onChange={(e) => set({ type: 'color', color: e.currentTarget.value })}
              />
              <span>{background.color.toUpperCase()}</span>
            </label>
            {eyeDropper() ? (
              <Button
                size="small"
                variant="outline"
                icon={<Pipette size={13} />}
                onClick={async () => {
                  try {
                    const result = await eyeDropper()?.open();
                    if (result) set({ type: 'color', color: result.sRGBHex });
                  } catch {
                    // The user cancelled the picker.
                  }
                }}
              >
                Pick from screen
              </Button>
            ) : null}
          </div>
        </div>
      ) : null}

      {background.type === 'gradient' ? (
        <div className={styles.stack}>
          <div className={styles.gradients} role="group" aria-label="Gradient">
            {GRADIENTS.map((g) => (
              <button
                key={g.name}
                type="button"
                aria-pressed={
                  g.stops[0]?.color === background.stops[0]?.color &&
                  g.stops[1]?.color === background.stops[1]?.color
                }
                aria-label={g.name}
                title={g.name}
                className={styles.gradient}
                style={{ background: gradientCss(g) }}
                onClick={() =>
                  set({ type: 'gradient', angleDeg: background.angleDeg, stops: g.stops })
                }
              />
            ))}
          </div>
          <Slider
            label="Angle"
            value={background.angleDeg}
            min={0}
            max={360}
            step={5}
            format={(v) => `${v}°`}
            onChange={(angleDeg) => set({ ...background, angleDeg })}
          />
        </div>
      ) : null}

      {background.type === 'image' ? (
        <div className={styles.stack}>
          <Segmented
            label="Image fit"
            value={background.fit}
            options={[
              { value: 'cover', label: 'Fill' },
              { value: 'contain', label: 'Fit' },
            ]}
            onChange={(fit) => set({ ...background, fit })}
            block
          />
          <Button
            size="small"
            variant="outline"
            icon={<ImagePlus size={13} />}
            onClick={() => inputRef.current?.click()}
          >
            Replace image
          </Button>
        </div>
      ) : null}

      {background.type === 'blur' ? (
        <div className={styles.stack}>
          <Slider
            label="Blur"
            value={background.amount}
            min={0.004}
            max={0.06}
            step={0.002}
            format={(v) => `${Math.round((v / 0.06) * 100)}%`}
            onChange={(amount) => set({ ...background, amount })}
          />
          <Slider
            label="Darken"
            value={background.dim}
            min={0}
            max={0.7}
            format={(v) => `${Math.round(v * 100)}%`}
            onChange={(dim) => set({ ...background, dim })}
          />
          <p className={styles.note}>
            Portrait mode: your original photo, softly blurred behind the subject.
          </p>
        </div>
      ) : null}
    </Section>
  );
}
