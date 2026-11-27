import { describe, expect, it } from 'vitest';
import { attachAlpha, cleanupMatte, refineMatte, upscaleMatte } from './pipeline';
import {
  createMatte,
  createRgba,
  DEFAULT_REFINE_SETTINGS,
  type Matte,
  type RefineSettings,
} from './types';
import type { BrushStroke } from './editing/brush';

function splitGuide(width: number, height: number) {
  const guide = createRgba(width, height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const o = (y * width + x) * 4;
      const left = x < width / 2;
      guide.data[o] = left ? 230 : 20;
      guide.data[o + 1] = left ? 120 : 40;
      guide.data[o + 2] = left ? 40 : 200;
      guide.data[o + 3] = 255;
    }
  }
  return guide;
}

function stepMatte(size: number): Matte {
  const matte = createMatte(size, size);
  for (let y = 0; y < size; y++) for (let x = 0; x < size / 2; x++) matte.data[y * size + x] = 1;
  return matte;
}

const settings = (overrides: Partial<RefineSettings> = {}): RefineSettings => ({
  ...DEFAULT_REFINE_SETTINGS,
  ...overrides,
});

describe('upscaleMatte', () => {
  it('produces a matte at the guide size with and without edge snapping', () => {
    const guide = splitGuide(48, 32);
    const snapped = upscaleMatte(guide, stepMatte(8), settings({ edgeSnap: 0.05 }));
    const plain = upscaleMatte(guide, stepMatte(8), settings({ edgeSnap: 0 }));
    for (const m of [snapped, plain]) {
      expect(m.width).toBe(48);
      expect(m.height).toBe(32);
    }
    const row = 16 * 48;
    expect(snapped.data[row + 2]).toBeGreaterThan(0.9);
    expect(snapped.data[row + 45]).toBeLessThan(0.1);
  });
});

describe('cleanupMatte', () => {
  it('scales pixel-based settings by the render scale', () => {
    const matte = createMatte(20, 20);
    matte.data[10 * 20 + 10] = 1;
    const grownFull = cleanupMatte(
      matte,
      settings({ speckArea: 0, edgeShift: 4, hazeLow: 0, hazeHigh: 1 }),
      1,
    );
    const grownTiny = cleanupMatte(
      matte,
      settings({ speckArea: 0, edgeShift: 4, hazeLow: 0, hazeHigh: 1 }),
      0.05,
    );
    const count = (m: Matte) => m.data.reduce((n, v) => n + (v > 0.5 ? 1 : 0), 0);
    expect(count(grownFull)).toBeGreaterThan(count(grownTiny));
    expect(count(grownTiny)).toBe(1);
  });

  it('removes haze below the low threshold', () => {
    const matte = createMatte(4, 4, 0.02);
    const out = cleanupMatte(matte, settings({ speckArea: 0 }), 1);
    for (const v of out.data) expect(v).toBe(0);
  });
});

describe('attachAlpha', () => {
  it('copies RGB and writes the rounded alpha', () => {
    const guide = splitGuide(2, 1);
    const alpha: Matte = { width: 2, height: 1, data: Float32Array.from([0.5, 1]) };
    const out = attachAlpha(guide, alpha);
    expect(Array.from(out.data)).toEqual([230, 120, 40, 128, 20, 40, 200, 255]);
  });
});

describe('refineMatte', () => {
  it('returns alpha and foreground at the guide size', () => {
    const guide = splitGuide(40, 30);
    const out = refineMatte({
      guide,
      baseMatte: stepMatte(8),
      settings: settings(),
      strokes: [],
      scale: 1,
    });
    expect(out.alpha.width).toBe(40);
    expect(out.foreground.width).toBe(40);
    for (let i = 0; i < out.alpha.data.length; i++) {
      expect(out.foreground.data[i * 4 + 3]).toBe(Math.round((out.alpha.data[i] as number) * 255));
    }
  });

  it('keeps the guide colours when decontamination is off', () => {
    const guide = splitGuide(16, 12);
    const out = refineMatte({
      guide,
      baseMatte: stepMatte(8),
      settings: settings({ decontaminate: false }),
      strokes: [],
      scale: 1,
    });
    for (let i = 0; i < 16 * 12; i++) {
      expect(out.foreground.data[i * 4]).toBe(guide.data[i * 4]);
    }
  });

  it('applies restore strokes on top of the cleaned matte', () => {
    const guide = splitGuide(32, 32);
    const stroke: BrushStroke = {
      id: 's1',
      mode: 'restore',
      points: [{ x: 0.8, y: 0.5 }],
      radius: 0.1,
      hardness: 1,
      strength: 1,
      edgeAware: false,
    };
    const base = refineMatte({
      guide,
      baseMatte: stepMatte(8),
      settings: settings(),
      strokes: [],
      scale: 1,
    });
    const edited = refineMatte({
      guide,
      baseMatte: stepMatte(8),
      settings: settings(),
      strokes: [stroke],
      scale: 1,
    });
    const centre = 16 * 32 + Math.round(0.8 * 32);
    expect(base.alpha.data[centre]).toBeLessThan(0.1);
    expect(edited.alpha.data[centre]).toBeGreaterThan(0.9);
  });
});
