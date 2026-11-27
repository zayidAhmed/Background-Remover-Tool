import { describe, expect, it } from 'vitest';
import { createMatte } from '../types';
import type { Matte, Rect } from '../types';
import { CANVAS_PRESETS, planCanvas, subjectBounds } from './layout';
import type { CanvasPlan, CanvasPreset, PlanInput } from './layout';

function matteWith(
  width: number,
  height: number,
  pixels: ReadonlyArray<[number, number, number]>,
): Matte {
  const matte = createMatte(width, height);
  for (const [x, y, v] of pixels) matte.data[y * width + x] = v;
  return matte;
}

function preset(id: string): CanvasPreset {
  const found = CANVAS_PRESETS.find((p) => p.id === id);
  if (!found) throw new Error(`missing preset ${id}`);
  return found;
}

function plan(overrides: Partial<PlanInput> & Pick<PlanInput, 'preset'>): CanvasPlan {
  return planCanvas({
    imageWidth: 1000,
    imageHeight: 800,
    bounds: null,
    autoCrop: false,
    padding: 0,
    ...overrides,
  });
}

function expectIntegerPlan(p: CanvasPlan): void {
  expect(Number.isInteger(p.width)).toBe(true);
  expect(Number.isInteger(p.height)).toBe(true);
  expect(Number.isInteger(p.drawX)).toBe(true);
  expect(Number.isInteger(p.drawY)).toBe(true);
  expect(p.width).toBeGreaterThanOrEqual(1);
  expect(p.height).toBeGreaterThanOrEqual(1);
  expect(p.scale).toBeGreaterThan(0);
}

/** Subject rectangle in canvas coordinates after applying the plan. */
function placed(p: CanvasPlan, r: Rect): { x0: number; y0: number; x1: number; y1: number } {
  return {
    x0: p.drawX + r.x * p.scale,
    y0: p.drawY + r.y * p.scale,
    x1: p.drawX + (r.x + r.width) * p.scale,
    y1: p.drawY + (r.y + r.height) * p.scale,
  };
}

describe('subjectBounds', () => {
  it('returns null for a fully transparent matte', () => {
    expect(subjectBounds(createMatte(8, 6))).toBeNull();
  });

  it('finds a single pixel', () => {
    expect(subjectBounds(matteWith(8, 6, [[3, 2, 1]]))).toEqual({
      x: 3,
      y: 2,
      width: 1,
      height: 1,
    });
  });

  it('returns the tight box around scattered pixels', () => {
    const m = matteWith(10, 10, [
      [2, 7, 0.5],
      [6, 1, 0.9],
      [4, 4, 1],
    ]);
    expect(subjectBounds(m)).toEqual({ x: 2, y: 1, width: 5, height: 7 });
  });

  it('covers the whole image when every pixel is opaque', () => {
    expect(subjectBounds(createMatte(5, 3, 1))).toEqual({ x: 0, y: 0, width: 5, height: 3 });
  });

  it('ignores pixels at or below the default 0.04 threshold', () => {
    expect(subjectBounds(matteWith(4, 4, [[1, 1, 0.04]]))).toBeNull();
    expect(subjectBounds(matteWith(4, 4, [[1, 1, 0.05]]))).toEqual({
      x: 1,
      y: 1,
      width: 1,
      height: 1,
    });
  });

  it('honours a custom threshold', () => {
    const m = matteWith(6, 6, [
      [0, 0, 0.4],
      [5, 5, 0.6],
    ]);
    expect(subjectBounds(m, 0.5)).toEqual({ x: 5, y: 5, width: 1, height: 1 });
    expect(subjectBounds(m, 0.1)).toEqual({ x: 0, y: 0, width: 6, height: 6 });
  });

  it('handles pixels on the last row and column', () => {
    expect(subjectBounds(matteWith(7, 5, [[6, 4, 1]]))).toEqual({
      x: 6,
      y: 4,
      width: 1,
      height: 1,
    });
  });
});

describe('CANVAS_PRESETS', () => {
  it('has unique ids', () => {
    const ids = CANVAS_PRESETS.map((p) => p.id);
    expect(new Set(ids).size).toBe(ids.length);
  });

  it('contains the required presets with the right geometry', () => {
    expect(preset('original').kind).toBe('original');
    expect(preset('square')).toMatchObject({ kind: 'aspect', aspect: 1 });
    expect(preset('portrait')).toMatchObject({ kind: 'aspect', aspect: 4 / 5 });
    expect(preset('landscape')).toMatchObject({ kind: 'aspect', aspect: 16 / 9 });
    expect(preset('story')).toMatchObject({ kind: 'aspect', aspect: 9 / 16 });
    expect(preset('marketplace')).toMatchObject({
      kind: 'fixed',
      width: 2000,
      height: 2000,
      subjectFill: 0.85,
      suggestedBackground: 'white',
    });
    expect(preset('shopify')).toMatchObject({
      kind: 'fixed',
      width: 2048,
      height: 2048,
      subjectFill: 0.85,
    });
  });

  it('contains no passport or ID-photo formats', () => {
    for (const p of CANVAS_PRESETS) {
      expect(`${p.id} ${p.label}`.toLowerCase()).not.toMatch(/passport|visa|id photo/);
    }
  });

  it('declares the fields each kind needs', () => {
    for (const p of CANVAS_PRESETS) {
      if (p.kind === 'aspect') expect(p.aspect).toBeGreaterThan(0);
      if (p.kind === 'fixed') {
        expect(Number.isInteger(p.width)).toBe(true);
        expect(Number.isInteger(p.height)).toBe(true);
      }
    }
  });
});

describe('planCanvas: original', () => {
  const bounds: Rect = { x: 100, y: 50, width: 200, height: 100 };

  it('is the identity plan without auto-crop', () => {
    expect(plan({ preset: preset('original'), bounds })).toEqual({
      width: 1000,
      height: 800,
      drawX: 0,
      drawY: 0,
      scale: 1,
    });
  });

  it('is the identity plan when auto-crop has no bounds', () => {
    expect(plan({ preset: preset('original'), autoCrop: true, bounds: null })).toEqual({
      width: 1000,
      height: 800,
      drawX: 0,
      drawY: 0,
      scale: 1,
    });
  });

  it('crops exactly to the bounds with zero padding', () => {
    expect(plan({ preset: preset('original'), autoCrop: true, bounds })).toEqual({
      width: 200,
      height: 100,
      drawX: -100,
      drawY: -50,
      scale: 1,
    });
  });

  it('adds padding as a share of the subject long side on each side', () => {
    // pad = 0.1 * 200 = 20 px on every side.
    expect(plan({ preset: preset('original'), autoCrop: true, bounds, padding: 0.1 })).toEqual({
      width: 240,
      height: 140,
      drawX: -80,
      drawY: -30,
      scale: 1,
    });
  });

  it('clamps the padded crop to the image', () => {
    const p = planCanvas({
      imageWidth: 120,
      imageHeight: 120,
      bounds: { x: 0, y: 10, width: 100, height: 100 },
      preset: preset('original'),
      autoCrop: true,
      padding: 0.5,
    });
    expect(p).toEqual({ width: 120, height: 120, drawX: 0, drawY: 0, scale: 1 });
  });

  it('clamps padding above 0.5 and below 0', () => {
    const high = plan({ preset: preset('original'), autoCrop: true, bounds, padding: 5 });
    const half = plan({ preset: preset('original'), autoCrop: true, bounds, padding: 0.5 });
    expect(high).toEqual(half);
    const negative = plan({ preset: preset('original'), autoCrop: true, bounds, padding: -1 });
    expect(negative).toEqual(plan({ preset: preset('original'), autoCrop: true, bounds }));
  });

  it('treats a NaN padding as zero', () => {
    const p = plan({ preset: preset('original'), autoCrop: true, bounds, padding: Number.NaN });
    expect(p).toEqual(plan({ preset: preset('original'), autoCrop: true, bounds }));
  });

  it('clips bounds that extend outside the image', () => {
    const p = plan({
      preset: preset('original'),
      autoCrop: true,
      bounds: { x: 900, y: 700, width: 300, height: 300 },
    });
    expect(p).toEqual({ width: 100, height: 100, drawX: -900, drawY: -700, scale: 1 });
  });

  it('treats bounds that lie entirely outside the image as null', () => {
    const p = plan({
      preset: preset('original'),
      autoCrop: true,
      bounds: { x: 2000, y: 2000, width: 10, height: 10 },
    });
    expect(p).toEqual({ width: 1000, height: 800, drawX: 0, drawY: 0, scale: 1 });
  });
});

describe('planCanvas: aspect', () => {
  const bounds: Rect = { x: 100, y: 100, width: 200, height: 100 };

  it('builds the smallest square containing the bounds, subject centred', () => {
    const p = plan({ preset: preset('square'), autoCrop: true, bounds });
    expect(p).toEqual({ width: 200, height: 200, drawX: -100, drawY: -50, scale: 1 });
  });

  it('includes padding in the region before fitting the aspect', () => {
    // Region 240 x 140 → square 240 x 240.
    const p = plan({ preset: preset('square'), autoCrop: true, bounds, padding: 0.1 });
    expect(p.width).toBe(240);
    expect(p.height).toBe(240);
    const s = placed(p, bounds);
    expect((s.x0 + s.x1) / 2).toBeCloseTo(p.width / 2, 0);
    expect((s.y0 + s.y1) / 2).toBeCloseTo(p.height / 2, 0);
  });

  it('uses the whole image without auto-crop', () => {
    const p = planCanvas({
      imageWidth: 1000,
      imageHeight: 1000,
      bounds,
      preset: preset('landscape'),
      autoCrop: false,
      padding: 0.2,
    });
    expect(p).toEqual({ width: 1778, height: 1000, drawX: 389, drawY: 0, scale: 1 });
  });

  it('uses the whole image when bounds are null', () => {
    const p = planCanvas({
      imageWidth: 1000,
      imageHeight: 1000,
      bounds: null,
      preset: preset('story'),
      autoCrop: true,
      padding: 0,
    });
    expect(p).toEqual({ width: 1000, height: 1778, drawX: 0, drawY: 389, scale: 1 });
  });

  it('grows the height for a wide subject in portrait 4:5', () => {
    const p = plan({ preset: preset('portrait'), autoCrop: true, bounds });
    expect(p.width).toBe(200);
    expect(p.height).toBe(250);
    const s = placed(p, bounds);
    expect(s.x0).toBe(0);
    expect(s.x1).toBe(200);
    expect((s.y0 + s.y1) / 2).toBe(125);
  });

  it('grows the width for a tall subject in landscape 16:9', () => {
    const tall: Rect = { x: 400, y: 100, width: 100, height: 400 };
    const p = plan({ preset: preset('landscape'), autoCrop: true, bounds: tall });
    expect(p.height).toBe(400);
    expect(p.width).toBe(711);
    const s = placed(p, tall);
    expect(s.y0).toBe(0);
    expect(Math.abs((s.x0 + s.x1) / 2 - p.width / 2)).toBeLessThanOrEqual(0.5);
  });

  it('always contains the padded subject', () => {
    const odd: Rect = { x: 13, y: 7, width: 37, height: 91 };
    for (const id of ['square', 'portrait', 'landscape', 'story']) {
      const p = plan({ preset: preset(id), autoCrop: true, bounds: odd, padding: 0.13 });
      expectIntegerPlan(p);
      const s = placed(p, odd);
      expect(s.x0).toBeGreaterThanOrEqual(0);
      expect(s.y0).toBeGreaterThanOrEqual(0);
      expect(s.x1).toBeLessThanOrEqual(p.width);
      expect(s.y1).toBeLessThanOrEqual(p.height);
    }
  });

  it('keeps a 1x1 subject at least 1 pixel in each dimension', () => {
    for (const id of ['square', 'portrait', 'landscape', 'story']) {
      const p = plan({
        preset: preset(id),
        autoCrop: true,
        bounds: { x: 5, y: 5, width: 1, height: 1 },
      });
      expectIntegerPlan(p);
    }
  });

  it('throws when an aspect preset has no valid aspect', () => {
    const broken: CanvasPreset = { id: 'broken', label: 'Broken', kind: 'aspect' };
    expect(() => plan({ preset: broken })).toThrow(RangeError);
  });
});

describe('planCanvas: fixed', () => {
  const bounds: Rect = { x: 100, y: 100, width: 400, height: 200 };

  it('scales the subject so its larger relative dimension fills subjectFill, centred', () => {
    const p = planCanvas({
      imageWidth: 1000,
      imageHeight: 500,
      bounds,
      preset: preset('marketplace'),
      autoCrop: true,
      padding: 0,
    });
    expect(p.width).toBe(2000);
    expect(p.height).toBe(2000);
    expect(p.scale).toBeCloseTo(4.25, 10);
    expect(p.drawX).toBe(-275);
    expect(p.drawY).toBe(150);
    const s = placed(p, bounds);
    expect(s.x1 - s.x0).toBeCloseTo(1700, 6);
  });

  it('fits the whole image without auto-crop', () => {
    const p = planCanvas({
      imageWidth: 1000,
      imageHeight: 500,
      bounds,
      preset: preset('marketplace'),
      autoCrop: false,
      padding: 0,
    });
    expect(p).toEqual({ width: 2000, height: 2000, drawX: 150, drawY: 575, scale: 1.7 });
  });

  it('fits the whole image when bounds are null', () => {
    const p = planCanvas({
      imageWidth: 500,
      imageHeight: 1000,
      bounds: null,
      preset: preset('shopify'),
      autoCrop: true,
      padding: 0,
    });
    expect(p.width).toBe(2048);
    expect(p.height).toBe(2048);
    expect(p.scale).toBeCloseTo((0.85 * 2048) / 1000, 10);
    expectIntegerPlan(p);
  });

  it('fills the whole canvas when subjectFill is absent', () => {
    const custom: CanvasPreset = { id: 'c', label: 'C', kind: 'fixed', width: 300, height: 100 };
    const p = planCanvas({
      imageWidth: 100,
      imageHeight: 100,
      bounds: null,
      preset: custom,
      autoCrop: false,
      padding: 0,
    });
    expect(p).toEqual({ width: 300, height: 100, drawX: 100, drawY: 0, scale: 1 });
  });

  it('throws when a fixed preset lacks dimensions', () => {
    const broken: CanvasPreset = { id: 'broken', label: 'Broken', kind: 'fixed', width: 100 };
    expect(() => plan({ preset: broken })).toThrow(RangeError);
  });
});

describe('planCanvas: output limits and validation', () => {
  it('scales an oversized identity plan down to maxOutputPixels', () => {
    const p = planCanvas({
      imageWidth: 10_000,
      imageHeight: 10_000,
      bounds: null,
      preset: preset('original'),
      autoCrop: false,
      padding: 0,
    });
    expect(p.width * p.height).toBeLessThanOrEqual(50e6);
    expect(p.width).toBe(7071);
    // Scale follows the integer output size (7071 / 10000), not the ideal √½.
    expect(p.scale).toBeCloseTo(0.7071, 10);
    expectIntegerPlan(p);
  });

  it('honours a custom maxOutputPixels for fixed presets', () => {
    const p = planCanvas({
      imageWidth: 1000,
      imageHeight: 500,
      bounds: null,
      preset: preset('marketplace'),
      autoCrop: false,
      padding: 0,
      maxOutputPixels: 1e6,
    });
    expect(p).toEqual({ width: 1000, height: 1000, drawX: 75, drawY: 288, scale: 0.85 });
  });

  it('never goes below 1x1', () => {
    const p = planCanvas({
      imageWidth: 100,
      imageHeight: 1,
      bounds: null,
      preset: preset('original'),
      autoCrop: false,
      padding: 0,
      maxOutputPixels: 4,
    });
    expect(p.height).toBe(1);
    expect(p.width).toBeGreaterThanOrEqual(1);
    expect(p.width * p.height).toBeLessThanOrEqual(4);
  });

  it('never goes below 1x1 for a tall sliver either', () => {
    const p = planCanvas({
      imageWidth: 1,
      imageHeight: 100,
      bounds: null,
      preset: preset('original'),
      autoCrop: false,
      padding: 0,
      maxOutputPixels: 4,
    });
    expect(p).toEqual({ width: 1, height: 4, drawX: 0, drawY: 0, scale: 0.04 });
  });

  it('keeps every output integral across presets and options', () => {
    const bounds: Rect = { x: 17, y: 23, width: 333, height: 211 };
    for (const p of CANVAS_PRESETS) {
      for (const autoCrop of [true, false]) {
        for (const padding of [0, 0.07, 0.5]) {
          for (const maxOutputPixels of [50e6, 123_457]) {
            const result = planCanvas({
              imageWidth: 1013,
              imageHeight: 769,
              bounds,
              preset: p,
              autoCrop,
              padding,
              maxOutputPixels,
            });
            expectIntegerPlan(result);
            expect(result.width * result.height).toBeLessThanOrEqual(maxOutputPixels);
          }
        }
      }
    }
  });

  it('rejects invalid image dimensions', () => {
    expect(() => plan({ preset: preset('original'), imageWidth: 0 })).toThrow(RangeError);
    expect(() => plan({ preset: preset('original'), imageHeight: 1.5 })).toThrow(RangeError);
  });

  it('rejects a non-positive maxOutputPixels', () => {
    expect(() => plan({ preset: preset('original'), maxOutputPixels: 0 })).toThrow(RangeError);
  });

  it('rejects a preset of unknown kind (e.g. from stale persisted state)', () => {
    const unknown = { id: 'x', label: 'X', kind: 'banner' } as unknown as CanvasPreset;
    expect(() => plan({ preset: unknown })).toThrow(/Unknown canvas preset kind "banner"/);
  });
});
