import { describe, expect, it } from 'vitest';
import { createMatte } from '../types';
import type { Matte } from '../types';
import { distanceTransform } from '../matte/distanceTransform';
import { dropShadowGeometry, groundShadowEllipse, outlineMatte } from './effects';
import type { DropShadowParams, GroundShadowParams } from './effects';
import type { CanvasPlan } from './layout';

function matteFrom(width: number, height: number, fill: (x: number, y: number) => number): Matte {
  const m = createMatte(width, height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) m.data[y * width + x] = fill(x, y);
  }
  return m;
}

/** Reference implementation over the full frame (no region optimisation). */
function referenceOutline(alpha: Matte, widthPx: number): Float32Array {
  const mask = new Uint8Array(alpha.data.length);
  for (let i = 0; i < mask.length; i++) mask[i] = (alpha.data[i] as number) >= 0.5 ? 1 : 0;
  const dist = distanceTransform(mask, alpha.width, alpha.height);
  const out = new Float32Array(mask.length);
  for (let i = 0; i < out.length; i++) {
    const ring = Math.min(1, Math.max(0, widthPx + 1 - (dist[i] as number)));
    out[i] = Math.max(ring, alpha.data[i] as number);
  }
  return out;
}

describe('outlineMatte', () => {
  it('returns all zeros for a non-positive width', () => {
    const alpha = matteFrom(6, 6, (x) => (x < 3 ? 1 : 0));
    for (const w of [0, -2, Number.NaN]) {
      const out = outlineMatte(alpha, w);
      expect(out.width).toBe(6);
      expect(out.height).toBe(6);
      expect(Array.from(out.data).every((v) => v === 0)).toBe(true);
    }
  });

  it('is fully opaque within widthPx of the solid subject and zero beyond the 1px edge', () => {
    const alpha = matteFrom(12, 1, (x) => (x <= 3 ? 1 : 0));
    const out = outlineMatte(alpha, 3);
    expect(Array.from(out.data)).toEqual([1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0]);
  });

  it('anti-aliases the outer edge for fractional widths', () => {
    const alpha = matteFrom(12, 1, (x) => (x <= 3 ? 1 : 0));
    const out = outlineMatte(alpha, 2.5);
    expect(out.data[5]).toBe(1); // distance 2
    expect(out.data[6]).toBeCloseTo(0.5, 6); // distance 3
    expect(out.data[7]).toBe(0); // distance 4
  });

  it('uses Euclidean distances so the outline is round', () => {
    const alpha = matteFrom(11, 11, (x, y) => (x === 5 && y === 5 ? 1 : 0));
    const out = outlineMatte(alpha, 2);
    const at = (x: number, y: number): number => out.data[y * 11 + x] as number;
    expect(at(7, 5)).toBe(1); // distance 2
    expect(at(7, 6)).toBeCloseTo(3 - Math.sqrt(5), 5); // distance √5
    expect(at(7, 7)).toBeCloseTo(3 - Math.sqrt(8), 5); // distance √8
    expect(at(8, 5)).toBe(0); // distance 3
    expect(at(0, 0)).toBe(0);
  });

  it('only treats alpha >= 0.5 as solid subject', () => {
    const alpha = matteFrom(9, 1, (x) => (x === 4 ? 0.49 : 0));
    const out = outlineMatte(alpha, 2);
    expect(out.data[3]).toBe(0);
    expect(out.data[4]).toBeCloseTo(0.49, 6);
  });

  it('combines with the subject alpha via max', () => {
    const alpha = matteFrom(20, 1, (x) => (x <= 3 ? 1 : x === 5 ? 0.2 : x === 15 ? 0.3 : 0));
    const out = outlineMatte(alpha, 2);
    expect(out.data[5]).toBe(1); // ring wins over 0.2
    expect(out.data[15]).toBeCloseTo(0.3, 6); // far from the ring, alpha wins
  });

  it('matches the full-frame reference on an irregular shape', () => {
    const w = 37;
    const h = 29;
    const alpha = matteFrom(w, h, (x, y) => {
      const blob = Math.hypot(x - 15, y - 12) < 6 || (x > 20 && x < 24 && y > 4 && y < 20);
      if (blob) return 1;
      return ((x * 31 + y * 17) % 23) / 60; // faint haze < 0.4 everywhere else
    });
    for (const width of [1, 2.25, 4, 7.5]) {
      const expected = referenceOutline(alpha, width);
      const actual = outlineMatte(alpha, width);
      for (let i = 0; i < expected.length; i++) {
        expect(actual.data[i]).toBeCloseTo(expected[i] as number, 5);
      }
    }
  });

  it('clips the outline at the image border', () => {
    const alpha = matteFrom(5, 5, (x, y) => (x === 0 && y === 0 ? 1 : 0));
    const out = outlineMatte(alpha, 10);
    expect(Array.from(out.data).every((v) => v === 1)).toBe(true);
  });

  it('returns a copy of the alpha when there is no solid subject', () => {
    const alpha = matteFrom(4, 4, () => 0.25);
    const out = outlineMatte(alpha, 3);
    expect(Array.from(out.data)).toEqual(Array.from(alpha.data));
    expect(out.data).not.toBe(alpha.data);
  });

  it('does not mutate the input', () => {
    const alpha = matteFrom(10, 10, (x, y) => (x > 3 && x < 6 && y > 3 && y < 6 ? 1 : 0));
    const snapshot = Float32Array.from(alpha.data);
    outlineMatte(alpha, 2);
    expect(alpha.data).toEqual(snapshot);
  });
});

describe('dropShadowGeometry', () => {
  const subject = { x: 10, y: 20, width: 200, height: 100 };
  const base: DropShadowParams = {
    angleDeg: 0,
    distance: 0.05,
    blur: 0.1,
    opacity: 0.5,
    color: '#000',
  };

  it.each([
    [0, 20, 0],
    [90, 0, 20],
    [180, -20, 0],
    [270, 0, -20],
  ])('angle %i° offsets by (%d, %d) canvas px', (angleDeg, dx, dy) => {
    // Long side 200 source px × scale 2 = 400 canvas px; distance 0.05 → 20 px.
    const g = dropShadowGeometry({ ...base, angleDeg }, subject, 2);
    expect(g.dx).toBeCloseTo(dx, 9);
    expect(g.dy).toBeCloseTo(dy, 9);
    expect(g.blurPx).toBeCloseTo(40, 9);
  });

  it('uses the subject long side even when it is the height', () => {
    const g = dropShadowGeometry(
      { ...base, angleDeg: 90 },
      { x: 0, y: 0, width: 50, height: 300 },
      1,
    );
    expect(g.dy).toBeCloseTo(15, 9);
    expect(g.blurPx).toBeCloseTo(30, 9);
  });

  it('never returns a negative blur', () => {
    expect(dropShadowGeometry({ ...base, blur: -1 }, subject, 1).blurPx).toBe(0);
  });
});

describe('groundShadowEllipse', () => {
  it('sits under the subject in canvas coordinates', () => {
    const subject = { x: 100, y: 50, width: 200, height: 300 };
    const plan: CanvasPlan = { width: 400, height: 400, drawX: 10, drawY: 20, scale: 0.5 };
    const params: GroundShadowParams = {
      width: 0.8,
      height: 0.1,
      blur: 0.05,
      opacity: 0.4,
      offsetY: 0.02,
    };
    const e = groundShadowEllipse(params, subject, plan);
    expect(e.cx).toBeCloseTo(110, 9);
    expect(e.cy).toBeCloseTo(198, 9);
    expect(e.rx).toBeCloseTo(40, 9);
    expect(e.ry).toBeCloseTo(5, 9);
    expect(e.blurPx).toBeCloseTo(5, 9);
  });

  it('clamps negative sizes and blur to zero', () => {
    const subject = { x: 0, y: 0, width: 100, height: 100 };
    const plan: CanvasPlan = { width: 100, height: 100, drawX: 0, drawY: 0, scale: 1 };
    const e = groundShadowEllipse(
      { width: -1, height: -1, blur: -1, opacity: 1, offsetY: 0 },
      subject,
      plan,
    );
    expect(e.rx).toBe(0);
    expect(e.ry).toBe(0);
    expect(e.blurPx).toBe(0);
    expect(e.cy).toBe(100);
  });
});
