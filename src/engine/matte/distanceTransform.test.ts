import { describe, expect, it } from 'vitest';
import { distanceTransform } from './distanceTransform';

function bruteForce(mask: Uint8Array, w: number, h: number): Float32Array {
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let best = Infinity;
      for (let yy = 0; yy < h; yy++) {
        for (let xx = 0; xx < w; xx++) {
          if (mask[yy * w + xx]) best = Math.min(best, Math.hypot(xx - x, yy - y));
        }
      }
      out[y * w + x] = best;
    }
  }
  return out;
}

describe('distanceTransform (exact Euclidean)', () => {
  it('is zero on feature pixels', () => {
    const mask = Uint8Array.from([0, 1, 0, 0]);
    const d = distanceTransform(mask, 2, 2);
    expect(d[1]).toBe(0);
  });

  it('matches brute force on a random sparse mask', () => {
    const w = 13;
    const h = 9;
    const mask = Uint8Array.from({ length: w * h }, (_, i) => ((i * 7919) % 17 === 0 ? 1 : 0));
    const expected = bruteForce(mask, w, h);
    const actual = distanceTransform(mask, w, h);
    for (let i = 0; i < expected.length; i++)
      expect(actual[i]).toBeCloseTo(expected[i] as number, 4);
  });

  it('returns Infinity everywhere when there are no feature pixels', () => {
    const d = distanceTransform(new Uint8Array(6), 3, 2);
    for (const v of d) expect(v).toBe(Infinity);
  });

  it('rejects a mask of the wrong length', () => {
    expect(() => distanceTransform(new Uint8Array(3), 2, 2)).toThrow(RangeError);
  });
});
