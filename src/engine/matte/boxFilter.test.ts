import { describe, expect, it } from 'vitest';
import { boxFilter } from './boxFilter';

function bruteForceBox(src: Float32Array, w: number, h: number, r: number): Float32Array {
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let sum = 0;
      let count = 0;
      for (let dy = -r; dy <= r; dy++) {
        for (let dx = -r; dx <= r; dx++) {
          const yy = y + dy;
          const xx = x + dx;
          if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
          sum += src[yy * w + xx] as number;
          count++;
        }
      }
      out[y * w + x] = sum / count;
    }
  }
  return out;
}

describe('boxFilter', () => {
  it('returns a copy when radius is 0', () => {
    const src = Float32Array.from([1, 2, 3, 4]);
    const out = boxFilter(src, 2, 2, 0);
    expect(Array.from(out)).toEqual([1, 2, 3, 4]);
    expect(out).not.toBe(src);
  });

  it('matches a brute-force mean with edge-normalised windows', () => {
    const w = 7;
    const h = 5;
    const src = Float32Array.from({ length: w * h }, (_, i) => Math.sin(i * 1.7) * 10);
    for (const r of [1, 2, 4, 9]) {
      const expected = bruteForceBox(src, w, h, r);
      const actual = boxFilter(src, w, h, r);
      for (let i = 0; i < expected.length; i++) {
        expect(actual[i]).toBeCloseTo(expected[i] as number, 4);
      }
    }
  });

  it('preserves a constant field exactly', () => {
    const src = new Float32Array(30 * 20).fill(0.75);
    const out = boxFilter(src, 30, 20, 6);
    for (const v of out) expect(v).toBeCloseTo(0.75, 6);
  });

  it('does not mutate its input', () => {
    const src = Float32Array.from([0, 1, 0, 1, 0, 1]);
    const before = Array.from(src);
    boxFilter(src, 3, 2, 1);
    expect(Array.from(src)).toEqual(before);
  });

  it('rejects mismatched buffer sizes and negative radii', () => {
    expect(() => boxFilter(new Float32Array(5), 2, 2, 1)).toThrow(RangeError);
    expect(() => boxFilter(new Float32Array(4), 2, 2, -1)).toThrow(RangeError);
  });
});
