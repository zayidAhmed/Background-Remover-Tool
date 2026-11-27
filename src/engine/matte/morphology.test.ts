import { describe, expect, it } from 'vitest';
import type { Matte } from '../types';
import { boxRadiiForGaussian, dilate, erode, featherMatte, shiftEdge } from './morphology';

/** Deterministic PRNG (mulberry32) so failures are reproducible. */
function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randomMatte(width: number, height: number, seed: number): Matte {
  const next = rng(seed);
  return { width, height, data: Float32Array.from({ length: width * height }, () => next()) };
}

function bruteForceDisk(matte: Matte, r: number, takeMax: boolean): Float32Array {
  const { width: w, height: h, data } = matte;
  const out = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      let best = takeMax ? -Infinity : Infinity;
      for (let dy = -r; dy <= r; dy++) {
        for (let dx = -r; dx <= r; dx++) {
          const yy = y + dy;
          const xx = x + dx;
          if (dx * dx + dy * dy > r * r || yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
          const v = data[yy * w + xx] as number;
          best = takeMax ? Math.max(best, v) : Math.min(best, v);
        }
      }
      out[y * w + x] = best;
    }
  }
  return out;
}

function singlePixel(size: number, value: number, background: number): Matte {
  const data = new Float32Array(size * size).fill(background);
  const c = Math.floor(size / 2);
  data[c * size + c] = value;
  return { width: size, height: size, data };
}

function countWhere(data: Float32Array, predicate: (v: number) => boolean): number {
  let count = 0;
  for (const v of data) if (predicate(v)) count++;
  return count;
}

function sum(data: Float32Array): number {
  let total = 0;
  for (const v of data) total += v;
  return total;
}

describe('dilate / erode', () => {
  it('match a brute-force disk max/min on random 15x11 images for radii 1..4', () => {
    for (let r = 1; r <= 4; r++) {
      const matte = randomMatte(15, 11, 1000 + r);
      expect(Array.from(dilate(matte, r).data)).toEqual(Array.from(bruteForceDisk(matte, r, true)));
      expect(Array.from(erode(matte, r).data)).toEqual(Array.from(bruteForceDisk(matte, r, false)));
    }
  });

  it('match brute force when the disk is larger than the image', () => {
    const matte = randomMatte(15, 11, 77);
    for (const r of [9, 14, 40]) {
      expect(Array.from(dilate(matte, r).data)).toEqual(Array.from(bruteForceDisk(matte, r, true)));
      expect(Array.from(erode(matte, r).data)).toEqual(Array.from(bruteForceDisk(matte, r, false)));
    }
  });

  it('match brute force on single-row and single-column images', () => {
    for (const [w, h] of [
      [1, 9],
      [9, 1],
      [1, 1],
    ] as const) {
      const matte = randomMatte(w, h, w * 31 + h);
      for (const r of [1, 3]) {
        expect(Array.from(dilate(matte, r).data)).toEqual(
          Array.from(bruteForceDisk(matte, r, true)),
        );
        expect(Array.from(erode(matte, r).data)).toEqual(
          Array.from(bruteForceDisk(matte, r, false)),
        );
      }
    }
  });

  it('dilates one bright pixel into a radius-3 disk of exactly 29 pixels', () => {
    const out = dilate(singlePixel(15, 1, 0), 3);
    expect(countWhere(out.data, (v) => v === 1)).toBe(29);
    expect(countWhere(out.data, (v) => v === 0)).toBe(15 * 15 - 29);
  });

  it('erodes one dark pixel into a radius-3 hole of exactly 29 pixels', () => {
    const out = erode(singlePixel(15, 0, 1), 3);
    expect(countWhere(out.data, (v) => v === 0)).toBe(29);
  });

  it('erode(dilate(point)) recovers the original point (closing)', () => {
    const point = singlePixel(15, 1, 0);
    const closed = erode(dilate(point, 3), 3);
    expect(Array.from(closed.data)).toEqual(Array.from(point.data));
  });

  it('returns a copy for radius <= 0 and truncates fractional radii', () => {
    const matte = randomMatte(6, 5, 3);
    for (const op of [dilate, erode]) {
      const zero = op(matte, 0);
      expect(zero.data).not.toBe(matte.data);
      expect(Array.from(zero.data)).toEqual(Array.from(matte.data));
      expect(Array.from(op(matte, -2).data)).toEqual(Array.from(matte.data));
      expect(Array.from(op(matte, 2.7).data)).toEqual(Array.from(op(matte, 2).data));
    }
  });

  it('preserve a constant field and leave the input unmodified', () => {
    const matte: Matte = { width: 8, height: 6, data: new Float32Array(48).fill(0.4) };
    const before = Array.from(matte.data);
    for (const v of dilate(matte, 3).data) expect(v).toBeCloseTo(0.4, 7);
    for (const v of erode(matte, 3).data) expect(v).toBeCloseTo(0.4, 7);
    expect(Array.from(matte.data)).toEqual(before);
  });

  it('reject non-finite radii and malformed mattes', () => {
    const matte = randomMatte(4, 4, 9);
    expect(() => dilate(matte, Number.NaN)).toThrow(RangeError);
    expect(() => erode(matte, Infinity)).toThrow(RangeError);
    const malformed: Matte = { width: 3, height: 3, data: new Float32Array(8) };
    expect(() => dilate(malformed, 1)).toThrow(RangeError);
  });
});

describe('shiftEdge', () => {
  it('returns a copy for 0', () => {
    const matte = randomMatte(9, 7, 5);
    const out = shiftEdge(matte, 0);
    expect(out.data).not.toBe(matte.data);
    expect(Array.from(out.data)).toEqual(Array.from(matte.data));
  });

  it('dilates for positive and erodes for negative integer shifts', () => {
    const matte = randomMatte(12, 9, 6);
    expect(Array.from(shiftEdge(matte, 2).data)).toEqual(Array.from(dilate(matte, 2).data));
    expect(Array.from(shiftEdge(matte, -3).data)).toEqual(Array.from(erode(matte, 3).data));
  });

  it('interpolates linearly between floor and ceil radii for fractional shifts', () => {
    const matte = randomMatte(12, 9, 7);
    const grow = shiftEdge(matte, 1.25);
    const d1 = dilate(matte, 1).data;
    const d2 = dilate(matte, 2).data;
    grow.data.forEach((v, i) => {
      expect(v).toBeCloseTo(0.75 * (d1[i] as number) + 0.25 * (d2[i] as number), 6);
    });

    const shrink = shiftEdge(matte, -0.5);
    const e1 = erode(matte, 1).data;
    shrink.data.forEach((v, i) => {
      expect(v).toBeCloseTo(0.5 * (matte.data[i] as number) + 0.5 * (e1[i] as number), 6);
    });
  });

  it('feels continuous: coverage grows monotonically with the shift', () => {
    const point = singlePixel(21, 1, 0);
    let previous = -1;
    for (let p = 0; p <= 4; p += 0.25) {
      const mass = sum(shiftEdge(point, p).data);
      expect(mass).toBeGreaterThan(previous);
      previous = mass;
    }
  });

  it('preserves soft edges (grayscale, not binarised)', () => {
    const ramp: Matte = {
      width: 9,
      height: 1,
      data: Float32Array.from([0, 0, 0.25, 0.5, 0.75, 1, 1, 1, 1]),
    };
    expect(Array.from(shiftEdge(ramp, 1).data)).toEqual([0, 0.25, 0.5, 0.75, 1, 1, 1, 1, 1]);
  });

  it('leaves the input unmodified and rejects non-finite shifts', () => {
    const matte = randomMatte(6, 6, 8);
    const before = Array.from(matte.data);
    shiftEdge(matte, 1.5);
    shiftEdge(matte, -1.5);
    expect(Array.from(matte.data)).toEqual(before);
    expect(() => shiftEdge(matte, Number.NaN)).toThrow(RangeError);
  });
});

describe('boxRadiiForGaussian', () => {
  it('returns the Kovesi widths for sigma = 3 (box widths 5, 5, 7)', () => {
    expect(boxRadiiForGaussian(3, 3)).toEqual([2, 2, 3]);
  });

  it('matches the target variance to within half a width step (box variance r(r+1)/3)', () => {
    for (const sigma of [1, 2, 3, 5, 10, 25, 80]) {
      const radii = boxRadiiForGaussian(sigma, 3);
      const variance = radii.reduce((acc, r) => acc + (r * (r + 1)) / 3, 0);
      const lowerWidth = 2 * Math.min(...radii) + 1;
      // Swapping one box between the two odd widths changes the variance by (wl + 1) / 3.
      expect(Math.abs(variance - sigma * sigma)).toBeLessThanOrEqual((lowerWidth + 1) / 6 + 1e-9);
    }
  });

  it('degenerates to identity boxes for tiny sigma', () => {
    expect(boxRadiiForGaussian(0.25, 3)).toEqual([0, 0, 0]);
  });
});

describe('featherMatte', () => {
  it('returns a copy for radius <= 0', () => {
    const matte = randomMatte(7, 7, 10);
    const out = featherMatte(matte, 0);
    expect(out.data).not.toBe(matte.data);
    expect(Array.from(out.data)).toEqual(Array.from(matte.data));
    expect(Array.from(featherMatte(matte, -3).data)).toEqual(Array.from(matte.data));
  });

  it('preserves total mass (within 1%) for a blob away from the borders', () => {
    const size = 60;
    const data = new Float32Array(size * size);
    for (let y = 25; y < 35; y++) for (let x = 25; x < 35; x++) data[y * size + x] = 1;
    const matte: Matte = { width: size, height: size, data };
    const out = featherMatte(matte, 6);
    expect(Math.abs(sum(out.data) - sum(data)) / sum(data)).toBeLessThan(0.01);
    // The blob is actually spread out, not left untouched.
    expect(out.data[30 * size + 30] as number).toBeLessThan(1);
    expect(out.data[22 * size + 30] as number).toBeGreaterThan(0);
  });

  it('smooths a hard step into a monotonic, symmetric ramp', () => {
    const w = 40;
    const h = 5;
    const edge = 20;
    const data = new Float32Array(w * h);
    for (let y = 0; y < h; y++) for (let x = edge; x < w; x++) data[y * w + x] = 1;
    const out = featherMatte({ width: w, height: h, data }, 4);
    const row = Array.from(out.data.subarray(2 * w, 3 * w));
    for (let x = 1; x < w; x++)
      expect(row[x] as number).toBeGreaterThanOrEqual(row[x - 1] as number);
    expect(row[0]).toBeCloseTo(0, 6);
    expect(row[w - 1]).toBeCloseTo(1, 6);
    expect(row[edge - 1] as number).toBeGreaterThan(0.2);
    expect(row[edge] as number).toBeLessThan(0.8);
    for (let k = 0; k < 8; k++) {
      expect((row[edge - 1 - k] as number) + (row[edge + k] as number)).toBeCloseTo(1, 5);
    }
  });

  it('keeps values inside [0, 1] and leaves the input unmodified', () => {
    const matte = randomMatte(20, 16, 11);
    const before = Array.from(matte.data);
    const out = featherMatte(matte, 3.5);
    for (const v of out.data) {
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThanOrEqual(1);
    }
    expect(Array.from(matte.data)).toEqual(before);
  });

  it('rejects non-finite radii', () => {
    expect(() => featherMatte(randomMatte(3, 3, 1), Number.NaN)).toThrow(RangeError);
  });
});
