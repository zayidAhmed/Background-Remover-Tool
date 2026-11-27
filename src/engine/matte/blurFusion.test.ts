import { describe, expect, it } from 'vitest';
import { estimateForeground } from './blurFusion';
import { boxFilter } from './boxFilter';
import type { Matte, RgbaImage } from '../types';

type Rgb = readonly [number, number, number];
type Planes = [Float32Array, Float32Array, Float32Array];

function makeImage(w: number, h: number, colour: (x: number, y: number) => Rgb): RgbaImage {
  const data = new Uint8ClampedArray(w * h * 4);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const [r, g, b] = colour(x, y);
      const p = (y * w + x) * 4;
      data[p] = Math.round(r * 255);
      data[p + 1] = Math.round(g * 255);
      data[p + 2] = Math.round(b * 255);
      data[p + 3] = 255;
    }
  }
  return { width: w, height: h, data };
}

function makeMatte(w: number, h: number, value: (x: number, y: number) => number): Matte {
  const data = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) data[y * w + x] = value(x, y);
  }
  return { width: w, height: h, data };
}

/** Disc of full opacity with a linear ramp of `ramp` pixels around its edge. */
function softDisc(w: number, h: number, radius: number, ramp: number): Matte {
  const cx = (w - 1) / 2;
  const cy = (h - 1) / 2;
  return makeMatte(w, h, (x, y) => {
    const d = Math.hypot(x - cx, y - cy);
    return Math.min(1, Math.max(0, (radius + ramp / 2 - d) / ramp));
  });
}

/** Deterministic pseudo-random generator (LCG) in [0, 1). */
function lcg(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function noiseImage(w: number, h: number, seed: number): RgbaImage {
  const next = lcg(seed);
  return makeImage(w, h, () => [next(), next(), next()]);
}

const warmForeground =
  (w: number, h: number) =>
  (x: number, y: number): Rgb => [0.75 + 0.2 * (x / w), 0.45 + 0.2 * (y / h), 0.1 + 0.1 * (x / w)];
const coolBackground =
  (w: number, h: number) =>
  (x: number, y: number): Rgb => [0.05 + 0.1 * (y / h), 0.25 + 0.2 * (x / w), 0.7 + 0.25 * (y / h)];

/** Composites I = round(255 * (a*F + (1-a)*B)). */
function composite(
  w: number,
  h: number,
  fg: (x: number, y: number) => Rgb,
  bg: (x: number, y: number) => Rgb,
  alpha: Matte,
): RgbaImage {
  return makeImage(w, h, (x, y) => {
    const a = alpha.data[y * w + x] as number;
    const f = fg(x, y);
    const b = bg(x, y);
    return [0, 1, 2].map(
      (c) => a * (f[c] as number) + (1 - a) * (b[c] as number),
    ) as unknown as Rgb;
  });
}

function toPlanes(image: RgbaImage): Planes {
  const n = image.width * image.height;
  const planes: Planes = [new Float32Array(n), new Float32Array(n), new Float32Array(n)];
  for (let i = 0; i < n; i++) {
    for (let c = 0; c < 3; c++) planes[c][i] = (image.data[i * 4 + c] as number) / 255;
  }
  return planes;
}

/** Straight full-resolution transcription of the paper's reference algorithm. */
function referenceFusion(
  I: Planes,
  F: Planes,
  B: Planes,
  a: Float32Array,
  w: number,
  h: number,
  r: number,
): { F: Planes; bB: Planes } {
  const ba = boxFilter(a, w, h, r);
  const outF: Float32Array[] = [];
  const outB: Float32Array[] = [];
  for (let c = 0; c < 3; c++) {
    const bFA = boxFilter(
      F[c].map((v, i) => v * (a[i] as number)),
      w,
      h,
      r,
    );
    const bB1A = boxFilter(
      B[c].map((v, i) => v * (1 - (a[i] as number))),
      w,
      h,
      r,
    );
    const fc = new Float32Array(a.length);
    const bc = new Float32Array(a.length);
    for (let i = 0; i < a.length; i++) {
      const ai = a[i] as number;
      const m = ba[i] as number;
      const bF = (bFA[i] as number) / (m + 1e-5);
      const bB = (bB1A[i] as number) / (1 - m + 1e-5);
      const v = bF + ai * ((I[c][i] as number) - ai * bF - (1 - ai) * bB);
      fc[i] = Math.min(1, Math.max(0, v));
      bc[i] = bB;
    }
    outF.push(fc);
    outB.push(bc);
  }
  return { F: outF as Planes, bB: outB as Planes };
}

function referenceForeground(
  image: RgbaImage,
  alpha: Matte,
  largeWidth: number,
  smallWidth: number,
): Planes {
  const { width: w, height: h } = image;
  const I = toPlanes(image);
  const pass1 = referenceFusion(I, I, I, alpha.data, w, h, Math.floor(largeWidth / 2));
  return referenceFusion(I, pass1.F, pass1.bB, alpha.data, w, h, Math.floor(smallWidth / 2)).F;
}

/** Mean absolute RGB error (in 0..255 units) over pixels whose alpha is inside (lo, hi). */
function bandError(
  estimate: (i: number, c: number) => number,
  truth: (x: number, y: number) => Rgb,
  alpha: Matte,
  lo = 0.1,
  hi = 0.9,
): number {
  let sum = 0;
  let count = 0;
  for (let y = 0; y < alpha.height; y++) {
    for (let x = 0; x < alpha.width; x++) {
      const i = y * alpha.width + x;
      const a = alpha.data[i] as number;
      if (a <= lo || a >= hi) continue;
      const t = truth(x, y);
      for (let c = 0; c < 3; c++) sum += Math.abs(estimate(i, c) - (t[c] as number) * 255);
      count += 3;
    }
  }
  expect(count).toBeGreaterThan(0);
  return sum / count;
}

function maxByteDiff(a: Uint8ClampedArray, b: Uint8ClampedArray): number {
  expect(a.length).toBe(b.length);
  let max = 0;
  for (let i = 0; i < a.length; i++)
    max = Math.max(max, Math.abs((a[i] as number) - (b[i] as number)));
  return max;
}

describe('estimateForeground', () => {
  it('returns an image of the same size with A = round(alpha * 255)', () => {
    const next = lcg(7);
    const image = noiseImage(23, 17, 1);
    const alpha = makeMatte(23, 17, () => {
      const v = next();
      return v < 0.2 ? 0 : v > 0.8 ? 1 : v;
    });
    const out = estimateForeground(image, alpha);
    expect(out.width).toBe(23);
    expect(out.height).toBe(17);
    expect(out.data.length).toBe(23 * 17 * 4);
    for (let i = 0; i < alpha.data.length; i++) {
      expect(out.data[i * 4 + 3]).toBe(Math.round((alpha.data[i] as number) * 255));
    }
  });

  it('reproduces the input RGB exactly where alpha is 1 and writes 0 where alpha is 0', () => {
    const image = noiseImage(40, 30, 2);
    const alpha = softDisc(40, 30, 9, 8);
    const out = estimateForeground(image, alpha);
    let opaque = 0;
    let transparent = 0;
    for (let i = 0; i < alpha.data.length; i++) {
      const a = alpha.data[i] as number;
      if (a === 1) {
        opaque++;
        for (let c = 0; c < 3; c++) expect(out.data[i * 4 + c]).toBe(image.data[i * 4 + c]);
      } else if (a === 0) {
        transparent++;
        for (let c = 0; c < 4; c++) expect(out.data[i * 4 + c]).toBe(0);
      }
    }
    expect(opaque).toBeGreaterThan(0);
    expect(transparent).toBeGreaterThan(0);
  });

  it('returns a copy of the input when alpha is 1 everywhere', () => {
    const image = noiseImage(12, 9, 3);
    const out = estimateForeground(
      image,
      makeMatte(12, 9, () => 1),
    );
    expect(Array.from(out.data)).toEqual(Array.from(image.data));
    expect(out.data).not.toBe(image.data);
  });

  it('does not mutate its inputs', () => {
    const image = noiseImage(30, 20, 4);
    const alpha = softDisc(30, 20, 6, 6);
    const imageCopy = new Uint8ClampedArray(image.data);
    const alphaCopy = new Float32Array(alpha.data);
    estimateForeground(image, alpha, { stripRows: 5 });
    expect(Array.from(image.data)).toEqual(Array.from(imageCopy));
    expect(Array.from(alpha.data)).toEqual(Array.from(alphaCopy));
  });

  it('keeps the colour of a uniformly coloured image', () => {
    const image = makeImage(25, 25, () => [0.6, 0.3, 0.9]);
    const alpha = softDisc(25, 25, 5, 10);
    const out = estimateForeground(image, alpha);
    for (let i = 0; i < alpha.data.length; i++) {
      if ((alpha.data[i] as number) === 0) continue;
      for (let c = 0; c < 3; c++) {
        expect(
          Math.abs((out.data[i * 4 + c] as number) - (image.data[i * 4 + c] as number)),
        ).toBeLessThanOrEqual(1);
      }
    }
  });

  it('gives the same result for any strip height (within 1/255)', () => {
    const image = noiseImage(64, 50, 5);
    const alpha = softDisc(64, 50, 14, 12);
    const options = { largeWidth: 15, smallWidth: 7 };
    const whole = estimateForeground(image, alpha, { ...options, stripRows: 100000 });
    const strips7 = estimateForeground(image, alpha, { ...options, stripRows: 7 });
    const strips1 = estimateForeground(image, alpha, { ...options, stripRows: 1 });
    expect(maxByteDiff(whole.data, strips7.data)).toBeLessThanOrEqual(1);
    expect(maxByteDiff(whole.data, strips1.data)).toBeLessThanOrEqual(1);
  });

  it('matches the full-resolution reference algorithm when no downscaling is needed', () => {
    const w = 90;
    const h = 70;
    const alpha = softDisc(w, h, 18, 16);
    const image = composite(w, h, warmForeground(w, h), coolBackground(w, h), alpha);
    const out = estimateForeground(image, alpha, { largeWidth: 31, smallWidth: 5, stripRows: 16 });
    const ref = referenceForeground(image, alpha, 31, 5);
    for (let i = 0; i < alpha.data.length; i++) {
      const a = alpha.data[i] as number;
      if (a <= 0 || a >= 1) continue;
      for (let c = 0; c < 3; c++) {
        const expected = Math.round((ref[c][i] as number) * 255);
        expect(Math.abs((out.data[i * 4 + c] as number) - expected)).toBeLessThanOrEqual(1);
      }
    }
  });

  it('uses the documented default box widths', () => {
    const image = noiseImage(300, 200, 6);
    const alpha = softDisc(300, 200, 50, 30);
    const implicit = estimateForeground(image, alpha);
    // longSide 300: largeWidth max(9, round(13.2)) = 13, smallWidth max(3, round(0.9)) = 3.
    const explicit = estimateForeground(image, alpha, { largeWidth: 13, smallWidth: 3 });
    expect(maxByteDiff(implicit.data, explicit.data)).toBe(0);
  });

  it('recovers a smooth foreground far better than using the composite directly', () => {
    const w = 256;
    const h = 192;
    const fg = warmForeground(w, h);
    const alpha = softDisc(w, h, 60, 28);
    const image = composite(w, h, fg, coolBackground(w, h), alpha);
    const out = estimateForeground(image, alpha, { largeWidth: 91, smallWidth: 7 });
    const estimated = bandError((i, c) => out.data[i * 4 + c] as number, fg, alpha);
    const naive = bandError((i, c) => image.data[i * 4 + c] as number, fg, alpha);
    expect(estimated).toBeLessThan(naive / 2);
  });

  it('recovers the foreground with default widths when pass 1 runs at reduced resolution', () => {
    const w = 1600;
    const h = 420;
    const fg = warmForeground(w, h);
    const alpha = softDisc(w, h, 150, 30);
    const image = composite(w, h, fg, coolBackground(w, h), alpha);
    const out = estimateForeground(image, alpha);
    const estimated = bandError((i, c) => out.data[i * 4 + c] as number, fg, alpha);
    const naive = bandError((i, c) => image.data[i * 4 + c] as number, fg, alpha);
    expect(estimated).toBeLessThan(naive / 2);
  });

  it('closely approximates the full-resolution reference when pass 1 is downscaled', () => {
    const w = 1300;
    const h = 260;
    const alpha = softDisc(w, h, 90, 40);
    const image = composite(w, h, warmForeground(w, h), coolBackground(w, h), alpha);
    const out = estimateForeground(image, alpha, { largeWidth: 61, smallWidth: 5 });
    const ref = referenceForeground(image, alpha, 61, 5);
    let sum = 0;
    let count = 0;
    for (let i = 0; i < alpha.data.length; i++) {
      const a = alpha.data[i] as number;
      if (a <= 0 || a >= 1) continue;
      for (let c = 0; c < 3; c++) {
        sum += Math.abs((out.data[i * 4 + c] as number) - (ref[c][i] as number) * 255);
        count++;
      }
    }
    expect(sum / count).toBeLessThan(1.5);
  });

  it.each([
    [37, 91],
    [91, 37],
  ])('works for non-square %ix%i images', (w, h) => {
    const fg = warmForeground(w, h);
    const alpha = softDisc(w, h, Math.min(w, h) / 4, Math.min(w, h) / 4);
    const image = composite(w, h, fg, coolBackground(w, h), alpha);
    const out = estimateForeground(image, alpha, { largeWidth: 31, smallWidth: 3, stripRows: 10 });
    expect(out.width).toBe(w);
    expect(out.height).toBe(h);
    const estimated = bandError((i, c) => out.data[i * 4 + c] as number, fg, alpha);
    const naive = bandError((i, c) => image.data[i * 4 + c] as number, fg, alpha);
    expect(estimated).toBeLessThan(naive / 2);
  });

  it.each([
    [3, 2],
    [1, 1],
    [1, 5],
  ])('works for tiny %ix%i images', (w, h) => {
    const image = noiseImage(w, h, 8);
    const values = [1, 0.5, 0, 0.25, 0.75];
    const alpha = makeMatte(w, h, (x, y) => values[(y * w + x) % values.length] as number);
    const out = estimateForeground(image, alpha);
    expect(out.width).toBe(w);
    expect(out.height).toBe(h);
    for (let i = 0; i < w * h; i++) {
      const a = alpha.data[i] as number;
      expect(out.data[i * 4 + 3]).toBe(Math.round(a * 255));
      if (a === 1) {
        for (let c = 0; c < 3; c++) expect(out.data[i * 4 + c]).toBe(image.data[i * 4 + c]);
      }
    }
  });

  it('treats out-of-range and NaN alpha values as clamped (NaN as transparent)', () => {
    const image = noiseImage(6, 4, 9);
    const values = [1.5, -0.5, Number.NaN, 0.5];
    const alpha = makeMatte(6, 4, (x, y) => values[(y * 6 + x) % values.length] as number);
    const out = estimateForeground(image, alpha);
    for (let i = 0; i < 24; i++) {
      const v = alpha.data[i] as number;
      if (v > 1) {
        expect(out.data[i * 4 + 3]).toBe(255);
        for (let c = 0; c < 3; c++) expect(out.data[i * 4 + c]).toBe(image.data[i * 4 + c]);
      } else if (!(v > 0)) {
        for (let c = 0; c < 4; c++) expect(out.data[i * 4 + c]).toBe(0);
      } else {
        expect(out.data[i * 4 + 3]).toBe(128);
      }
    }
  });

  it('throws a RangeError when the matte size differs from the image size', () => {
    const image = noiseImage(10, 8, 10);
    expect(() =>
      estimateForeground(
        image,
        makeMatte(8, 10, () => 0.5),
      ),
    ).toThrow(RangeError);
    expect(() =>
      estimateForeground(
        image,
        makeMatte(10, 7, () => 0.5),
      ),
    ).toThrow(RangeError);
  });

  it('throws a RangeError when buffer lengths do not match the dimensions', () => {
    const image = noiseImage(4, 4, 11);
    const shortImage: RgbaImage = { width: 4, height: 4, data: new Uint8ClampedArray(10) };
    const shortMatte: Matte = { width: 4, height: 4, data: new Float32Array(3) };
    expect(() =>
      estimateForeground(
        shortImage,
        makeMatte(4, 4, () => 0.5),
      ),
    ).toThrow(RangeError);
    expect(() => estimateForeground(image, shortMatte)).toThrow(RangeError);
  });

  it.each([
    { stripRows: 0 },
    { stripRows: 2.5 },
    { largeWidth: 0 },
    { largeWidth: Number.NaN },
    { smallWidth: -3 },
    { smallWidth: Number.POSITIVE_INFINITY },
  ])('throws a RangeError for invalid options %o', (options) => {
    const image = noiseImage(4, 4, 12);
    expect(() =>
      estimateForeground(
        image,
        makeMatte(4, 4, () => 0.5),
        options,
      ),
    ).toThrow(RangeError);
  });

  it.skipIf(!process.env.PERF)(
    'processes a 6000x4000 image in under 15 s',
    () => {
      const w = 6000;
      const h = 4000;
      const n = w * h;
      const data = new Uint8ClampedArray(n * 4);
      for (let i = 0; i < n; i++) {
        data[i * 4] = i & 255;
        data[i * 4 + 1] = (i >> 8) & 255;
        data[i * 4 + 2] = (i >> 4) & 255;
        data[i * 4 + 3] = 255;
      }
      const alpha = softDisc(w, h, 1500, 400);
      const start = performance.now();
      const out = estimateForeground({ width: w, height: h, data }, alpha);
      const elapsed = performance.now() - start;
      expect(out.data.length).toBe(n * 4);
      expect(elapsed).toBeLessThan(15000);
    },
    120_000,
  );
});
