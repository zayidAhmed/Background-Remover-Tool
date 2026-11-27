import { describe, expect, it } from 'vitest';
import {
  applyGuidedCoefficients,
  computeGuidedCoefficients,
  guidedFilterColor,
  guidedUpsample,
  type GuidedCoefficients,
} from './guidedFilter';
import { boxFilter } from './boxFilter';
import { resizeFloatBilinear } from './resample';
import type { Matte, RgbaImage } from '../types';

type Rgb = readonly [number, number, number];

/** Deterministic pseudo-random generator (LCG) so tests are reproducible. */
function makeRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function makeGuide(
  width: number,
  height: number,
  colour: (x: number, y: number) => Rgb,
): RgbaImage {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const [r, g, b] = colour(x, y);
      const o = (y * width + x) * 4;
      data[o] = r;
      data[o + 1] = g;
      data[o + 2] = b;
      data[o + 3] = 255;
    }
  }
  return { width, height, data };
}

function makeMatte(width: number, height: number, value: (x: number, y: number) => number): Matte {
  const data = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) data[y * width + x] = value(x, y);
  }
  return { width, height, data };
}

function randomGuide(width: number, height: number, seed: number): RgbaImage {
  const rand = makeRandom(seed);
  return makeGuide(width, height, () => [rand() * 255, rand() * 255, rand() * 255]);
}

const LEFT: Rgb = [40, 60, 200];
const RIGHT: Rgb = [220, 180, 30];

/** Guide with a sharp vertical colour edge: pixels x < edgeX are LEFT, the rest RIGHT. */
function stepGuide(width: number, height: number, edgeX: number): RgbaImage {
  return makeGuide(width, height, (x) => (x < edgeX ? LEFT : RIGHT));
}

/**
 * Low-res soft step: the exact area average of a hard vertical step at full-res x = `edgeX`
 * over a guide `guideWidth` pixels wide, i.e. what an ideal low-resolution model outputs.
 * When `edgeX` is not on a matte-pixel boundary one column holds a fractional value.
 */
function areaStepMatte(width: number, height: number, guideWidth: number, edgeX: number): Matte {
  const footprint = guideWidth / width;
  return makeMatte(width, height, (x) =>
    Math.min(1, Math.max(0, ((x + 1) * footprint - edgeX) / footprint)),
  );
}

function row(matte: Matte, y: number): Float32Array {
  return matte.data.subarray(y * matte.width, (y + 1) * matte.width);
}

interface Transition {
  /** Number of columns with 0.1 < alpha < 0.9. */
  readonly width: number;
  /** Centre of the transition in continuous coordinates (pixel x spans [x, x + 1)). */
  readonly centre: number;
}

/** Measures a rising alpha transition along one row. */
function measureTransition(values: Float32Array): Transition {
  let first = -1;
  let last = -1;
  for (let x = 0; x < values.length; x++) {
    const v = values[x] as number;
    if (v > 0.1 && v < 0.9) {
      if (first < 0) first = x;
      last = x;
    }
  }
  if (first >= 0) return { width: last - first + 1, centre: (first + last + 1) / 2 };
  // Perfect step: locate the 0.5 crossing between neighbouring pixel centres.
  for (let x = 1; x < values.length; x++) {
    const a = values[x - 1] as number;
    const b = values[x] as number;
    if (a < 0.5 && b >= 0.5) return { width: 0, centre: x - 0.5 + (0.5 - a) / (b - a) };
  }
  throw new Error('no rising transition found');
}

function expectAllInUnitRange(values: Float32Array): void {
  for (const v of values) {
    expect(Number.isFinite(v)).toBe(true);
    expect(v).toBeGreaterThanOrEqual(0);
    expect(v).toBeLessThanOrEqual(1);
  }
}

function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  expect(a.length).toBe(b.length);
  let max = 0;
  for (let i = 0; i < a.length; i++)
    max = Math.max(max, Math.abs((a[i] as number) - (b[i] as number)));
  return max;
}

/** Solves a 3×3 linear system by Gaussian elimination with partial pivoting. */
function solve3(matrix: number[][], rhs: number[]): number[] {
  const m = matrix.map((r, i) => [...r, rhs[i] as number]);
  for (let col = 0; col < 3; col++) {
    let pivot = col;
    for (let r = col + 1; r < 3; r++) {
      if (Math.abs(m[r]![col]!) > Math.abs(m[pivot]![col]!)) pivot = r;
    }
    [m[col], m[pivot]] = [m[pivot]!, m[col]!];
    for (let r = col + 1; r < 3; r++) {
      const f = m[r]![col]! / m[col]![col]!;
      for (let c = col; c < 4; c++) m[r]![c] = m[r]![c]! - f * m[col]![c]!;
    }
  }
  const x = [0, 0, 0];
  for (let r = 2; r >= 0; r--) {
    let s = m[r]![3]!;
    for (let c = r + 1; c < 3; c++) s -= m[r]![c]! * x[c]!;
    x[r] = s / m[r]![r]!;
  }
  return x;
}

/** Window (edge-normalised) pixel indices around (x, y). */
function windowIndices(x: number, y: number, w: number, h: number, r: number): number[] {
  const out: number[] = [];
  for (let yy = Math.max(0, y - r); yy <= Math.min(h - 1, y + r); yy++) {
    for (let xx = Math.max(0, x - r); xx <= Math.min(w - 1, x + r); xx++) out.push(yy * w + xx);
  }
  return out;
}

/** Brute-force colour guided filter (He et al. 2013), independent of the implementation under test. */
function referenceGuidedFilter(
  guide: RgbaImage,
  p: Float32Array,
  r: number,
  eps: number,
): Float32Array {
  const { width: w, height: h } = guide;
  const n = w * h;
  const I = (i: number, c: number): number => (guide.data[i * 4 + c] as number) / 255;
  const aCoef: number[][] = [];
  const bCoef: number[] = [];
  for (let k = 0; k < n; k++) {
    const win = windowIndices(k % w, Math.floor(k / w), w, h, r);
    const mu = [0, 1, 2].map((c) => win.reduce((s, i) => s + I(i, c), 0) / win.length);
    const muP = win.reduce((s, i) => s + (p[i] as number), 0) / win.length;
    const sigma = [0, 1, 2].map((c) =>
      [0, 1, 2].map(
        (d) =>
          win.reduce((s, i) => s + I(i, c) * I(i, d), 0) / win.length -
          mu[c]! * mu[d]! +
          (c === d ? eps : 0),
      ),
    );
    const cov = [0, 1, 2].map(
      (c) => win.reduce((s, i) => s + I(i, c) * (p[i] as number), 0) / win.length - mu[c]! * muP,
    );
    const a = solve3(sigma, cov);
    aCoef.push(a);
    bCoef.push(muP - a[0]! * mu[0]! - a[1]! * mu[1]! - a[2]! * mu[2]!);
  }
  const q = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const win = windowIndices(i % w, Math.floor(i / w), w, h, r);
    let v = 0;
    for (const k of win) {
      v += aCoef[k]![0]! * I(i, 0) + aCoef[k]![1]! * I(i, 1) + aCoef[k]![2]! * I(i, 2) + bCoef[k]!;
    }
    q[i] = Math.min(1, Math.max(0, v / win.length));
  }
  return q;
}

/** Per-plane `resizeFloatBilinear` of the coefficients to the guide size, then clamped `q = a·I + b`. */
function referenceApply(guide: RgbaImage, c: GuidedCoefficients): Float32Array {
  const { width: W, height: H } = guide;
  const up = (p: Float32Array): Float32Array => resizeFloatBilinear(p, c.width, c.height, W, H);
  const [aR, aG, aB, b] = [up(c.aR), up(c.aG), up(c.aB), up(c.b)];
  const out = new Float32Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const v =
      ((aR[i] as number) * (guide.data[i * 4] as number) +
        (aG[i] as number) * (guide.data[i * 4 + 1] as number) +
        (aB[i] as number) * (guide.data[i * 4 + 2] as number)) /
        255 +
      (b[i] as number);
    out[i] = Math.min(1, Math.max(0, v));
  }
  return out;
}

describe('guidedUpsample', () => {
  it('output dimensions equal the guide dimensions', () => {
    for (const [mw, mh, gw, gh] of [
      [32, 32, 100, 60],
      [16, 8, 17, 9],
      [64, 64, 30, 45],
      [1, 1, 5, 3],
    ] as const) {
      const out = guidedUpsample(
        randomGuide(gw, gh, 1),
        makeMatte(mw, mh, () => 0.5),
        {
          radius: 3,
          epsilon: 1e-3,
        },
      );
      expect(out.width).toBe(gw);
      expect(out.height).toBe(gh);
      expect(out.data.length).toBe(gw * gh);
    }
  });

  it('keeps a constant matte constant on a textured guide', () => {
    const guide = randomGuide(200, 120, 7);
    const out = guidedUpsample(
      guide,
      makeMatte(64, 64, () => 0.6),
      { radius: 6, epsilon: 1e-4 },
    );
    for (const v of out.data) expect(Math.abs(v - 0.6)).toBeLessThan(1e-3);
  });

  it('clamps output values to [0, 1]', () => {
    const rand = makeRandom(3);
    const guide = randomGuide(90, 70, 11);
    const matte = makeMatte(30, 20, () => (rand() < 0.5 ? 0 : 1));
    const out = guidedUpsample(guide, matte, { radius: 4, epsilon: 1e-6 });
    expectAllInUnitRange(out.data);
  });

  it('never mutates its inputs', () => {
    const guide = randomGuide(80, 50, 5);
    const rand = makeRandom(9);
    const matte = makeMatte(20, 20, () => rand());
    const guideCopy = Uint8ClampedArray.from(guide.data);
    const matteCopy = Float32Array.from(matte.data);
    guidedUpsample(guide, matte, { radius: 5, epsilon: 1e-3, maxCoefficientSize: 40 });
    guidedUpsample(guide, matte, { radius: 0, epsilon: 1e-3 });
    expect(guide.data).toEqual(guideCopy);
    expect(matte.data).toEqual(matteCopy);
  });

  it('radius 0 is a plain bilinear upsample', () => {
    const rand = makeRandom(21);
    const matte = makeMatte(24, 16, () => rand());
    const guide = randomGuide(97, 61, 2);
    const out = guidedUpsample(guide, matte, { radius: 0, epsilon: 1e-4 });
    const expected = resizeFloatBilinear(matte.data, 24, 16, 97, 61);
    expect(Array.from(out.data)).toEqual(Array.from(expected));
  });

  // Radii below are ~4 matte pixels in output pixels: the regime of the default edgeSnap
  // (0.004 × long side ≈ 4 px of a 1024 matte at any image size). Much smaller radii cannot
  // narrow the band, because the flat-colour regions (a = 0) keep the input's bilinear tails.
  it('snaps a soft low-res step to the sharp guide edge', () => {
    const edgeX = 131;
    const guide = stepGuide(256, 128, edgeX);
    // 8× upscale; the edge falls inside matte column 16, which therefore holds 0.625.
    const matte = areaStepMatte(32, 16, 256, edgeX);
    const middle = 64;

    const bilinear = measureTransition(
      row(
        { width: 256, height: 128, data: resizeFloatBilinear(matte.data, 32, 16, 256, 128) },
        middle,
      ),
    );
    const guided = measureTransition(
      row(guidedUpsample(guide, matte, { radius: 32, epsilon: 1e-4 }), middle),
    );

    expect(guided.width).toBeLessThan(bilinear.width);
    expect(guided.width).toBeLessThanOrEqual(bilinear.width / 2);
    expect(Math.abs(guided.centre - edgeX)).toBeLessThanOrEqual(2);
  });

  it('snaps to the guide edge when coefficients are computed at reduced resolution', () => {
    const edgeX = 203;
    const guide = stepGuide(400, 200, edgeX);
    const matte = areaStepMatte(50, 25, 400, edgeX);
    const out = guidedUpsample(guide, matte, {
      radius: 32,
      epsilon: 1e-4,
      maxCoefficientSize: 100,
    });
    const bilinear = measureTransition(
      row(
        { width: 400, height: 200, data: resizeFloatBilinear(matte.data, 50, 25, 400, 200) },
        100,
      ),
    );
    const guided = measureTransition(row(out, 100));
    expect(guided.width).toBeLessThan(bilinear.width);
    expect(Math.abs(guided.centre - edgeX)).toBeLessThanOrEqual(2);
  });

  it('handles a matte whose aspect ratio differs from the guide', () => {
    const edgeX = 152;
    const guide = stepGuide(300, 150, edgeX);
    // Square 64×64 matte stretched over a 2:1 guide (4.7× horizontally, 2.3× vertically).
    const matte = areaStepMatte(64, 64, 300, edgeX);
    const out = guidedUpsample(guide, matte, { radius: 16, epsilon: 1e-4 });
    expect(out.width).toBe(300);
    expect(out.height).toBe(150);
    expectAllInUnitRange(out.data);
    const bilinear = {
      width: 300,
      height: 150,
      data: resizeFloatBilinear(matte.data, 64, 64, 300, 150),
    };
    for (const y of [10, 75, 140]) {
      const guided = measureTransition(row(out, y));
      expect(guided.width).toBeLessThan(measureTransition(row(bilinear, y)).width);
      expect(Math.abs(guided.centre - edgeX)).toBeLessThanOrEqual(2);
    }
  });

  it('produces full-size output when maxCoefficientSize is smaller than the guide', () => {
    const guide = randomGuide(400, 200, 13);
    const constant = guidedUpsample(
      guide,
      makeMatte(64, 64, () => 0.3),
      {
        radius: 8,
        epsilon: 1e-3,
        maxCoefficientSize: 100,
      },
    );
    expect(constant.width).toBe(400);
    expect(constant.height).toBe(200);
    for (const v of constant.data) expect(Math.abs(v - 0.3)).toBeLessThan(1e-3);

    const rand = makeRandom(4);
    const noisy = guidedUpsample(
      guide,
      makeMatte(37, 23, () => rand()),
      {
        radius: 8,
        epsilon: 1e-3,
        maxCoefficientSize: 64,
      },
    );
    expect(noisy.data.length).toBe(400 * 200);
    expectAllInUnitRange(noisy.data);
  });

  it('matches guidedFilterColor when matte and guide share a size and no downscale is needed', () => {
    const guide = randomGuide(41, 29, 17);
    const rand = makeRandom(8);
    const matte = makeMatte(41, 29, () => rand());
    const upsampled = guidedUpsample(guide, matte, { radius: 3, epsilon: 1e-3 });
    const filtered = guidedFilterColor(guide, matte, 3, 1e-3);
    expect(maxAbsDiff(upsampled.data, filtered.data)).toBeLessThan(1e-6);
  });

  it('rejects invalid options and inconsistent buffers', () => {
    const guide = randomGuide(10, 10, 1);
    const matte = makeMatte(4, 4, () => 0.5);
    expect(() => guidedUpsample(guide, matte, { radius: -1, epsilon: 1e-3 })).toThrow(RangeError);
    expect(() => guidedUpsample(guide, matte, { radius: Number.NaN, epsilon: 1e-3 })).toThrow(
      RangeError,
    );
    expect(() => guidedUpsample(guide, matte, { radius: 2, epsilon: -1 })).toThrow(RangeError);
    expect(() => guidedUpsample(guide, matte, { radius: 2, epsilon: Infinity })).toThrow(
      RangeError,
    );
    expect(() =>
      guidedUpsample(guide, matte, { radius: 2, epsilon: 1e-3, maxCoefficientSize: 0 }),
    ).toThrow(RangeError);
    const badMatte: Matte = { width: 4, height: 4, data: new Float32Array(15) };
    expect(() => guidedUpsample(guide, badMatte, { radius: 2, epsilon: 1e-3 })).toThrow(RangeError);
    const badGuide: RgbaImage = { width: 10, height: 10, data: new Uint8ClampedArray(399) };
    expect(() => guidedUpsample(badGuide, matte, { radius: 2, epsilon: 1e-3 })).toThrow(RangeError);
  });

  it.skipIf(!process.env.PERF)(
    'upsamples a 1024×1024 matte to a 6000×4000 guide in under 10 s',
    () => {
      const W = 6000;
      const H = 4000;
      const data = new Uint8ClampedArray(W * H * 4);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          const o = (y * W + x) * 4;
          data[o] = (x * 7 + y) & 255;
          data[o + 1] = (x ^ y) & 255;
          data[o + 2] = (x + y * 3) & 255;
          data[o + 3] = 255;
        }
      }
      const guide: RgbaImage = { width: W, height: H, data };
      const matte = makeMatte(1024, 1024, (x, y) =>
        (x - 512) ** 2 + (y - 512) ** 2 < 300 ** 2 ? 1 : 0,
      );

      const start = performance.now();
      const out = guidedUpsample(guide, matte, { radius: 24, epsilon: 1e-4 });
      const elapsed = performance.now() - start;
      process.stdout.write(`guidedUpsample 1024² -> ${W}×${H}: ${elapsed.toFixed(0)} ms\n`);

      expect(out.width).toBe(W);
      expect(out.height).toBe(H);
      expect(elapsed).toBeLessThan(10_000);
    },
    60_000,
  );
});

describe('guidedFilterColor', () => {
  it('matches a brute-force colour guided filter', () => {
    const guide = randomGuide(13, 9, 31);
    const rand = makeRandom(32);
    const input = makeMatte(13, 9, () => rand());
    for (const [r, eps] of [
      [1, 1e-3],
      [2, 1e-2],
      [4, 1e-3],
    ] as const) {
      const expected = referenceGuidedFilter(guide, input.data, r, eps);
      expect(maxAbsDiff(guidedFilterColor(guide, input, r, eps).data, expected)).toBeLessThan(1e-4);
    }
  });

  it('behaves like a box mean of the input on a flat guide', () => {
    const w = 23;
    const h = 17;
    const r = 3;
    const guide = makeGuide(w, h, () => [120, 90, 60]);
    const rand = makeRandom(41);
    const input = makeMatte(w, h, () => rand());
    const out = guidedFilterColor(guide, input, r, 1e-3);
    // With no guide variation a = 0 and b = mean(p), so q = mean(mean(p)).
    const expected = boxFilter(boxFilter(input.data, w, h, r), w, h, r);
    expect(maxAbsDiff(out.data, expected)).toBeLessThan(1e-5);
  });

  it('preserves a step edge that is present in the guide', () => {
    const edgeX = 20;
    const guide = stepGuide(40, 12, edgeX);
    const rand = makeRandom(51);
    const input = makeMatte(40, 12, (x) =>
      Math.min(1, Math.max(0, (x < edgeX ? 0.1 : 0.9) + (rand() - 0.5) * 0.1)),
    );
    const out = guidedFilterColor(guide, input, 4, 1e-4);
    const middle = row(out, 6);
    expect(middle[edgeX - 1] as number).toBeLessThan(0.2);
    expect(middle[edgeX] as number).toBeGreaterThan(0.8);
  });

  it('is the identity (clamped copy) for radius 0 and never mutates inputs', () => {
    const guide = randomGuide(9, 7, 61);
    const rand = makeRandom(62);
    const input = makeMatte(9, 7, () => rand());
    const guideCopy = Uint8ClampedArray.from(guide.data);
    const inputCopy = Float32Array.from(input.data);
    const out = guidedFilterColor(guide, input, 0, 1e-3);
    expect(Array.from(out.data)).toEqual(Array.from(input.data));
    expect(out.data).not.toBe(input.data);
    guidedFilterColor(guide, input, 2, 1e-3);
    expect(guide.data).toEqual(guideCopy);
    expect(input.data).toEqual(inputCopy);
  });

  it('rejects a guide/input size mismatch and invalid parameters', () => {
    const guide = randomGuide(8, 8, 1);
    expect(() =>
      guidedFilterColor(
        guide,
        makeMatte(8, 7, () => 0),
        2,
        1e-3,
      ),
    ).toThrow(RangeError);
    expect(() =>
      guidedFilterColor(
        guide,
        makeMatte(8, 8, () => 0),
        -2,
        1e-3,
      ),
    ).toThrow(RangeError);
    expect(() =>
      guidedFilterColor(
        guide,
        makeMatte(8, 8, () => 0),
        2,
        Number.NaN,
      ),
    ).toThrow(RangeError);
  });
});

describe('applyGuidedCoefficients', () => {
  function randomCoefficients(width: number, height: number, seed: number): GuidedCoefficients {
    const rand = makeRandom(seed);
    const plane = (lo: number, hi: number): Float32Array =>
      Float32Array.from({ length: width * height }, () => lo + rand() * (hi - lo));
    return {
      width,
      height,
      aR: plane(-0.3, 0.3),
      aG: plane(-0.3, 0.3),
      aB: plane(-0.3, 0.3),
      b: plane(0.2, 0.8),
    };
  }

  it('equals per-plane bilinear upsampling followed by q = a·I + b', () => {
    for (const [cw, ch, gw, gh] of [
      [7, 5, 23, 17],
      [9, 4, 5, 11],
      [6, 6, 6, 6],
      [1, 1, 4, 3],
    ] as const) {
      const guide = randomGuide(gw, gh, cw * 100 + gw);
      const coefficients = randomCoefficients(cw, ch, gh);
      const out = applyGuidedCoefficients(guide, coefficients);
      expect(out.width).toBe(gw);
      expect(out.height).toBe(gh);
      expect(maxAbsDiff(out.data, referenceApply(guide, coefficients))).toBeLessThan(1e-5);
    }
  });

  it('rejects coefficient planes of the wrong length', () => {
    const coefficients = { ...randomCoefficients(4, 4, 1), b: new Float32Array(3) };
    expect(() => applyGuidedCoefficients(randomGuide(8, 8, 1), coefficients)).toThrow(RangeError);
  });
});

describe('computeGuidedCoefficients', () => {
  it('returns zero slope and the double box mean offset for a flat guide', () => {
    const guide = makeGuide(12, 10, () => [10, 200, 90]);
    const rand = makeRandom(71);
    const input = Float32Array.from({ length: 120 }, () => rand());
    const c = computeGuidedCoefficients(guide, input, 2, 1e-3);
    expect(c.width).toBe(12);
    expect(c.height).toBe(10);
    for (const plane of [c.aR, c.aG, c.aB])
      for (const v of plane) expect(Math.abs(v)).toBeLessThan(1e-4);
    expect(maxAbsDiff(c.b, boxFilter(boxFilter(input, 12, 10, 2), 12, 10, 2))).toBeLessThan(1e-4);
  });

  it('rejects a non-positive integer radius and mismatched input length', () => {
    const guide = randomGuide(6, 6, 2);
    expect(() => computeGuidedCoefficients(guide, new Float32Array(36), 0, 1e-3)).toThrow(
      RangeError,
    );
    expect(() => computeGuidedCoefficients(guide, new Float32Array(36), 1.5, 1e-3)).toThrow(
      RangeError,
    );
    expect(() => computeGuidedCoefficients(guide, new Float32Array(35), 1, 1e-3)).toThrow(
      RangeError,
    );
  });
});
