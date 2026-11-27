import { describe, expect, it } from 'vitest';
import { resizeFloatBilinear, resizeRgbaArea, rgbaToLuma, rgbaToPlanarFloat } from './resample';
import { createRgba } from '../types';

describe('resizeFloatBilinear', () => {
  it('is the identity at the same size', () => {
    const src = Float32Array.from([0, 0.25, 0.5, 1]);
    expect(Array.from(resizeFloatBilinear(src, 2, 2, 2, 2))).toEqual([0, 0.25, 0.5, 1]);
  });

  it('keeps a constant field constant when upscaling and downscaling', () => {
    const src = new Float32Array(16).fill(0.4);
    for (const [w, h] of [
      [9, 7],
      [2, 3],
      [1, 1],
    ] as const) {
      const out = resizeFloatBilinear(src, 4, 4, w, h);
      expect(out.length).toBe(w * h);
      for (const v of out) expect(v).toBeCloseTo(0.4, 6);
    }
  });

  it('interpolates a horizontal ramp linearly using pixel-centre alignment', () => {
    // 2 px wide: centres at 0.5 and 1.5 → values 0 and 1. Upscale to 4 px wide.
    const out = resizeFloatBilinear(Float32Array.from([0, 1]), 2, 1, 4, 1);
    // Output centres at 0.25,0.75,1.25,1.75 in source space → clamp, 0.25, 0.75, clamp.
    expect(Array.from(out).map((v) => Number(v.toFixed(3)))).toEqual([0, 0.25, 0.75, 1]);
  });

  it('stays within the input range', () => {
    const src = Float32Array.from({ length: 25 }, (_, i) => (i % 3 === 0 ? 1 : 0));
    const out = resizeFloatBilinear(src, 5, 5, 13, 11);
    for (const v of out) {
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThanOrEqual(1);
    }
  });
});

describe('resizeRgbaArea', () => {
  it('averages 2×2 blocks when halving', () => {
    const img = createRgba(2, 2);
    img.data.set([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255]);
    const out = resizeRgbaArea(img, 1, 1);
    expect(Array.from(out.data)).toEqual([128, 128, 128, 255]);
  });

  it('produces the requested dimensions for non-integer ratios', () => {
    const img = createRgba(10, 7);
    img.data.fill(200);
    const out = resizeRgbaArea(img, 3, 4);
    expect(out.width).toBe(3);
    expect(out.height).toBe(4);
    for (const v of out.data) expect(v).toBe(200);
  });

  it('upscales by nearest-area sampling without changing a flat colour', () => {
    const img = createRgba(1, 1);
    img.data.set([10, 20, 30, 40]);
    const out = resizeRgbaArea(img, 3, 2);
    for (let i = 0; i < 6; i++)
      expect(Array.from(out.data.slice(i * 4, i * 4 + 4))).toEqual([10, 20, 30, 40]);
  });
});

describe('colour conversions', () => {
  it('rgbaToPlanarFloat produces three planes scaled to [0,1]', () => {
    const img = createRgba(2, 1);
    img.data.set([255, 0, 51, 255, 0, 102, 255, 255]);
    const planes = rgbaToPlanarFloat(img);
    expect(Array.from(planes[0])).toEqual([1, 0]);
    expect(planes[1][1]).toBeCloseTo(0.4, 5);
    expect(planes[2][0]).toBeCloseTo(0.2, 5);
  });

  it('rgbaToLuma uses Rec. 709 weights', () => {
    const img = createRgba(3, 1);
    img.data.set([255, 255, 255, 255, 255, 0, 0, 255, 0, 255, 0, 255]);
    const luma = rgbaToLuma(img);
    expect(luma[0]).toBeCloseTo(1, 4);
    expect(luma[1]).toBeCloseTo(0.2126, 3);
    expect(luma[2]).toBeCloseTo(0.7152, 3);
  });
});
