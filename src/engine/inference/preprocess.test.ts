import { describe, expect, it } from 'vitest';
import { IMAGENET_MEAN, IMAGENET_STD, logitsToMatte, toModelTensor } from './preprocess';
import type { RgbaImage } from '../types';

function rgba(
  width: number,
  height: number,
  pixels: ReadonlyArray<readonly [number, number, number, number]>,
): RgbaImage {
  const data = new Uint8ClampedArray(width * height * 4);
  pixels.forEach((p, i) => data.set(p, i * 4));
  return { width, height, data };
}

function expected(value: number, channel: 0 | 1 | 2): number {
  return Math.fround((value / 255 - IMAGENET_MEAN[channel]) / IMAGENET_STD[channel]);
}

describe('toModelTensor', () => {
  it('exposes the ImageNet constants', () => {
    expect(IMAGENET_MEAN).toEqual([0.485, 0.456, 0.406]);
    expect(IMAGENET_STD).toEqual([0.229, 0.224, 0.225]);
  });

  it('normalises each channel exactly and writes planar NCHW layout', () => {
    const image = rgba(2, 2, [
      [0, 128, 255, 255],
      [10, 20, 30, 0],
      [255, 0, 7, 128],
      [64, 192, 100, 255],
    ]);
    const tensor = toModelTensor(image);
    expect(tensor).toBeInstanceOf(Float32Array);
    expect(tensor.length).toBe(3 * 4);

    const plane = 4;
    const source = image.data;
    for (let i = 0; i < 4; i++) {
      expect(tensor[i]).toBe(expected(source[i * 4] as number, 0));
      expect(tensor[plane + i]).toBe(expected(source[i * 4 + 1] as number, 1));
      expect(tensor[2 * plane + i]).toBe(expected(source[i * 4 + 2] as number, 2));
    }
  });

  it('ignores alpha', () => {
    const opaque = toModelTensor(rgba(1, 1, [[50, 60, 70, 255]]));
    const clear = toModelTensor(rgba(1, 1, [[50, 60, 70, 0]]));
    expect(Array.from(clear)).toEqual(Array.from(opaque));
  });

  it('maps black and white to the documented extremes', () => {
    const tensor = toModelTensor(rgba(1, 1, [[0, 0, 0, 255]]));
    expect(tensor[0]).toBeCloseTo(-0.485 / 0.229, 5);
    const white = toModelTensor(rgba(1, 1, [[255, 255, 255, 255]]));
    expect(white[2]).toBeCloseTo((1 - 0.406) / 0.225, 5);
  });

  it('does not mutate the input', () => {
    const image = rgba(1, 1, [[1, 2, 3, 4]]);
    toModelTensor(image);
    expect(Array.from(image.data)).toEqual([1, 2, 3, 4]);
  });

  it('rejects non-square images', () => {
    expect(() => toModelTensor({ width: 2, height: 1, data: new Uint8ClampedArray(8) })).toThrow(
      RangeError,
    );
  });

  it('rejects buffers whose length does not match the dimensions', () => {
    expect(() => toModelTensor({ width: 2, height: 2, data: new Uint8ClampedArray(12) })).toThrow(
      RangeError,
    );
  });
});

describe('logitsToMatte', () => {
  it('applies the sigmoid', () => {
    const matte = logitsToMatte(Float32Array.from([0, 2, -2, Math.log(3)]), 2);
    expect(matte.width).toBe(2);
    expect(matte.height).toBe(2);
    expect(matte.data[0]).toBeCloseTo(0.5, 7);
    expect(matte.data[1]).toBeCloseTo(1 / (1 + Math.exp(-2)), 6);
    expect(matte.data[2]).toBeCloseTo(1 / (1 + Math.exp(2)), 6);
    expect(matte.data[3]).toBeCloseTo(0.75, 6);
  });

  it('is numerically stable for extreme logits', () => {
    const matte = logitsToMatte(Float32Array.from([-1000, 1000, -Infinity, Infinity]), 2);
    expect(Array.from(matte.data)).toEqual([0, 1, 0, 1]);
    for (const v of matte.data) expect(Number.isFinite(v)).toBe(true);
  });

  it('maps NaN logits to background', () => {
    const matte = logitsToMatte(Float32Array.from([Number.NaN]), 1);
    expect(matte.data[0]).toBe(0);
  });

  it('keeps values inside [0, 1] for the spike logit range', () => {
    const logits = Float32Array.from({ length: 64 }, (_, i) => -22 + (57 * i) / 63);
    const matte = logitsToMatte(logits, 8);
    for (const v of matte.data) {
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThanOrEqual(1);
    }
    expect(matte.data[0]).toBeLessThan(1e-9);
    expect(matte.data[63]).toBeGreaterThan(1 - 1e-6);
  });

  it('returns a new array and leaves the logits untouched', () => {
    const logits = Float32Array.from([1, 2, 3, 4]);
    const matte = logitsToMatte(logits, 2);
    expect(matte.data).not.toBe(logits);
    expect(Array.from(logits)).toEqual([1, 2, 3, 4]);
  });

  it('rejects mismatched lengths and invalid sizes', () => {
    expect(() => logitsToMatte(new Float32Array(3), 2)).toThrow(RangeError);
    expect(() => logitsToMatte(new Float32Array(0), 0)).toThrow(RangeError);
  });
});
