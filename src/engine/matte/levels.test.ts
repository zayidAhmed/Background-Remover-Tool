import { describe, expect, it } from 'vitest';
import type { Matte } from '../types';
import { applyLevels, sigmoid } from './levels';

function matteOf(values: readonly number[], width = values.length, height = 1): Matte {
  return { width, height, data: Float32Array.from(values) };
}

function smoothstep(t: number): number {
  return t * t * (3 - 2 * t);
}

describe('sigmoid', () => {
  it('matches 1 / (1 + e^-x) for ordinary logits', () => {
    const logits = Float32Array.from([-10, -3, -1, -0.25, 0, 0.5, 1, 3, 10, 20]);
    const out = sigmoid(logits);
    expect(out).toBeInstanceOf(Float32Array);
    expect(out.length).toBe(logits.length);
    logits.forEach((x, i) => {
      expect(out[i]).toBeCloseTo(1 / (1 + Math.exp(-x)), 6);
    });
  });

  it('does not overflow at +/-1000 or at infinities', () => {
    const out = sigmoid(Float32Array.from([1000, -1000, Infinity, -Infinity]));
    expect(Array.from(out)).toEqual([1, 0, 1, 0]);
    for (const v of out) expect(Number.isFinite(v)).toBe(true);
  });

  it('maps NaN logits to fully transparent so output stays inside [0, 1]', () => {
    const out = sigmoid(Float32Array.from([Number.NaN, 0]));
    expect(out[0]).toBe(0);
    expect(out[1]).toBeCloseTo(0.5, 7);
  });

  it('returns a new array and leaves the input unmodified', () => {
    const logits = Float32Array.from([-2, 0, 2]);
    const before = Array.from(logits);
    const out = sigmoid(logits);
    expect(out).not.toBe(logits);
    expect(Array.from(logits)).toEqual(before);
  });

  it('handles an empty array', () => {
    expect(sigmoid(new Float32Array(0)).length).toBe(0);
  });
});

describe('applyLevels', () => {
  it('clips at or below low to 0 and at or above high to 1', () => {
    const out = applyLevels(matteOf([0, 0.1, 0.2, 0.8, 0.9, 1]), 0.2, 0.8);
    expect(Array.from(out.data)).toEqual([0, 0, 0, 1, 1, 1]);
  });

  it('applies a smoothstep between low and high with 0.5 at the midpoint', () => {
    const low = 0.2;
    const high = 0.8;
    const out = applyLevels(matteOf([0.5, 0.35, 0.65, 0.3]), low, high);
    expect(out.data[0]).toBeCloseTo(0.5, 6);
    expect(out.data[1]).toBeCloseTo(smoothstep(0.25), 6);
    expect(out.data[2]).toBeCloseTo(smoothstep(0.75), 6);
    expect(out.data[3]).toBeCloseTo(smoothstep((0.3 - low) / (high - low)), 6);
    // Symmetric curve: f(low + d) + f(high - d) = 1.
    expect((out.data[1] as number) + (out.data[2] as number)).toBeCloseTo(1, 6);
  });

  it('is monotonic non-decreasing', () => {
    const values = Array.from({ length: 101 }, (_, i) => i / 100);
    const out = applyLevels(matteOf(values), 0.04, 0.96);
    for (let i = 1; i < out.data.length; i++) {
      expect(out.data[i] as number).toBeGreaterThanOrEqual(out.data[i - 1] as number);
    }
  });

  it('returns an exact copy for low = 0 and high = 1', () => {
    const input = matteOf([0, 0.123, 0.5, 0.987, 1, 0.3], 3, 2);
    const out = applyLevels(input, 0, 1);
    expect(out).not.toBe(input);
    expect(out.data).not.toBe(input.data);
    expect(out.width).toBe(3);
    expect(out.height).toBe(2);
    expect(Array.from(out.data)).toEqual(Array.from(input.data));
  });

  it('hard-thresholds at low when low >= high', () => {
    const equal = applyLevels(matteOf([0.2, 0.5, 0.5001, 0.9]), 0.5, 0.5);
    expect(Array.from(equal.data)).toEqual([0, 0, 1, 1]);
    const inverted = applyLevels(matteOf([0.2, 0.5, 0.7, 0.71, 1]), 0.7, 0.3);
    expect(Array.from(inverted.data)).toEqual([0, 0, 0, 1, 1]);
  });

  it('preserves dimensions and leaves the input unmodified', () => {
    const input = matteOf([0.1, 0.4, 0.6, 0.9], 2, 2);
    const before = Array.from(input.data);
    const out = applyLevels(input, 0.3, 0.7);
    expect(out.width).toBe(2);
    expect(out.height).toBe(2);
    expect(out.data).not.toBe(input.data);
    expect(Array.from(input.data)).toEqual(before);
  });

  it('rejects non-finite levels and malformed mattes', () => {
    const input = matteOf([0.5]);
    expect(() => applyLevels(input, Number.NaN, 1)).toThrow(RangeError);
    expect(() => applyLevels(input, 0, Infinity)).toThrow(RangeError);
    const malformed: Matte = { width: 2, height: 2, data: new Float32Array(3) };
    expect(() => applyLevels(malformed, 0.1, 0.9)).toThrow(RangeError);
  });
});
