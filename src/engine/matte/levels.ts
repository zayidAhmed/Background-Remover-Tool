import type { Matte } from '../types';

/**
 * Numerically stable logistic sigmoid of model logits.
 *
 * Uses `1 / (1 + e^-x)` for x >= 0 and `e^x / (1 + e^x)` for x < 0 so `exp` never
 * overflows (±1000 and ±Infinity map cleanly to 1 and 0). NaN logits map to 0
 * (fully transparent) so the result is always a valid alpha in [0, 1].
 *
 * @param logits Raw model outputs; never modified.
 * @returns A new array of values in [0, 1], same length as `logits`.
 */
export function sigmoid(logits: Float32Array): Float32Array {
  const out = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i++) {
    const x = logits[i] as number;
    if (x >= 0) {
      out[i] = 1 / (1 + Math.exp(-x));
    } else if (x < 0) {
      const e = Math.exp(x);
      out[i] = e / (1 + e);
    }
    // NaN fails both comparisons and keeps the zero-initialised value.
  }
  return out;
}

/**
 * Haze cleanup curve. Alpha at or below `low` becomes 0, alpha at or above `high`
 * becomes 1, and values in between follow a smoothstep `t²(3 − 2t)` with
 * `t = (alpha − low) / (high − low)`, so the curve is symmetric about the midpoint.
 *
 * Special cases: `low = 0` and `high = 1` returns an exact copy; `low >= high` is a
 * hard threshold at `low` (alpha <= low → 0, otherwise 1).
 *
 * @param matte Input matte; never modified.
 * @param low Lower level in alpha units (typically 0..1).
 * @param high Upper level in alpha units (typically 0..1).
 * @returns A new matte with the same dimensions.
 * @throws RangeError if a level is not finite or the matte buffer is malformed.
 */
export function applyLevels(matte: Matte, low: number, high: number): Matte {
  assertMatteBuffer(matte, 'applyLevels');
  if (!Number.isFinite(low) || !Number.isFinite(high)) {
    throw new RangeError(`applyLevels: levels must be finite (low=${low}, high=${high})`);
  }
  const { width, height, data } = matte;
  if (low === 0 && high === 1) return { width, height, data: new Float32Array(data) };

  // Compare in float32 precision so a pixel stored exactly at a level (e.g. 0.2f,
  // which is slightly above the double 0.2) lands on the documented side.
  const lo = Math.fround(low);
  const hi = Math.fround(high);
  const out = new Float32Array(data.length);
  if (lo >= hi) {
    for (let i = 0; i < data.length; i++) out[i] = (data[i] as number) > lo ? 1 : 0;
    return { width, height, data: out };
  }

  const scale = 1 / (hi - lo);
  for (let i = 0; i < data.length; i++) {
    const a = data[i] as number;
    if (a <= lo) continue;
    if (a >= hi) {
      out[i] = 1;
      continue;
    }
    const t = (a - lo) * scale;
    out[i] = t * t * (3 - 2 * t);
  }
  return { width, height, data: out };
}

function assertMatteBuffer(matte: Matte, fn: string): void {
  if (matte.data.length !== matte.width * matte.height) {
    throw new RangeError(
      `${fn}: buffer length ${matte.data.length} != ${matte.width}×${matte.height}`,
    );
  }
}
