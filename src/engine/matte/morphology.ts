import type { Matte } from '../types';
import { boxFilter } from './boxFilter';

/** Number of box passes used to approximate a Gaussian in {@link featherMatte}. */
const FEATHER_BOX_PASSES = 3;

/**
 * Grayscale dilation (local max) with an exact disk structuring element
 * `{(dx, dy) : dx² + dy² <= r²}`. Out-of-bounds pixels are ignored.
 *
 * Row-span decomposition: for each `dy` in [-r, r] the disk row has half-width
 * `floor(sqrt(r² − dy²))`. A van Herk/Gil-Werman sliding max (O(1) per pixel) is
 * computed once per source row per distinct half-width and max-merged into the
 * 2r+1 output rows it covers. Cost O(N·r); memory is the output plane plus a few
 * row-sized scratch buffers.
 *
 * @param matte Input matte; never modified.
 * @param radius Disk radius in pixels; fractional values are truncated, r <= 0 copies.
 * @returns A new matte with the same dimensions.
 * @throws RangeError if `radius` is not finite or the matte buffer is malformed.
 */
export function dilate(matte: Matte, radius: number): Matte {
  return morph(matte, radius, false, 'dilate');
}

/**
 * Grayscale erosion (local min) with the same exact disk as {@link dilate}.
 * Implemented as `−dilate(−f)`, which is exact in floating point.
 *
 * @param matte Input matte; never modified.
 * @param radius Disk radius in pixels; fractional values are truncated, r <= 0 copies.
 * @returns A new matte with the same dimensions.
 * @throws RangeError if `radius` is not finite or the matte buffer is malformed.
 */
export function erode(matte: Matte, radius: number): Matte {
  return morph(matte, radius, true, 'erode');
}

/**
 * Edge shift: positive `pixels` grows the subject (dilate), negative shrinks it
 * (erode). Fractional amounts blend linearly between the floor and ceil radii so a
 * slider feels continuous. Soft edges are preserved because the morphology is
 * grayscale. 0 returns a copy.
 *
 * @param matte Input matte; never modified.
 * @param pixels Signed shift in pixels.
 * @returns A new matte with the same dimensions.
 * @throws RangeError if `pixels` is not finite or the matte buffer is malformed.
 */
export function shiftEdge(matte: Matte, pixels: number): Matte {
  assertMatteBuffer(matte, 'shiftEdge');
  assertFinite(pixels, 'shiftEdge', 'pixels');
  const op = pixels > 0 ? dilate : erode;
  const amount = Math.abs(pixels);
  const lower = Math.floor(amount);
  const fraction = amount - lower;
  const base = op(matte, lower);
  if (fraction === 0) return base;

  const next = op(matte, lower + 1).data;
  // `base.data` was freshly allocated above, so blending into it is safe.
  const blended = base.data;
  for (let i = 0; i < blended.length; i++) {
    const a = blended[i] as number;
    blended[i] = a + fraction * ((next[i] as number) - a);
  }
  return base;
}

/**
 * Gaussian feather with standard deviation `radius / 2`, approximated by three
 * successive edge-normalised box filters with Kovesi's boxes-for-Gauss widths.
 * The result is clamped to [0, 1]. radius <= 0 returns a copy.
 *
 * @param matte Input matte; never modified.
 * @param radius Feather radius in pixels.
 * @returns A new matte with the same dimensions.
 * @throws RangeError if `radius` is not finite or the matte buffer is malformed.
 */
export function featherMatte(matte: Matte, radius: number): Matte {
  assertMatteBuffer(matte, 'featherMatte');
  assertFinite(radius, 'featherMatte', 'radius');
  const { width, height, data } = matte;
  if (radius <= 0) return { width, height, data: new Float32Array(data) };

  let current = data;
  for (const r of boxRadiiForGaussian(radius / 2, FEATHER_BOX_PASSES)) {
    current = boxFilter(current, width, height, r);
  }
  const out = current === data ? new Float32Array(data) : current;
  for (let i = 0; i < out.length; i++) {
    const v = out[i] as number;
    if (v < 0) out[i] = 0;
    else if (v > 1) out[i] = 1;
  }
  return { width, height, data: out };
}

/**
 * Box radii whose successive application approximates a Gaussian of standard
 * deviation `sigma` (Kovesi, "Fast Almost-Gaussian Filtering", 2010).
 *
 * @param sigma Target standard deviation in pixels (> 0).
 * @param passes Number of box passes (>= 1).
 * @returns `passes` integer radii; box width is `2r + 1`.
 */
export function boxRadiiForGaussian(sigma: number, passes: number): number[] {
  const variance12 = 12 * sigma * sigma;
  const ideal = Math.sqrt(variance12 / passes + 1);
  let lower = Math.floor(ideal);
  if (lower % 2 === 0) lower -= 1;
  const upper = lower + 2;
  const idealCount =
    (variance12 - passes * lower * lower - 4 * passes * lower - 3 * passes) / (-4 * lower - 4);
  const lowerCount = Math.min(Math.max(Math.round(idealCount), 0), passes);
  return Array.from({ length: passes }, (_, i) => ((i < lowerCount ? lower : upper) - 1) / 2);
}

/** Output rows sharing one horizontal half-width of the disk. */
interface SpanGroup {
  readonly halfWidth: number;
  /** Non-negative |dy| values whose disk row has this half-width. */
  readonly offsets: readonly number[];
}

/** Reusable row buffers for the van Herk/Gil-Werman sliding max. */
interface SlidingScratch {
  readonly padded: Float32Array;
  readonly forward: Float32Array;
  readonly backward: Float32Array;
  readonly out: Float32Array;
}

function morph(matte: Matte, radius: number, negate: boolean, fn: string): Matte {
  assertMatteBuffer(matte, fn);
  assertFinite(radius, fn, 'radius');
  const { width: w, height: h, data } = matte;
  // Any radius >= the image diagonal covers every in-image offset, so clamping is exact
  // and keeps r² and the number of span groups bounded.
  const r = Math.min(Math.floor(radius), Math.ceil(Math.hypot(w, h)));
  if (r <= 0) return { width: w, height: h, data: new Float32Array(data) };
  return { width: w, height: h, data: diskMax(data, w, h, r, negate) };
}

function diskMax(
  src: Float32Array,
  w: number,
  h: number,
  r: number,
  negate: boolean,
): Float32Array {
  const out = new Float32Array(w * h).fill(-Infinity);
  const groups = spanGroups(r, w, h);
  const scratch = createScratch(w, groups[0]?.halfWidth ?? 0);
  const negated = negate ? new Float32Array(w) : null;

  for (let sy = 0; sy < h; sy++) {
    let row = src.subarray(sy * w, sy * w + w);
    if (negated) {
      for (let x = 0; x < w; x++) negated[x] = -(row[x] as number);
      row = negated;
    }
    for (const group of groups) {
      if (!groupReachesImage(group, sy, h)) continue;
      const maxed = slidingMax(row, group.halfWidth, scratch);
      for (const dy of group.offsets) {
        if (sy - dy >= 0) maxInto(out, (sy - dy) * w, maxed);
        if (dy !== 0 && sy + dy < h) maxInto(out, (sy + dy) * w, maxed);
      }
    }
  }
  if (negate) for (let i = 0; i < out.length; i++) out[i] = -(out[i] as number);
  return out;
}

/** Groups |dy| = 0..min(r, h−1) by disk half-width (non-increasing in |dy|). */
function spanGroups(r: number, w: number, h: number): SpanGroup[] {
  const groups: { halfWidth: number; offsets: number[] }[] = [];
  const maxDy = Math.min(r, h - 1);
  for (let dy = 0; dy <= maxDy; dy++) {
    const halfWidth = Math.min(isqrt(r * r - dy * dy), w - 1);
    const last = groups[groups.length - 1];
    if (last && last.halfWidth === halfWidth) last.offsets.push(dy);
    else groups.push({ halfWidth, offsets: [dy] });
  }
  return groups;
}

function groupReachesImage(group: SpanGroup, sy: number, h: number): boolean {
  for (const dy of group.offsets) if (sy - dy >= 0 || sy + dy < h) return true;
  return false;
}

/** Exact integer square root floor(sqrt(n)) for non-negative safe integers. */
function isqrt(n: number): number {
  let k = Math.floor(Math.sqrt(n));
  while (k * k > n) k -= 1;
  while ((k + 1) * (k + 1) <= n) k += 1;
  return k;
}

function createScratch(w: number, maxHalfWidth: number): SlidingScratch {
  const length = w + 2 * maxHalfWidth;
  return {
    padded: new Float32Array(length),
    forward: new Float32Array(length),
    backward: new Float32Array(length),
    out: new Float32Array(w),
  };
}

/**
 * Max over [x − hw, x + hw] for every x (out-of-bounds ignored) using van
 * Herk/Gil-Werman: per-block prefix and suffix maxima, then one comparison per pixel.
 * Returns `row` itself for hw = 0, otherwise `scratch.out` (overwritten next call).
 */
function slidingMax(row: Float32Array, hw: number, scratch: SlidingScratch): Float32Array {
  if (hw === 0) return row;
  const w = row.length;
  const k = 2 * hw + 1;
  const length = w + 2 * hw;
  const { padded, forward, backward, out } = scratch;
  padded.fill(-Infinity, 0, hw);
  padded.set(row, hw);
  padded.fill(-Infinity, hw + w, length);

  for (let start = 0; start < length; start += k) {
    const end = Math.min(start + k, length);
    let m = -Infinity;
    for (let i = start; i < end; i++) {
      const v = padded[i] as number;
      if (v > m) m = v;
      forward[i] = m;
    }
    m = -Infinity;
    for (let i = end - 1; i >= start; i--) {
      const v = padded[i] as number;
      if (v > m) m = v;
      backward[i] = m;
    }
  }
  for (let x = 0; x < w; x++) {
    const a = backward[x] as number;
    const b = forward[x + k - 1] as number;
    out[x] = a > b ? a : b;
  }
  return out;
}

function maxInto(target: Float32Array, offset: number, values: Float32Array): void {
  for (let x = 0; x < values.length; x++) {
    const v = values[x] as number;
    if (v > (target[offset + x] as number)) target[offset + x] = v;
  }
}

function assertFinite(value: number, fn: string, name: string): void {
  if (!Number.isFinite(value)) throw new RangeError(`${fn}: ${name} must be finite, got ${value}`);
}

function assertMatteBuffer(matte: Matte, fn: string): void {
  if (matte.data.length !== matte.width * matte.height) {
    throw new RangeError(
      `${fn}: buffer length ${matte.data.length} != ${matte.width}×${matte.height}`,
    );
  }
}
