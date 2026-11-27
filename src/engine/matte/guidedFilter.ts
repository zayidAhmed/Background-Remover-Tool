import { boxFilter } from './boxFilter';
import { resizeFloatBilinear, resizeRgbaArea } from './resample';
import { assertDimensions, type Matte, type RgbaImage } from '../types';

/**
 * Edge-aware matte refinement with the colour guided filter (He, Sun & Tang 2013) and its
 * fast variant (He & Sun 2015): the linear coefficients are solved at a reduced resolution,
 * then bilinearly upsampled and applied to the full-resolution guide, so edges snap to the
 * guide's colour edges while the cost stays bounded for very large images.
 */

export interface GuidedUpsampleOptions {
  /** Window radius in OUTPUT (guide) pixels. 0 => plain bilinear upsample. */
  radius: number;
  /** Regularisation epsilon on [0,1] intensities (typical 1e-4..1e-2). */
  epsilon: number;
  /** Coefficients are computed at most at this long side (default 2048), then upsampled. */
  maxCoefficientSize?: number;
}

/**
 * Window-averaged guided-filter coefficients (the `mean_a` / `mean_b` planes of the paper)
 * on a `width`×`height` grid. The filtered value at a guide pixel is
 * `q = aR·R + aG·G + aB·B + b` with R, G, B in [0, 1].
 */
export interface GuidedCoefficients {
  readonly width: number;
  readonly height: number;
  readonly aR: Float32Array;
  readonly aG: Float32Array;
  readonly aB: Float32Array;
  readonly b: Float32Array;
}

/** Default long side, in pixels, at which `guidedUpsample` solves the coefficients. */
export const DEFAULT_MAX_COEFFICIENT_SIZE = 2048;

/** Floor applied to epsilon so flat guide regions keep a well-conditioned 3×3 system. */
const MIN_EPSILON = 1e-8;
const INV_255 = 1 / 255;
const INV_255_SQ = 1 / (255 * 255);

/**
 * Upsamples `matte` (any size, typically 1024x1024 or 512x512, possibly a different aspect
 * ratio than the guide) to the guide's size, snapping edges to the guide's colour edges.
 * Output values clamped to [0,1]. Inputs never mutated.
 *
 * Memory: peaks at about 18 Float32 planes at coefficient resolution (≤ `maxCoefficientSize`
 * long side) plus the single full-resolution output plane; no other full-resolution planes.
 *
 * @throws RangeError on invalid dimensions, buffer lengths or options.
 */
export function guidedUpsample(
  guide: RgbaImage,
  matte: Matte,
  options: GuidedUpsampleOptions,
): Matte {
  validateRgba(guide, 'guide');
  validateMatte(matte, 'matte');
  validateRadius(options.radius);
  validateEpsilon(options.epsilon);
  const maxSize = options.maxCoefficientSize ?? DEFAULT_MAX_COEFFICIENT_SIZE;
  if (!Number.isFinite(maxSize) || maxSize < 1) {
    throw new RangeError(`guidedUpsample: invalid maxCoefficientSize ${maxSize}`);
  }

  const { width, height } = guide;
  if (options.radius <= 0) {
    const data = resizeFloatBilinear(matte.data, matte.width, matte.height, width, height);
    return { width, height, data: clampToUnitInPlace(data) };
  }

  const scale = Math.min(1, maxSize / Math.max(width, height));
  const lowW = Math.max(1, Math.round(width * scale));
  const lowH = Math.max(1, Math.round(height * scale));
  const guideLow = lowW === width && lowH === height ? guide : resizeRgbaArea(guide, lowW, lowH);
  const matteLow =
    matte.width === lowW && matte.height === lowH
      ? matte.data
      : resizeFloatBilinear(matte.data, matte.width, matte.height, lowW, lowH);
  const radiusLow = Math.max(1, Math.round(options.radius * scale));

  const coefficients = computeGuidedCoefficients(guideLow, matteLow, radiusLow, options.epsilon);
  return applyGuidedCoefficients(guide, coefficients);
}

/**
 * Full-resolution colour guided filter: filters `input` (same size as guide) using the RGB
 * guide. Used for small regions such as brush strokes. The radius is rounded to whole
 * pixels; a rounded radius of 0 returns a copy of the input. Output clamped to [0, 1].
 *
 * @throws RangeError on a size mismatch or invalid radius/epsilon.
 */
export function guidedFilterColor(
  guide: RgbaImage,
  input: Matte,
  radius: number,
  epsilon: number,
): Matte {
  validateRgba(guide, 'guide');
  validateMatte(input, 'input');
  if (guide.width !== input.width || guide.height !== input.height) {
    throw new RangeError(
      `guidedFilterColor: guide ${guide.width}×${guide.height} != input ${input.width}×${input.height}`,
    );
  }
  validateRadius(radius);
  validateEpsilon(epsilon);

  const r = Math.round(radius);
  if (r < 1) {
    return {
      width: input.width,
      height: input.height,
      data: clampToUnitInPlace(new Float32Array(input.data)),
    };
  }
  return applyGuidedCoefficients(guide, computeGuidedCoefficients(guide, input.data, r, epsilon));
}

/**
 * Solves the colour guided filter at the guide's resolution and returns the window-averaged
 * coefficients: per window, `a = (Σ + εU)⁻¹·cov(I, p)` (closed-form 3×3 inverse) and
 * `b = mean_p − a·mean_I`, then both are box-averaged with the same radius.
 *
 * @param guide RGB guide (alpha ignored).
 * @param input Scalar field to filter, `guide.width × guide.height` values.
 * @param radius Integer window radius ≥ 1.
 * @param epsilon Regularisation ≥ 0 on [0, 1] intensities (floored at 1e-8).
 * @throws RangeError on invalid arguments.
 */
export function computeGuidedCoefficients(
  guide: RgbaImage,
  input: Float32Array,
  radius: number,
  epsilon: number,
): GuidedCoefficients {
  validateRgba(guide, 'guide');
  const { width, height } = guide;
  if (input.length !== width * height) {
    throw new RangeError(
      `computeGuidedCoefficients: input length ${input.length} != ${width}×${height}`,
    );
  }
  if (!Number.isInteger(radius) || radius < 1) {
    throw new RangeError(`computeGuidedCoefficients: radius must be an integer ≥ 1, got ${radius}`);
  }
  validateEpsilon(epsilon);

  const linear = solveLinearCoefficients(
    computeWindowStats(guide, input, radius),
    Math.max(epsilon, MIN_EPSILON),
  );
  const box = (plane: Float32Array): Float32Array => boxFilter(plane, width, height, radius);
  return {
    width,
    height,
    aR: box(linear.aR),
    aG: box(linear.aG),
    aB: box(linear.aB),
    b: box(linear.b),
  };
}

/**
 * Applies guided-filter coefficients to a guide of any size: the coefficient planes are
 * bilinearly resampled to the guide's size (pixel-centre alignment, as `resizeFloatBilinear`)
 * and `q = a·I + b` is evaluated per pixel, clamped to [0, 1] (NaN maps to 0).
 *
 * Streams row by row: only two interpolated coefficient rows are kept, so the single
 * full-resolution allocation is the output plane.
 *
 * @throws RangeError when the guide or coefficient buffers are inconsistent.
 */
export function applyGuidedCoefficients(guide: RgbaImage, coefficients: GuidedCoefficients): Matte {
  validateRgba(guide, 'guide');
  validateCoefficients(coefficients);
  const { width, height, data: pixels } = guide;
  const out = new Float32Array(width * height);
  const cols = axisSamples(coefficients.width, width);
  const rows = axisSamples(coefficients.height, height);

  let top = new Float32Array(width * 4);
  let bottom = new Float32Array(width * 4);
  let topRow = -1;
  let bottomRow = -1;
  for (let y = 0; y < height; y++) {
    const y0 = rows.i0[y] as number;
    const y1 = rows.i1[y] as number;
    if (topRow !== y0) {
      if (bottomRow === y0) {
        const previousTop = top;
        top = bottom;
        bottom = previousTop;
        bottomRow = topRow;
      } else {
        fillCoefficientRow(top, coefficients, y0, cols);
      }
      topRow = y0;
    }
    if (bottomRow !== y1) {
      fillCoefficientRow(bottom, coefficients, y1, cols);
      bottomRow = y1;
    }
    writeOutputRow(out, pixels, y * width, width, top, bottom, rows.f[y] as number);
  }
  return { width, height, data: out };
}

/** Box means of the guide channels, the input, and their second-order products. */
interface WindowStats {
  readonly meanR: Float32Array;
  readonly meanG: Float32Array;
  readonly meanB: Float32Array;
  readonly meanP: Float32Array;
  readonly rr: Float32Array;
  readonly rg: Float32Array;
  readonly rb: Float32Array;
  readonly gg: Float32Array;
  readonly gb: Float32Array;
  readonly bb: Float32Array;
  readonly rp: Float32Array;
  readonly gp: Float32Array;
  readonly bp: Float32Array;
}

/** Per-window linear model `q = a·I + b` before window averaging. */
interface LinearCoefficients {
  readonly aR: Float32Array;
  readonly aG: Float32Array;
  readonly aB: Float32Array;
  readonly b: Float32Array;
}

function computeWindowStats(guide: RgbaImage, p: Float32Array, radius: number): WindowStats {
  const { width, height, data: px } = guide;
  // One scratch plane is refilled for every product; boxFilter returns a fresh array each time.
  const scratch = new Float32Array(width * height);
  const box = (plane: Float32Array): Float32Array => boxFilter(plane, width, height, radius);
  return {
    meanR: box(fillChannel(scratch, px, 0)),
    meanG: box(fillChannel(scratch, px, 1)),
    meanB: box(fillChannel(scratch, px, 2)),
    meanP: box(p),
    rr: box(fillChannelProduct(scratch, px, 0, 0)),
    rg: box(fillChannelProduct(scratch, px, 0, 1)),
    rb: box(fillChannelProduct(scratch, px, 0, 2)),
    gg: box(fillChannelProduct(scratch, px, 1, 1)),
    gb: box(fillChannelProduct(scratch, px, 1, 2)),
    bb: box(fillChannelProduct(scratch, px, 2, 2)),
    rp: box(fillChannelTimes(scratch, px, 0, p)),
    gp: box(fillChannelTimes(scratch, px, 1, p)),
    bp: box(fillChannelTimes(scratch, px, 2, p)),
  };
}

function fillChannel(dst: Float32Array, px: Uint8ClampedArray, c: number): Float32Array {
  for (let i = 0, o = c; i < dst.length; i++, o += 4) dst[i] = (px[o] as number) * INV_255;
  return dst;
}

function fillChannelProduct(
  dst: Float32Array,
  px: Uint8ClampedArray,
  c: number,
  d: number,
): Float32Array {
  for (let i = 0, o = 0; i < dst.length; i++, o += 4) {
    dst[i] = (px[o + c] as number) * (px[o + d] as number) * INV_255_SQ;
  }
  return dst;
}

function fillChannelTimes(
  dst: Float32Array,
  px: Uint8ClampedArray,
  c: number,
  p: Float32Array,
): Float32Array {
  for (let i = 0, o = c; i < dst.length; i++, o += 4)
    dst[i] = (px[o] as number) * INV_255 * (p[i] as number);
  return dst;
}

/**
 * Solves `(Σ + εU) a = cov(I, p)` per pixel with the closed-form inverse of the symmetric
 * 3×3 matrix. To bound memory the results are written over the `rp`/`gp`/`bp`/`meanP`
 * planes of `stats` (owned by the caller's scope, never user input): each pixel reads all
 * of its own statistics before overwriting its own index, so the aliasing is safe.
 */
function solveLinearCoefficients(stats: WindowStats, epsilon: number): LinearCoefficients {
  const { meanR, meanG, meanB, meanP, rr, rg, rb, gg, gb, bb, rp, gp, bp } = stats;
  const n = meanP.length;
  for (let i = 0; i < n; i++) {
    const mr = meanR[i] as number;
    const mg = meanG[i] as number;
    const mb = meanB[i] as number;
    const mp = meanP[i] as number;
    const vrr = Math.max(0, (rr[i] as number) - mr * mr) + epsilon;
    const vrg = (rg[i] as number) - mr * mg;
    const vrb = (rb[i] as number) - mr * mb;
    const vgg = Math.max(0, (gg[i] as number) - mg * mg) + epsilon;
    const vgb = (gb[i] as number) - mg * mb;
    const vbb = Math.max(0, (bb[i] as number) - mb * mb) + epsilon;
    const cr = (rp[i] as number) - mr * mp;
    const cg = (gp[i] as number) - mg * mp;
    const cb = (bp[i] as number) - mb * mp;

    const i00 = vgg * vbb - vgb * vgb;
    const i01 = vrb * vgb - vrg * vbb;
    const i02 = vrg * vgb - vrb * vgg;
    const i11 = vrr * vbb - vrb * vrb;
    const i12 = vrg * vrb - vrr * vgb;
    const i22 = vrr * vgg - vrg * vrg;
    const det = vrr * i00 + vrg * i01 + vrb * i02;

    let ar = 0;
    let ag = 0;
    let ab = 0;
    if (det > 0) {
      const invDet = 1 / det;
      ar = (i00 * cr + i01 * cg + i02 * cb) * invDet;
      ag = (i01 * cr + i11 * cg + i12 * cb) * invDet;
      ab = (i02 * cr + i12 * cg + i22 * cb) * invDet;
    }
    rp[i] = ar;
    gp[i] = ag;
    bp[i] = ab;
    meanP[i] = mp - ar * mr - ag * mg - ab * mb;
  }
  return { aR: rp, aG: gp, aB: bp, b: meanP };
}

/** Source indices and blend weights for a bilinear resample along one axis. */
interface AxisSamples {
  readonly i0: Int32Array;
  readonly i1: Int32Array;
  readonly f: Float32Array;
}

/** Pixel-centre aligned sample positions, identical to `resizeFloatBilinear`. */
function axisSamples(srcSize: number, dstSize: number): AxisSamples {
  const i0 = new Int32Array(dstSize);
  const i1 = new Int32Array(dstSize);
  const f = new Float32Array(dstSize);
  const scale = srcSize / dstSize;
  for (let d = 0; d < dstSize; d++) {
    const s = Math.min(Math.max((d + 0.5) * scale - 0.5, 0), srcSize - 1);
    const s0 = Math.floor(s);
    i0[d] = s0;
    i1[d] = Math.min(s0 + 1, srcSize - 1);
    f[d] = s - s0;
  }
  return { i0, i1, f };
}

/** Horizontally interpolates coefficient row `sy` into `dst` as interleaved [aR, aG, aB, b]. */
function fillCoefficientRow(
  dst: Float32Array,
  c: GuidedCoefficients,
  sy: number,
  cols: AxisSamples,
): void {
  const { aR, aG, aB, b } = c;
  const base = sy * c.width;
  const n = cols.f.length;
  for (let x = 0, o = 0; x < n; x++, o += 4) {
    const s0 = base + (cols.i0[x] as number);
    const s1 = base + (cols.i1[x] as number);
    const f = cols.f[x] as number;
    const g = 1 - f;
    dst[o] = (aR[s0] as number) * g + (aR[s1] as number) * f;
    dst[o + 1] = (aG[s0] as number) * g + (aG[s1] as number) * f;
    dst[o + 2] = (aB[s0] as number) * g + (aB[s1] as number) * f;
    dst[o + 3] = (b[s0] as number) * g + (b[s1] as number) * f;
  }
}

/** Blends two interpolated coefficient rows vertically and writes clamped `q = a·I + b`. */
function writeOutputRow(
  out: Float32Array,
  px: Uint8ClampedArray,
  start: number,
  width: number,
  top: Float32Array,
  bottom: Float32Array,
  fy: number,
): void {
  const wt = 1 - fy;
  for (let x = 0, o = 0, p = start * 4; x < width; x++, o += 4, p += 4) {
    const ar = (top[o] as number) * wt + (bottom[o] as number) * fy;
    const ag = (top[o + 1] as number) * wt + (bottom[o + 1] as number) * fy;
    const ab = (top[o + 2] as number) * wt + (bottom[o + 2] as number) * fy;
    const b = (top[o + 3] as number) * wt + (bottom[o + 3] as number) * fy;
    const q =
      (ar * (px[p] as number) + ag * (px[p + 1] as number) + ab * (px[p + 2] as number)) * INV_255 +
      b;
    out[start + x] = q > 0 ? (q < 1 ? q : 1) : 0;
  }
}

/** Clamps a freshly allocated buffer to [0, 1] in place (NaN maps to 0) and returns it. */
function clampToUnitInPlace(values: Float32Array): Float32Array {
  for (let i = 0; i < values.length; i++) {
    const v = values[i] as number;
    values[i] = v > 0 ? (v < 1 ? v : 1) : 0;
  }
  return values;
}

function validateRgba(image: RgbaImage, name: string): void {
  assertDimensions(image.width, image.height);
  if (image.data.length !== image.width * image.height * 4) {
    throw new RangeError(
      `${name}: buffer length ${image.data.length} != ${image.width}×${image.height}×4`,
    );
  }
}

function validateMatte(matte: Matte, name: string): void {
  assertDimensions(matte.width, matte.height);
  if (matte.data.length !== matte.width * matte.height) {
    throw new RangeError(
      `${name}: buffer length ${matte.data.length} != ${matte.width}×${matte.height}`,
    );
  }
}

function validateCoefficients(c: GuidedCoefficients): void {
  assertDimensions(c.width, c.height);
  const n = c.width * c.height;
  for (const plane of [c.aR, c.aG, c.aB, c.b]) {
    if (plane.length !== n) {
      throw new RangeError(`coefficients: plane length ${plane.length} != ${c.width}×${c.height}`);
    }
  }
}

function validateRadius(radius: number): void {
  if (!Number.isFinite(radius) || radius < 0)
    throw new RangeError(`guided filter: invalid radius ${radius}`);
}

function validateEpsilon(epsilon: number): void {
  if (!Number.isFinite(epsilon) || epsilon < 0) {
    throw new RangeError(`guided filter: invalid epsilon ${epsilon}`);
  }
}
