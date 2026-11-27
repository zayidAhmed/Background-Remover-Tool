/**
 * Foreground colour estimation ("colour decontamination") with Blur-Fusion:
 * Forte & Pitié, "Approximate Fast Foreground Colour Estimation", ICIP 2021.
 *
 *   blur_fusion(I, F, B, a, r):
 *     bF = blur(F·a) / (blur(a) + ε);  bB = blur(B·(1−a)) / ((1 − blur(a)) + ε)
 *     F' = clip(bF + a·(I − a·bF − (1−a)·bB), 0, 1)
 *   F1, bB1 = blur_fusion(I, I, I, a, large);  F2 = blur_fusion(I, F1, bB1, a, small)
 *
 * Memory stays bounded for very large images (≈50 MP):
 * - Pass 1 is low-frequency, so its maps (bF1, bB1) are computed at a reduced resolution
 *   (long side ≤ 1024) from area-averaged sums and sampled bilinearly on demand.
 * - Pass 2 runs in horizontal strips with a halo of its radius. Inside a strip the window
 *   is streamed through a (2r+1)-row ring buffer, so scratch memory is O(r·width).
 * Only the output RGBA image is full resolution.
 */
import { boxFilter } from './boxFilter';
import { assertDimensions, createRgba, type Matte, type RgbaImage } from '../types';

/** Tuning knobs for {@link estimateForeground}. */
export interface ForegroundOptions {
  /** First-pass box width in pixels; default scales with image size: max(9, round(0.044 * longSide)). */
  largeWidth?: number;
  /** Second-pass box width; default max(3, round(0.003 * longSide)). */
  smallWidth?: number;
  /** Rows per processing strip for the full-resolution pass (default 256). Exposed for tests. */
  stripRows?: number;
}

const LOW_RES_MAX_SIDE = 1024;
const DEFAULT_STRIP_ROWS = 256;
const LARGE_WIDTH_FRACTION = 0.044;
const SMALL_WIDTH_FRACTION = 0.003;
const MIN_LARGE_WIDTH = 9;
const MIN_SMALL_WIDTH = 3;
const EPSILON = 1e-5;
/** Pass-1 sums: a, I·a (3 channels), I (3 channels). */
const PASS1_PLANES = 7;
/** Pass-1 maps sampled at full resolution: bF1 (3 channels), bB1 (3 channels). */
const MAP_PLANES = 6;
/** Pass-2 blurred quantities: a, F1·a (3 channels), bB1·(1−a) (3 channels). */
const PASS2_PLANES = 7;

interface ResolvedOptions {
  readonly largeRadius: number;
  readonly smallRadius: number;
  readonly stripRows: number;
}

/** Low-resolution pass-1 maps: planes are [bF1 r, g, b, bB1 r, g, b]. */
interface LowResMaps {
  readonly width: number;
  readonly height: number;
  readonly planes: readonly Float32Array[];
}

/** Per-axis area-average mapping: source index → destination index plus overlap weight. */
interface AreaAxis {
  readonly index: Int32Array;
  /** Weight given to `index`; the remainder (1 − weight) goes to `index + 1`. */
  readonly weight: Float32Array;
  /** Total weight received by each destination index. */
  readonly total: Float64Array;
}

/** Scratch state for the full-resolution pass, allocated once per call. */
interface Pass2Context {
  readonly image: RgbaImage;
  readonly alpha: Float32Array;
  readonly maps: LowResMaps;
  readonly radius: number;
  readonly ringSize: number;
  readonly x0: Int32Array;
  readonly x1: Int32Array;
  readonly fx: Float32Array;
  readonly invCount: Float32Array;
  readonly lowRow: Float32Array;
  readonly products: Float32Array;
  readonly ring: Float32Array;
  readonly sums: Float64Array;
}

/**
 * Returns an RGBA image the size of `image` whose RGB is the estimated clean foreground
 * colour and whose A is round(alpha*255). Where alpha == 1 the RGB equals the input exactly;
 * where alpha == 0 (invisible) the pixel is written as RGBA 0,0,0,0, which lets fully
 * opaque/transparent strips skip all work. Alpha outside [0, 1] is clamped, NaN counts as 0.
 * Inputs are never mutated.
 *
 * @throws RangeError when the matte size differs from the image, a buffer length does not
 *   match its dimensions, or an option is not a positive finite number (stripRows: integer).
 */
export function estimateForeground(
  image: RgbaImage,
  alpha: Matte,
  options: ForegroundOptions = {},
): RgbaImage {
  const { width, height } = image;
  assertInputs(image, alpha);
  const settings = resolveOptions(width, height, options);
  const out = createRgba(width, height);
  const stripCount = Math.ceil(height / settings.stripRows);
  const mixed = findMixedStrips(alpha.data, width, height, settings.stripRows, stripCount);
  // Pass 1 only runs when some strip has fractional alpha; otherwise the output is a pure copy/clear.
  const maps = mixed.includes(1)
    ? computeLowResMaps(image, alpha.data, settings.largeRadius)
    : null;
  const pass2 = maps ? createPass2Context(image, alpha.data, maps, settings.smallRadius) : null;

  for (let s = 0; s < stripCount; s++) {
    const y0 = s * settings.stripRows;
    const y1 = Math.min(height, y0 + settings.stripRows);
    if (pass2 && mixed[s] === 1) processMixedStrip(pass2, out.data, y0, y1);
    else writeOpaqueOrClear(image.data, alpha.data, out.data, y0 * width, y1 * width);
  }
  return out;
}

function assertInputs(image: RgbaImage, alpha: Matte): void {
  const { width, height } = image;
  assertDimensions(width, height);
  if (alpha.width !== width || alpha.height !== height) {
    throw new RangeError(
      `estimateForeground: matte ${alpha.width}×${alpha.height} does not match image ${width}×${height}`,
    );
  }
  if (image.data.length !== width * height * 4 || alpha.data.length !== width * height) {
    throw new RangeError(`estimateForeground: buffer lengths do not match ${width}×${height}`);
  }
}

function resolveOptions(
  width: number,
  height: number,
  options: ForegroundOptions,
): ResolvedOptions {
  const longSide = Math.max(width, height);
  const largeWidth =
    options.largeWidth ?? Math.max(MIN_LARGE_WIDTH, Math.round(LARGE_WIDTH_FRACTION * longSide));
  const smallWidth =
    options.smallWidth ?? Math.max(MIN_SMALL_WIDTH, Math.round(SMALL_WIDTH_FRACTION * longSide));
  const stripRows = options.stripRows ?? DEFAULT_STRIP_ROWS;
  assertBoxWidth('largeWidth', largeWidth);
  assertBoxWidth('smallWidth', smallWidth);
  if (!Number.isInteger(stripRows) || stripRows < 1) {
    throw new RangeError(
      `estimateForeground: stripRows must be a positive integer, got ${stripRows}`,
    );
  }
  return {
    largeRadius: Math.floor(largeWidth / 2),
    smallRadius: Math.floor(smallWidth / 2),
    stripRows,
  };
}

function assertBoxWidth(name: string, value: number): void {
  if (!Number.isFinite(value) || value < 1) {
    throw new RangeError(`estimateForeground: ${name} must be a finite number >= 1, got ${value}`);
  }
}

/** Alpha clamped to [0, 1]; NaN becomes 0. */
function readAlpha(v: number): number {
  return v > 0 ? (v < 1 ? v : 1) : 0;
}

/** Flags (1/0) strips whose rows contain at least one fractional alpha value. */
function findMixedStrips(
  alpha: Float32Array,
  width: number,
  height: number,
  stripRows: number,
  stripCount: number,
): Uint8Array {
  const mixed = new Uint8Array(stripCount);
  for (let s = 0; s < stripCount; s++) {
    const end = Math.min(height, (s + 1) * stripRows) * width;
    for (let i = s * stripRows * width; i < end; i++) {
      const v = alpha[i] as number;
      if (v > 0 && v < 1) {
        mixed[s] = 1;
        break;
      }
    }
  }
  return mixed;
}

/** Writes pixels [start, end) of a strip with no fractional alpha: copy where opaque, else clear. */
function writeOpaqueOrClear(
  src: Uint8ClampedArray,
  alpha: Float32Array,
  dst: Uint8ClampedArray,
  start: number,
  end: number,
): void {
  for (let i = start; i < end; i++) {
    if ((alpha[i] as number) >= 1) {
      const p = i * 4;
      dst[p] = src[p] as number;
      dst[p + 1] = src[p + 1] as number;
      dst[p + 2] = src[p + 2] as number;
      dst[p + 3] = 255;
    }
  }
}

// ---------------------------------------------------------------------------------------
// Pass 1: large blur at reduced resolution.
// ---------------------------------------------------------------------------------------

function computeLowResMaps(image: RgbaImage, alpha: Float32Array, radius: number): LowResMaps {
  const { width, height } = image;
  const scale = Math.min(1, LOW_RES_MAX_SIDE / Math.max(width, height));
  const lw = Math.max(1, Math.round(width * scale));
  const lh = Math.max(1, Math.round(height * scale));
  const lowRadius = radius === 0 ? 0 : Math.max(1, Math.round(radius * scale));
  const means = downscaleMeans(image, alpha, lw, lh);
  return { width: lw, height: lh, planes: blurLowRes(means, lw, lh, lowRadius) };
}

function areaAxis(srcLen: number, dstLen: number): AreaAxis {
  const scale = srcLen / dstLen;
  const index = new Int32Array(srcLen);
  const weight = new Float32Array(srcLen);
  const total = new Float64Array(dstLen);
  for (let i = 0; i < srcLen; i++) {
    let j = Math.min(Math.floor(i / scale), dstLen - 1);
    let boundary = (j + 1) * scale;
    if (boundary <= i && j + 1 < dstLen) {
      // Floating-point floor landed one cell early; the pixel starts in the next cell.
      j++;
      boundary = (j + 1) * scale;
    }
    const w0 = j + 1 >= dstLen || boundary >= i + 1 ? 1 : boundary - i;
    index[i] = j;
    weight[i] = w0;
    total[j] = (total[j] as number) + w0;
    if (w0 < 1) total[j + 1] = (total[j + 1] as number) + (1 - w0);
  }
  return { index, weight, total };
}

/** Streams the image once, area-averaging a, I·a and I into seven low-resolution planes. */
function downscaleMeans(
  image: RgbaImage,
  alpha: Float32Array,
  lw: number,
  lh: number,
): Float32Array[] {
  const { width, height } = image;
  const cols = areaAxis(width, lw);
  const rows = areaAxis(height, lh);
  const planes = Array.from({ length: PASS1_PLANES }, () => new Float32Array(lw * lh));
  const rowAcc = new Float32Array(PASS1_PLANES * lw);
  for (let y = 0; y < height; y++) {
    rowAcc.fill(0);
    accumulateRow(image.data, alpha, y * width, width, cols, rowAcc, lw);
    const j = rows.index[y] as number;
    const w0 = rows.weight[y] as number;
    addWeightedRow(planes, rowAcc, j * lw, w0, lw);
    if (w0 < 1) addWeightedRow(planes, rowAcc, (j + 1) * lw, 1 - w0, lw);
  }
  for (const plane of planes) {
    for (let j = 0; j < lh; j++) {
      const rowNorm = 1 / (rows.total[j] as number);
      for (let i = 0; i < lw; i++) {
        const k = j * lw + i;
        plane[k] = ((plane[k] as number) * rowNorm) / (cols.total[i] as number);
      }
    }
  }
  return planes;
}

function accumulateRow(
  data: Uint8ClampedArray,
  alpha: Float32Array,
  rowStart: number,
  width: number,
  cols: AreaAxis,
  acc: Float32Array,
  lw: number,
): void {
  for (let x = 0; x < width; x++) {
    const i = rowStart + x;
    const p = i * 4;
    const a = readAlpha(alpha[i] as number);
    const r = (data[p] as number) / 255;
    const g = (data[p + 1] as number) / 255;
    const b = (data[p + 2] as number) / 255;
    const j = cols.index[x] as number;
    const w0 = cols.weight[x] as number;
    addSample(acc, j, w0, a, r, g, b, lw);
    if (w0 < 1) addSample(acc, j + 1, 1 - w0, a, r, g, b, lw);
  }
}

/** Adds one weighted pixel to the seven planar row accumulators at column o. */
function addSample(
  acc: Float32Array,
  o: number,
  weight: number,
  a: number,
  r: number,
  g: number,
  b: number,
  lw: number,
): void {
  const aw = a * weight;
  acc[o] = (acc[o] as number) + aw;
  acc[lw + o] = (acc[lw + o] as number) + r * aw;
  acc[2 * lw + o] = (acc[2 * lw + o] as number) + g * aw;
  acc[3 * lw + o] = (acc[3 * lw + o] as number) + b * aw;
  acc[4 * lw + o] = (acc[4 * lw + o] as number) + r * weight;
  acc[5 * lw + o] = (acc[5 * lw + o] as number) + g * weight;
  acc[6 * lw + o] = (acc[6 * lw + o] as number) + b * weight;
}

function addWeightedRow(
  planes: Float32Array[],
  rowAcc: Float32Array,
  offset: number,
  weight: number,
  lw: number,
): void {
  for (let k = 0; k < planes.length; k++) {
    const plane = planes[k] as Float32Array;
    const base = k * lw;
    for (let i = 0; i < lw; i++) {
      plane[offset + i] = (plane[offset + i] as number) + (rowAcc[base + i] as number) * weight;
    }
  }
}

/** Turns the averaged sums into bF1 = blur(I·a)/blur(a) and bB1 = blur(I·(1−a))/blur(1−a). */
function blurLowRes(means: Float32Array[], lw: number, lh: number, radius: number): Float32Array[] {
  const ba = boxFilter(means[0] as Float32Array, lw, lh, radius);
  const fg: Float32Array[] = [];
  const bg: Float32Array[] = [];
  for (let c = 0; c < 3; c++) {
    const bIA = boxFilter(means[1 + c] as Float32Array, lw, lh, radius);
    const bI = boxFilter(means[4 + c] as Float32Array, lw, lh, radius);
    // The averaged sums are scratch buffers owned by this call: reuse them for the maps.
    const bF = means[1 + c] as Float32Array;
    const bB = means[4 + c] as Float32Array;
    for (let i = 0; i < bF.length; i++) {
      const m = ba[i] as number;
      const fa = bIA[i] as number;
      bF[i] = fa / (m + EPSILON);
      bB[i] = ((bI[i] as number) - fa) / (1 - m + EPSILON);
    }
    fg.push(bF);
    bg.push(bB);
  }
  return [...fg, ...bg];
}

// ---------------------------------------------------------------------------------------
// Pass 2: small blur at full resolution, strip by strip.
// ---------------------------------------------------------------------------------------

function createPass2Context(
  image: RgbaImage,
  alpha: Float32Array,
  maps: LowResMaps,
  radius: number,
): Pass2Context {
  const { width } = image;
  const lw = maps.width;
  const colScale = lw / width;
  const x0 = new Int32Array(width);
  const x1 = new Int32Array(width);
  const fx = new Float32Array(width);
  const invCount = new Float32Array(width);
  for (let x = 0; x < width; x++) {
    const sx = Math.min(Math.max((x + 0.5) * colScale - 0.5, 0), lw - 1);
    const left = Math.floor(sx);
    x0[x] = left;
    x1[x] = Math.min(left + 1, lw - 1);
    fx[x] = sx - left;
    invCount[x] = 1 / (Math.min(x + radius, width - 1) - Math.max(x - radius, 0) + 1);
  }
  // Rows [t−r−1, t+r] are alive while row t+r enters and row t−r−1 leaves.
  const ringSize = 2 * radius + 2;
  return {
    image,
    alpha,
    maps,
    radius,
    ringSize,
    x0,
    x1,
    fx,
    invCount,
    lowRow: new Float32Array(MAP_PLANES * lw),
    products: new Float32Array(PASS2_PLANES * width),
    ring: new Float32Array(ringSize * PASS2_PLANES * width),
    sums: new Float64Array(PASS2_PLANES * width),
  };
}

/**
 * Computes output rows [y0, y1). Rows of the window [y0 − r, y1 + r) are produced in order
 * and kept in a ring buffer; running vertical sums give the box means for each output row.
 */
function processMixedStrip(
  ctx: Pass2Context,
  out: Uint8ClampedArray,
  y0: number,
  y1: number,
): void {
  const { radius } = ctx;
  const lastRow = ctx.image.height - 1;
  ctx.sums.fill(0);
  const first = Math.max(0, y0 - radius);
  let hi = Math.min(lastRow, y0 + radius);
  for (let y = first; y <= hi; y++) {
    computeBlurredRow(ctx, y);
    updateSums(ctx, y, -1);
  }
  emitRow(ctx, out, y0, 1 / (hi - first + 1));
  for (let t = y0 + 1; t < y1; t++) {
    const entering = t + radius <= lastRow ? t + radius : -1;
    const leaving = t - radius - 1 >= 0 ? t - radius - 1 : -1;
    if (entering >= 0) {
      computeBlurredRow(ctx, entering);
      hi = entering;
    }
    updateSums(ctx, entering, leaving);
    emitRow(ctx, out, t, 1 / (hi - Math.max(0, t - radius) + 1));
  }
}

/** Adds ring row `entering` and subtracts ring row `leaving` (−1 = none) in one pass. */
function updateSums(ctx: Pass2Context, entering: number, leaving: number): void {
  const { ring, sums } = ctx;
  const n = sums.length;
  const add = (entering % ctx.ringSize) * n;
  const sub = (leaving % ctx.ringSize) * n;
  if (entering >= 0 && leaving >= 0) {
    for (let k = 0; k < n; k++) {
      sums[k] = (sums[k] as number) + (ring[add + k] as number) - (ring[sub + k] as number);
    }
  } else if (entering >= 0) {
    for (let k = 0; k < n; k++) sums[k] = (sums[k] as number) + (ring[add + k] as number);
  } else if (leaving >= 0) {
    for (let k = 0; k < n; k++) sums[k] = (sums[k] as number) - (ring[sub + k] as number);
  }
}

/** Fills the ring slot of row y with the horizontally box-blurred pass-2 quantities. */
function computeBlurredRow(ctx: Pass2Context, y: number): void {
  const { products, ring, radius, invCount } = ctx;
  const width = ctx.image.width;
  fillProducts(ctx, y);
  const slot = (y % ctx.ringSize) * PASS2_PLANES * width;
  for (let k = 0; k < PASS2_PLANES; k++) {
    boxRow(products, k * width, ring, slot + k * width, width, radius, invCount);
  }
}

/** Edge-normalised 1-D box mean of one row segment (running sum, O(width)). */
function boxRow(
  src: Float32Array,
  srcOffset: number,
  dst: Float32Array,
  dstOffset: number,
  width: number,
  radius: number,
  invCount: Float32Array,
): void {
  let sum = 0;
  const primeEnd = Math.min(radius, width - 1);
  for (let x = 0; x <= primeEnd; x++) sum += src[srcOffset + x] as number;
  for (let x = 0; x < width; x++) {
    dst[dstOffset + x] = sum * (invCount[x] as number);
    const right = x + radius + 1;
    if (right < width) sum += src[srcOffset + right] as number;
    const left = x - radius;
    if (left >= 0) sum -= src[srcOffset + left] as number;
  }
}

/** Interpolates the low-resolution maps vertically for full-resolution row y. */
function prepareLowRow(ctx: Pass2Context, y: number): void {
  const { maps, lowRow } = ctx;
  const lw = maps.width;
  const lh = maps.height;
  const sy = Math.min(Math.max((y + 0.5) * (lh / ctx.image.height) - 0.5, 0), lh - 1);
  const top = Math.floor(sy) * lw;
  const bottom = Math.min(Math.floor(sy) + 1, lh - 1) * lw;
  const fy = sy - Math.floor(sy);
  for (let k = 0; k < MAP_PLANES; k++) {
    const plane = maps.planes[k] as Float32Array;
    const base = k * lw;
    for (let j = 0; j < lw; j++) {
      lowRow[base + j] = (plane[top + j] as number) * (1 - fy) + (plane[bottom + j] as number) * fy;
    }
  }
}

/** Computes a, F1·a and bB1·(1−a) for row y, where F1 is the pass-1 foreground. */
function fillProducts(ctx: Pass2Context, y: number): void {
  const { products: p, lowRow, x0, x1, fx } = ctx;
  const { width, data } = ctx.image;
  const lw = ctx.maps.width;
  prepareLowRow(ctx, y);
  for (let x = 0; x < width; x++) {
    const i = y * width + x;
    const a = readAlpha(ctx.alpha[i] as number);
    p[x] = a;
    if (a >= 1) {
      // F1 = I exactly at a = 1, and the background term vanishes: no sampling needed.
      for (let c = 0; c < 3; c++) {
        p[(1 + c) * width + x] = (data[i * 4 + c] as number) / 255;
        p[(4 + c) * width + x] = 0;
      }
      continue;
    }
    const xl = x0[x] as number;
    const xr = x1[x] as number;
    const f = fx[x] as number;
    for (let c = 0; c < 3; c++) {
      const bB = lerpAt(lowRow, (3 + c) * lw, xl, xr, f);
      p[(4 + c) * width + x] = bB * (1 - a);
      if (a <= 0) {
        p[(1 + c) * width + x] = 0;
        continue;
      }
      const bF = lerpAt(lowRow, c * lw, xl, xr, f);
      const f1 = bF + a * ((data[i * 4 + c] as number) / 255 - a * bF - (1 - a) * bB);
      p[(1 + c) * width + x] = (f1 < 0 ? 0 : f1 > 1 ? 1 : f1) * a;
    }
  }
}

/** Linear interpolation between row[base + left] and row[base + right]. */
function lerpAt(row: Float32Array, base: number, left: number, right: number, t: number): number {
  const l = row[base + left] as number;
  return l + ((row[base + right] as number) - l) * t;
}

/** Writes output row t from the running vertical sums (`inv` = 1 / rows in the window). */
function emitRow(ctx: Pass2Context, out: Uint8ClampedArray, t: number, inv: number): void {
  const { sums } = ctx;
  const { width, data } = ctx.image;
  for (let x = 0; x < width; x++) {
    const i = t * width + x;
    const p = i * 4;
    const a = readAlpha(ctx.alpha[i] as number);
    if (a <= 0) continue; // Output stays transparent black.
    if (a >= 1) {
      out[p] = data[p] as number;
      out[p + 1] = data[p + 1] as number;
      out[p + 2] = data[p + 2] as number;
      out[p + 3] = 255;
      continue;
    }
    const ba = (sums[x] as number) * inv;
    const fNorm = inv / (ba + EPSILON);
    const bNorm = inv / (1 - ba + EPSILON);
    for (let c = 0; c < 3; c++) {
      const bF = (sums[(1 + c) * width + x] as number) * fNorm;
      const bB = (sums[(4 + c) * width + x] as number) * bNorm;
      const ic = (data[p + c] as number) / 255;
      // Uint8ClampedArray clips to [0, 255], which is the paper's clip(F, 0, 1).
      out[p + c] = (bF + a * (ic - a * bF - (1 - a) * bB)) * 255;
    }
    out[p + 3] = Math.round(a * 255);
  }
}
