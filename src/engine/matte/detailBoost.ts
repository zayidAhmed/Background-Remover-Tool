/**
 * "HD edges": extra model passes on zoomed square crops around the uncertain edges of a
 * large image, blended back into the base matte.
 *
 * 1. `planEdgeTiles` picks up to `maxTiles` grid tiles that cover the most uncertain
 *    (semi-transparent) pixels of the base matte, greedily, so overlapping tiles are not
 *    spent on the same edge twice.
 * 2. The caller runs the model on each tile crop.
 * 3. `blendTiles` merges the tile mattes back. A tile only overrides the base near pixels
 *    the base itself marks uncertain, with a raised-cosine falloff towards tile borders,
 *    so confident base regions are never overwritten by context-poor crops and no seams appear.
 */
import { assertDimensions, clamp, type Matte, type Rect } from '../types';
import { distanceTransform } from './distanceTransform';

/** Square crop in full-resolution image coordinates, fully inside the image. */
export interface EdgeTile {
  readonly x: number;
  readonly y: number;
  readonly size: number;
}

/** Options for {@link planEdgeTiles}. */
export interface TilePlanOptions {
  /** Model input resolution, e.g. 1024 or 512. */
  modelResolution: number;
  /** Hard cap on the number of tiles. */
  maxTiles: number;
  /** Target zoom vs the base pass (default 2): tile size = max(modelResolution, round(longSide / zoom)). */
  zoom?: number;
  /** Grid overlap share between neighbouring candidate tiles (default 0.25). */
  overlap?: number;
  /** Alpha above this counts as uncertain (default 0.05). */
  uncertainLow?: number;
  /** Alpha below this counts as uncertain (default 0.95). */
  uncertainHigh?: number;
  /** A tile must add at least this share of not-yet-covered uncertain pixels (default 0.002). */
  minUncertainShare?: number;
}

/** A model result for one tile; the matte (any size) covers the tile square. */
export interface TileResult {
  readonly tile: EdgeTile;
  readonly matte: Matte;
}

/** Options for {@link blendTiles}. */
export interface BlendOptions {
  uncertainLow?: number;
  uncertainHigh?: number;
  /** Raised-cosine falloff width as a share of the tile size (default 0.15, max 0.5). */
  featherShare?: number;
  /** Full weight within this distance of the uncertain band, fading to 0 at 2x (default round(0.02 * size), min 2). */
  bandPixels?: number;
}

const DEFAULT_ZOOM = 2;
const DEFAULT_OVERLAP = 0.25;
const DEFAULT_UNCERTAIN_LOW = 0.05;
const DEFAULT_UNCERTAIN_HIGH = 0.95;
const DEFAULT_MIN_UNCERTAIN_SHARE = 0.002;
const DEFAULT_FEATHER_SHARE = 0.15;
const MAX_FEATHER_SHARE = 0.5;
const DEFAULT_BAND_SHARE = 0.02;
const MIN_DEFAULT_BAND_PIXELS = 2;
/** Tiling only pays off when the image is clearly larger than one model pass. */
const MIN_LONG_SIDE_FACTOR = 1.5;
/** Uncertain pixels are binned into a grid with at most this long side for tile scoring. */
const MAX_ANALYSIS_SIDE = 512;

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

function assertMatte(matte: Matte, label: string): void {
  assertDimensions(matte.width, matte.height);
  if (matte.data.length !== matte.width * matte.height) {
    throw new RangeError(
      `${label}: buffer length ${matte.data.length} != ${matte.width}×${matte.height}`,
    );
  }
}

function assertInRange(name: string, value: number, min: number, max: number): void {
  if (!Number.isFinite(value) || value < min || value > max) {
    throw new RangeError(`${name} must be within [${min}, ${max}], got ${value}`);
  }
}

function assertUncertainBand(low: number, high: number): void {
  assertInRange('uncertainLow', low, 0, 1);
  assertInRange('uncertainHigh', high, 0, 1);
  if (low >= high)
    throw new RangeError(`uncertainLow (${low}) must be below uncertainHigh (${high})`);
}

type ResolvedPlanOptions = Required<TilePlanOptions>;

function resolvePlanOptions(options: TilePlanOptions): ResolvedPlanOptions {
  const resolved: ResolvedPlanOptions = {
    modelResolution: options.modelResolution,
    maxTiles: options.maxTiles,
    zoom: options.zoom ?? DEFAULT_ZOOM,
    overlap: options.overlap ?? DEFAULT_OVERLAP,
    uncertainLow: options.uncertainLow ?? DEFAULT_UNCERTAIN_LOW,
    uncertainHigh: options.uncertainHigh ?? DEFAULT_UNCERTAIN_HIGH,
    minUncertainShare: options.minUncertainShare ?? DEFAULT_MIN_UNCERTAIN_SHARE,
  };
  if (!Number.isInteger(resolved.modelResolution) || resolved.modelResolution <= 0) {
    throw new RangeError(
      `modelResolution must be a positive integer, got ${resolved.modelResolution}`,
    );
  }
  if (!Number.isInteger(resolved.maxTiles) || resolved.maxTiles < 0) {
    throw new RangeError(`maxTiles must be a non-negative integer, got ${resolved.maxTiles}`);
  }
  if (!Number.isFinite(resolved.zoom) || resolved.zoom <= 0) {
    throw new RangeError(`zoom must be positive, got ${resolved.zoom}`);
  }
  if (!(resolved.overlap >= 0 && resolved.overlap < 1)) {
    throw new RangeError(`overlap must be within [0, 1), got ${resolved.overlap}`);
  }
  assertUncertainBand(resolved.uncertainLow, resolved.uncertainHigh);
  assertInRange('minUncertainShare', resolved.minUncertainShare, 0, 1);
  return resolved;
}

// ---------------------------------------------------------------------------
// Tile planning
// ---------------------------------------------------------------------------

interface UncertaintyGrid {
  readonly width: number;
  readonly height: number;
  /** Uncertain base-matte pixels per cell. */
  readonly counts: Uint32Array;
  readonly total: number;
}

/** Cell index range [x0, x1) × [y0, y1) whose cell centres lie inside a tile. */
interface CellRange {
  readonly x0: number;
  readonly x1: number;
  readonly y0: number;
  readonly y1: number;
}

interface Candidate {
  readonly tile: EdgeTile;
  readonly cells: CellRange;
}

/**
 * Side length of HD-edge tiles: max(modelResolution, round(longSide / zoom)), clamped to
 * the image's short side so tiles always fit.
 */
export function edgeTileSize(
  imageWidth: number,
  imageHeight: number,
  modelResolution: number,
  zoom: number = DEFAULT_ZOOM,
): number {
  const longSide = Math.max(imageWidth, imageHeight);
  const size = Math.max(modelResolution, Math.round(longSide / zoom));
  return Math.min(size, Math.min(imageWidth, imageHeight));
}

/** Counts uncertain matte pixels into a coarse grid (bounded memory for any matte size). */
function binUncertainPixels(matte: Matte, low: number, high: number): UncertaintyGrid {
  const { width: mw, height: mh, data } = matte;
  const scale = Math.min(1, MAX_ANALYSIS_SIDE / Math.max(mw, mh));
  const gw = Math.max(1, Math.round(mw * scale));
  const gh = Math.max(1, Math.round(mh * scale));
  const cellX = new Int32Array(mw);
  for (let x = 0; x < mw; x++) cellX[x] = Math.min(gw - 1, Math.floor(((x + 0.5) * gw) / mw));

  const counts = new Uint32Array(gw * gh);
  let total = 0;
  for (let y = 0; y < mh; y++) {
    const cellRow = Math.min(gh - 1, Math.floor(((y + 0.5) * gh) / mh)) * gw;
    const row = y * mw;
    for (let x = 0; x < mw; x++) {
      const v = data[row + x] as number;
      if (v > low && v < high) {
        const c = cellRow + (cellX[x] as number);
        counts[c] = (counts[c] as number) + 1;
        total++;
      }
    }
  }
  return { width: gw, height: gh, counts, total };
}

/** Evenly spread tile origins along one axis with at most `size * (1 - overlap)` spacing. */
function axisPositions(length: number, size: number, overlap: number): number[] {
  const span = length - size;
  if (span <= 0) return [0];
  const stride = Math.max(1, size * (1 - overlap));
  const count = Math.ceil(span / stride) + 1;
  return Array.from({ length: count }, (_, i) => Math.round((i * span) / (count - 1)));
}

function cellSpan(
  start: number,
  end: number,
  imageLength: number,
  cells: number,
): [number, number] {
  const first = Math.ceil((start * cells) / imageLength - 0.5);
  const last = Math.ceil((end * cells) / imageLength - 0.5);
  return [clamp(first, 0, cells), clamp(last, 0, cells)];
}

function gridCandidates(
  imageWidth: number,
  imageHeight: number,
  size: number,
  overlap: number,
  grid: UncertaintyGrid,
): Candidate[] {
  const xs = axisPositions(imageWidth, size, overlap);
  const ys = axisPositions(imageHeight, size, overlap);
  return ys.flatMap((y) =>
    xs.map((x) => {
      const [x0, x1] = cellSpan(x, x + size, imageWidth, grid.width);
      const [y0, y1] = cellSpan(y, y + size, imageHeight, grid.height);
      return { tile: { x, y, size }, cells: { x0, x1, y0, y1 } };
    }),
  );
}

/** Fills `sat` ((w+1)×(h+1)) with the summed-area table of `values` (w×h). */
function fillSummedArea(values: Uint32Array, w: number, h: number, sat: Float64Array): void {
  const stride = w + 1;
  for (let y = 0; y < h; y++) {
    let rowSum = 0;
    for (let x = 0; x < w; x++) {
      rowSum += values[y * w + x] as number;
      sat[(y + 1) * stride + x + 1] = (sat[y * stride + x + 1] as number) + rowSum;
    }
  }
}

function rangeSum(sat: Float64Array, w: number, r: CellRange): number {
  const s = w + 1;
  return (
    (sat[r.y1 * s + r.x1] as number) -
    (sat[r.y0 * s + r.x1] as number) -
    (sat[r.y1 * s + r.x0] as number) +
    (sat[r.y0 * s + r.x0] as number)
  );
}

/** Greedy max-coverage: each pick adds the most not-yet-covered uncertain pixels. */
function selectGreedy(
  grid: UncertaintyGrid,
  candidates: readonly Candidate[],
  maxTiles: number,
  minScore: number,
): EdgeTile[] {
  const { width: gw, height: gh } = grid;
  const uncovered = new Uint32Array(grid.counts);
  const sat = new Float64Array((gw + 1) * (gh + 1));
  const taken = new Uint8Array(candidates.length);
  const chosen: EdgeTile[] = [];
  while (chosen.length < maxTiles) {
    fillSummedArea(uncovered, gw, gh, sat);
    let best = -1;
    let bestScore = 0;
    candidates.forEach((c, i) => {
      const score = taken[i] ? 0 : rangeSum(sat, gw, c.cells);
      if (score > bestScore) {
        bestScore = score;
        best = i;
      }
    });
    const pick = candidates[best];
    if (!pick || bestScore < minScore) break;
    taken[best] = 1;
    const { x0, x1, y0, y1 } = pick.cells;
    for (let y = y0; y < y1; y++) uncovered.fill(0, y * gw + x0, y * gw + x1);
    chosen.push(pick.tile);
  }
  return chosen;
}

/**
 * Plans HD-edge tiles: square crops (raster order) covering the most uncertain pixels of
 * `baseMatte`, which may be at any resolution (it is mapped onto imageWidth × imageHeight).
 * Returns [] when longSide < 1.5 × modelResolution or nothing is uncertain. Greedy: grid
 * tiles are scored by uncertain pixels not yet covered by chosen tiles, picking until
 * `maxTiles` or the best score falls below `minUncertainShare` of the tile area.
 */
export function planEdgeTiles(
  baseMatte: Matte,
  imageWidth: number,
  imageHeight: number,
  options: TilePlanOptions,
): EdgeTile[] {
  assertDimensions(imageWidth, imageHeight);
  assertMatte(baseMatte, 'planEdgeTiles');
  const opts = resolvePlanOptions(options);
  const longSide = Math.max(imageWidth, imageHeight);
  if (opts.maxTiles === 0 || longSide < MIN_LONG_SIDE_FACTOR * opts.modelResolution) return [];

  const grid = binUncertainPixels(baseMatte, opts.uncertainLow, opts.uncertainHigh);
  if (grid.total === 0) return [];

  const size = edgeTileSize(imageWidth, imageHeight, opts.modelResolution, opts.zoom);
  const candidates = gridCandidates(imageWidth, imageHeight, size, opts.overlap, grid);
  const tileArea =
    ((size * baseMatte.width) / imageWidth) * ((size * baseMatte.height) / imageHeight);
  const chosen = selectGreedy(grid, candidates, opts.maxTiles, opts.minUncertainShare * tileArea);
  return [...chosen].sort((a, b) => a.y - b.y || a.x - b.x);
}

// ---------------------------------------------------------------------------
// Blending
// ---------------------------------------------------------------------------

interface ResolvedBlendOptions {
  readonly uncertainLow: number;
  readonly uncertainHigh: number;
  readonly featherShare: number;
  readonly bandPixels: number | undefined;
}

/** Bilinear source indices/weights per destination index (pixel-centre aligned). */
interface AxisSampler {
  readonly i0: Int32Array;
  readonly i1: Int32Array;
  readonly f: Float64Array;
}

interface PreparedTile extends EdgeTile {
  readonly data: Float32Array;
  readonly matteWidth: number;
  readonly sampleX: AxisSampler;
  readonly sampleY: AxisSampler;
  readonly windowX: Float32Array;
  readonly windowY: Float32Array;
  /** Full band weight up to this distance from uncertain base pixels... */
  readonly band: number;
  /** ...fading to zero at this distance. */
  readonly reach: number;
}

/** Distance (px) to the nearest uncertain base pixel over a region around one tile. */
interface DistanceField {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly distance: Float32Array;
}

function resolveBlendOptions(options: BlendOptions): ResolvedBlendOptions {
  const resolved: ResolvedBlendOptions = {
    uncertainLow: options.uncertainLow ?? DEFAULT_UNCERTAIN_LOW,
    uncertainHigh: options.uncertainHigh ?? DEFAULT_UNCERTAIN_HIGH,
    featherShare: options.featherShare ?? DEFAULT_FEATHER_SHARE,
    bandPixels: options.bandPixels,
  };
  assertUncertainBand(resolved.uncertainLow, resolved.uncertainHigh);
  assertInRange('featherShare', resolved.featherShare, 0, MAX_FEATHER_SHARE);
  if (resolved.bandPixels !== undefined) {
    assertInRange('bandPixels', resolved.bandPixels, 0, Number.MAX_SAFE_INTEGER);
  }
  return resolved;
}

/** Same sampling convention as `resizeFloatBilinear` (align_corners = false, clamped). */
function axisSampler(srcLength: number, dstLength: number): AxisSampler {
  const i0 = new Int32Array(dstLength);
  const i1 = new Int32Array(dstLength);
  const f = new Float64Array(dstLength);
  const scale = srcLength / dstLength;
  for (let i = 0; i < dstLength; i++) {
    const s = clamp((i + 0.5) * scale - 0.5, 0, srcLength - 1);
    const lo = Math.floor(s);
    i0[i] = lo;
    i1[i] = Math.min(lo + 1, srcLength - 1);
    f[i] = s - lo;
  }
  return { i0, i1, f };
}

function raisedCosineRamp(distance: number, width: number): number {
  return width <= 0 || distance >= width ? 1 : 0.5 - 0.5 * Math.cos((Math.PI * distance) / width);
}

/** 1-D window; edges flush with the image border are not faded (no seam is possible there). */
function windowTable(
  size: number,
  feather: number,
  fadeStart: boolean,
  fadeEnd: boolean,
): Float32Array {
  const table = new Float32Array(size);
  for (let i = 0; i < size; i++) {
    const start = fadeStart ? raisedCosineRamp(i + 0.5, feather) : 1;
    const end = fadeEnd ? raisedCosineRamp(size - i - 0.5, feather) : 1;
    table[i] = start * end;
  }
  return table;
}

function bandWeight(distance: number, band: number, reach: number): number {
  if (distance <= band) return 1;
  if (distance >= reach) return 0;
  return 0.5 + 0.5 * Math.cos((Math.PI * (distance - band)) / (reach - band));
}

function prepareTile(result: TileResult, base: Matte, opts: ResolvedBlendOptions): PreparedTile {
  const { tile, matte } = result;
  const { x, y, size } = tile;
  if (![x, y, size].every(Number.isInteger) || size <= 0 || x < 0 || y < 0) {
    throw new RangeError(`blendTiles: invalid tile (${x}, ${y}, ${size})`);
  }
  if (x + size > base.width || y + size > base.height) {
    throw new RangeError(
      `blendTiles: tile (${x}, ${y}, ${size}) exceeds ${base.width}×${base.height}`,
    );
  }
  assertMatte(matte, 'blendTiles tile matte');
  const feather = opts.featherShare * size;
  const band =
    opts.bandPixels ?? Math.max(MIN_DEFAULT_BAND_PIXELS, Math.round(DEFAULT_BAND_SHARE * size));
  return {
    x,
    y,
    size,
    data: matte.data,
    matteWidth: matte.width,
    sampleX: axisSampler(matte.width, size),
    sampleY: axisSampler(matte.height, size),
    windowX: windowTable(size, feather, x > 0, x + size < base.width),
    windowY: windowTable(size, feather, y > 0, y + size < base.height),
    band,
    reach: 2 * band,
  };
}

function sampleTile(t: PreparedTile, lx: number, ly: number): number {
  const { data, matteWidth, sampleX, sampleY } = t;
  const x0 = sampleX.i0[lx] as number;
  const x1 = sampleX.i1[lx] as number;
  const fx = sampleX.f[lx] as number;
  const r0 = (sampleY.i0[ly] as number) * matteWidth;
  const r1 = (sampleY.i1[ly] as number) * matteWidth;
  const fy = sampleY.f[ly] as number;
  const top = (data[r0 + x0] as number) * (1 - fx) + (data[r0 + x1] as number) * fx;
  const bottom = (data[r1 + x0] as number) * (1 - fx) + (data[r1 + x1] as number) * fx;
  return top * (1 - fy) + bottom * fy;
}

function intersects(a: EdgeTile, b: EdgeTile): boolean {
  return a.x < b.x + b.size && b.x < a.x + a.size && a.y < b.y + b.size && b.y < a.y + a.size;
}

function coversRow(t: EdgeTile, y: number): boolean {
  return y >= t.y && y < t.y + t.size;
}

/** True when the union of the [start, end) `spans` covers [start, end). */
function isSpanCovered(
  start: number,
  end: number,
  spans: readonly (readonly [number, number])[],
): boolean {
  let reached = start;
  for (const [a, b] of [...spans].sort((p, q) => p[0] - q[0])) {
    if (a > reached) break;
    reached = Math.max(reached, b);
  }
  return reached >= end;
}

/**
 * [first, last + 1) of the rows (or columns) of `own` holding at least one pixel that no
 * earlier tile covers; null when `own` is fully covered.
 */
function uncoveredLines(
  own: EdgeTile,
  earlier: readonly EdgeTile[],
  rows: boolean,
): [number, number] | null {
  const lineStart = rows ? own.y : own.x;
  const spanStart = rows ? own.x : own.y;
  let first = -1;
  let last = -1;
  for (let line = lineStart; line < lineStart + own.size; line++) {
    const spans = earlier
      .filter((t) => line >= (rows ? t.y : t.x) && line < (rows ? t.y : t.x) + t.size)
      .map((t) => [rows ? t.x : t.y, (rows ? t.x : t.y) + t.size] as const);
    if (!isSpanCovered(spanStart, spanStart + own.size, spans)) {
      if (first < 0) first = line;
      last = line;
    }
  }
  return first < 0 ? null : [first, last + 1];
}

/** Bounding box of the pixels `own` is first to cover (null when earlier tiles cover it all). */
function ownedBounds(own: EdgeTile, earlier: readonly EdgeTile[]): Rect | null {
  if (earlier.length === 0) return { x: own.x, y: own.y, width: own.size, height: own.size };
  const rows = uncoveredLines(own, earlier, true);
  const cols = uncoveredLines(own, earlier, false);
  if (!rows || !cols) return null;
  return { x: cols[0], y: rows[0], width: cols[1] - cols[0], height: rows[1] - rows[0] };
}

/**
 * Euclidean distance to uncertain base pixels over `region` grown by `margin`, so distances
 * up to `margin` are exact for every pixel of the region. Null when there are none.
 */
function uncertainDistanceField(
  base: Matte,
  region: Rect,
  margin: number,
  opts: ResolvedBlendOptions,
): DistanceField | null {
  const x0 = Math.max(0, region.x - margin);
  const y0 = Math.max(0, region.y - margin);
  const width = Math.min(base.width, region.x + region.width + margin) - x0;
  const height = Math.min(base.height, region.y + region.height + margin) - y0;
  const mask = new Uint8Array(width * height);
  let found = false;
  for (let y = 0; y < height; y++) {
    const src = (y0 + y) * base.width + x0;
    for (let x = 0; x < width; x++) {
      const v = base.data[src + x] as number;
      if (v > opts.uncertainLow && v < opts.uncertainHigh) {
        mask[y * width + x] = 1;
        found = true;
      }
    }
  }
  return found ? { x: x0, y: y0, width, distance: distanceTransform(mask, width, height) } : null;
}

/** Weighted tile average blended over the base: base·(1−W) + avg·W, W = max tile weight. */
function blendPixel(
  tiles: readonly PreparedTile[],
  x: number,
  y: number,
  distance: number,
  baseValue: number,
): number {
  let sum = 0;
  let weightSum = 0;
  let maxWeight = 0;
  for (const t of tiles) {
    const lx = x - t.x;
    if (lx < 0 || lx >= t.size) continue;
    const ly = y - t.y;
    const w =
      (t.windowX[lx] as number) * (t.windowY[ly] as number) * bandWeight(distance, t.band, t.reach);
    if (w <= 0) continue;
    sum += w * sampleTile(t, lx, ly);
    weightSum += w;
    if (w > maxWeight) maxWeight = w;
  }
  return weightSum > 0 ? baseValue * (1 - maxWeight) + (sum / weightSum) * maxWeight : baseValue;
}

/**
 * Writes every pixel whose first covering tile is `tiles[index]`, combining all tiles that
 * cover it. Each pixel is finalised exactly once, so the result is order-independent and
 * needs no full-resolution accumulators.
 */
function blendOwnedPixels(
  base: Matte,
  out: Float32Array,
  tiles: readonly PreparedTile[],
  index: number,
  opts: ResolvedBlendOptions,
): void {
  const own = tiles[index] as PreparedTile;
  const earlier = tiles.slice(0, index).filter((t) => intersects(t, own));
  const owned = ownedBounds(own, earlier);
  if (!owned) return;
  const sharing = tiles.slice(index).filter((t) => intersects(t, own));
  const reach = Math.max(...sharing.map((t) => t.reach));
  const field = uncertainDistanceField(base, owned, Math.ceil(reach), opts);
  if (!field) return;

  for (let y = owned.y; y < owned.y + owned.height; y++) {
    const rowEarlier = earlier.filter((t) => coversRow(t, y));
    const rowSharing = sharing.filter((t) => coversRow(t, y));
    const fieldRow = (y - field.y) * field.width - field.x;
    const outRow = y * base.width;
    for (let x = owned.x; x < owned.x + owned.width; x++) {
      const distance = field.distance[fieldRow + x] as number;
      if (!(distance <= reach)) continue;
      if (rowEarlier.some((t) => x >= t.x && x < t.x + t.size)) continue;
      out[outRow + x] = blendPixel(rowSharing, x, y, distance, base.data[outRow + x] as number);
    }
  }
}

/**
 * Blends tile results into a NEW full-resolution matte (same size as `base`). Each tile's
 * matte is resampled bilinearly to the tile size; its weight is a raised-cosine window
 * (unfaded on image borders) times a band weight that is 1 within `bandPixels` of pixels
 * the BASE marks uncertain and fades to 0 at twice that distance, so confident base regions
 * are never overwritten. Overlapping tiles are weight-averaged and the result is applied as
 * base·(1−W) + tileAvg·W with W the largest tile weight. Inputs are not modified.
 */
export function blendTiles(
  base: Matte,
  results: readonly TileResult[],
  options: BlendOptions = {},
): Matte {
  assertMatte(base, 'blendTiles');
  const opts = resolveBlendOptions(options);
  const tiles = results.map((result) => prepareTile(result, base, opts));
  const out = new Float32Array(base.data);
  for (let i = 0; i < tiles.length; i++) blendOwnedPixels(base, out, tiles, i, opts);
  return { width: base.width, height: base.height, data: out };
}
