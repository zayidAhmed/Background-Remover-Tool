import { guidedFilterColor } from '../matte/guidedFilter';
import { assertDimensions, clamp, createMatte } from '../types';
import type { Matte, Rect, RgbaImage } from '../types';

/**
 * Manual touch-up brush. Strokes are vectors in normalised image coordinates (0..1), so the
 * same stroke list can be rasterised at preview or full resolution. Rasterisation works in
 * fixed-size tiles: memory stays bounded (one tile of coverage, plus one guided-filter
 * region for edge-aware strokes) and empty parts of a stroke's bounding box are skipped.
 */

export type BrushMode = 'restore' | 'erase';

/** A stroke sample in normalised image coordinates (0..1); `pressure` defaults to 1. */
export interface StrokePoint {
  readonly x: number;
  readonly y: number;
  readonly pressure?: number;
}

export interface BrushStroke {
  readonly id: string;
  readonly mode: BrushMode;
  readonly points: readonly StrokePoint[];
  /** Radius normalised to the image's LONG side (e.g. 0.02). */
  readonly radius: number;
  /** 0..1: fraction of the radius at full strength before a smooth falloff. */
  readonly hardness: number;
  /** 0..1 opacity. */
  readonly strength: number;
  /** "Smart" brush: coverage snapped to image edges when a guide image is available. */
  readonly edgeAware: boolean;
}

/** Signed edit layer: same size as the target matte, values in [-1, 1]; +1 = force foreground, -1 = force background, 0 = untouched. */
export type EditLayer = Matte;

/** Smallest stamp radius in pixels, so very thin strokes still reach pixel centres. */
export const MIN_RADIUS_PX = 0.5;
/** Maximum distance between consecutive stamps, as a fraction of the stamp radius. */
export const STAMP_SPACING = 0.25;
/** Guided-filter regularisation for edge-aware strokes. */
export const EDGE_AWARE_EPSILON = 1e-3;
const MIN_GUIDE_RADIUS = 2;
/**
 * Caps the guided-filter radius so one edge-aware tile region stays ≤ 768² px (~55 MB of
 * guided-filter planes); only brushes over 256 px radius at the target resolution hit it.
 */
const MAX_GUIDE_RADIUS = 64;
/** Tile edge for plain strokes. */
const TILE_SIZE = 256;
/** Edge-aware tiles scale with the filter margin to amortise it, within these limits. */
const EDGE_TILE_PER_MARGIN = 6;
const MIN_EDGE_TILE = 128;
const MAX_EDGE_TILE = 512;

/** Stamp centres and radii in pixel coordinates. */
interface Stamps {
  readonly x: number[];
  readonly y: number[];
  readonly r: number[];
}

/** A stroke sample converted to pixel space. */
interface PixelPoint {
  readonly x: number;
  readonly y: number;
  readonly r: number;
}

/** Half-open pixel region [x0, x1) × [y0, y1). */
interface Region {
  readonly x0: number;
  readonly y0: number;
  readonly x1: number;
  readonly y1: number;
}

/** Everything one stroke's tiles need. */
interface StrokeJob {
  readonly layer: EditLayer;
  readonly stamps: Stamps;
  readonly hardness: number;
  readonly strength: number;
  readonly target: number;
  readonly guide: RgbaImage | undefined;
  readonly guideRadius: number;
  /** Extra context around each tile: the guided filter's support (0 for plain strokes). */
  readonly margin: number;
  readonly tileSize: number;
}

/** Mutable dirty-rect accumulator, local to one `rasterizeStrokeInto` call. */
interface Dirty {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

/**
 * Rasterises strokes in order into a NEW edit layer of size `width`×`height`.
 *
 * Each stroke stamps discs along its path (spacing ≤ `STAMP_SPACING`·radius); a pixel's
 * coverage is the max over the stroke's stamps (1 within hardness·radius, smoothstep to 0
 * at the radius; pressure scales the radius). The layer is then updated with
 * `e += c·strength·(target − e)`, target +1 (restore) or −1 (erase). Edge-aware strokes are
 * refined with the colour guided filter when `guide` is given.
 *
 * @throws RangeError on invalid dimensions, a guide of another size, or an invalid stroke.
 */
export function rasterizeStrokes(
  strokes: readonly BrushStroke[],
  width: number,
  height: number,
  guide?: RgbaImage,
): EditLayer {
  assertDimensions(width, height);
  if (guide) assertGuide(guide, width, height);
  const layer = createMatte(width, height);
  for (const stroke of strokes) rasterizeStrokeInto(layer, stroke, guide);
  return layer;
}

/**
 * Incremental variant for live painting: rasterises one stroke INTO `layer`, mutating it in
 * place for performance, and returns the tight rect of changed pixels (null if nothing
 * changed). Applying strokes one by one gives exactly the result of `rasterizeStrokes`.
 *
 * @throws RangeError on an inconsistent layer, a guide of another size, or an invalid stroke.
 */
export function rasterizeStrokeInto(
  layer: EditLayer,
  stroke: BrushStroke,
  guide?: RgbaImage,
): Rect | null {
  const { width, height } = layer;
  assertDimensions(width, height);
  if (layer.data.length !== width * height) {
    throw new RangeError(`Edit layer buffer length ${layer.data.length} != ${width}×${height}`);
  }
  if (guide) assertGuide(guide, width, height);
  assertStroke(stroke);

  const strength = clamp(stroke.strength, 0, 1);
  const bounds = strokeBounds(stroke, width, height);
  if (!bounds || strength === 0) return null;

  const useGuide = stroke.edgeAware && guide !== undefined;
  const guideRadius = useGuide ? edgeAwareRadius(stroke, width, height) : 0;
  // The guided filter's output at a pixel depends on inputs up to 2·radius away.
  const margin = 2 * guideRadius;
  const job: StrokeJob = {
    layer,
    stamps: buildStamps(stroke, width, height),
    hardness: clamp(stroke.hardness, 0, 1),
    strength,
    target: stroke.mode === 'restore' ? 1 : -1,
    guide: useGuide ? guide : undefined,
    guideRadius,
    margin,
    tileSize: useGuide
      ? clamp(EDGE_TILE_PER_MARGIN * margin, MIN_EDGE_TILE, MAX_EDGE_TILE)
      : TILE_SIZE,
  };
  return processTiles(job, toRegion(bounds));
}

/**
 * Applies a signed edit layer to an alpha matte:
 * `alpha' = e > 0 ? a + e·(1 − a) : a·(1 + e)`, clamped to [0, 1]. Returns a new Matte.
 *
 * @throws RangeError when the layer size differs from the matte.
 */
export function applyEdits(alpha: Matte, layer: EditLayer): Matte {
  assertDimensions(alpha.width, alpha.height);
  const n = alpha.width * alpha.height;
  if (layer.width !== alpha.width || layer.height !== alpha.height || layer.data.length !== n) {
    throw new RangeError(
      `Edit layer ${layer.width}×${layer.height} does not match matte ${alpha.width}×${alpha.height}`,
    );
  }
  if (alpha.data.length !== n) {
    throw new RangeError(
      `Matte buffer length ${alpha.data.length} != ${alpha.width}×${alpha.height}`,
    );
  }
  const a = alpha.data;
  const e = layer.data;
  const out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const ai = a[i] as number;
    const ei = e[i] as number;
    const v = ei > 0 ? ai + ei * (1 - ai) : ai * (1 + ei);
    out[i] = v > 0 ? (v < 1 ? v : 1) : 0;
  }
  return { width: alpha.width, height: alpha.height, data: out };
}

/**
 * Bounding rect in pixels of a stroke at `width`×`height`, including its (pressure-scaled)
 * radius and clamped to the image; null when the stroke has no points or misses the image.
 * Every pixel a stroke can change, edge-aware or not, lies inside this rect.
 *
 * @throws RangeError on invalid dimensions or an invalid stroke.
 */
export function strokeBounds(stroke: BrushStroke, width: number, height: number): Rect | null {
  assertDimensions(width, height);
  assertStroke(stroke);
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (const p of toPixelPoints(stroke, width, height)) {
    x0 = Math.min(x0, firstPixel(p.x, p.r));
    y0 = Math.min(y0, firstPixel(p.y, p.r));
    x1 = Math.max(x1, lastPixel(p.x, p.r));
    y1 = Math.max(y1, lastPixel(p.y, p.r));
  }
  x0 = Math.max(x0, 0);
  y0 = Math.max(y0, 0);
  x1 = Math.min(x1, width - 1);
  y1 = Math.min(y1, height - 1);
  if (x1 < x0 || y1 < y0) return null;
  return { x: x0, y: y0, width: x1 - x0 + 1, height: y1 - y0 + 1 };
}

// ---------------------------------------------------------------------------------------
// Validation and geometry helpers
// ---------------------------------------------------------------------------------------

function assertGuide(guide: RgbaImage, width: number, height: number): void {
  if (
    guide.width !== width ||
    guide.height !== height ||
    guide.data.length !== width * height * 4
  ) {
    throw new RangeError(`Guide ${guide.width}×${guide.height} does not match ${width}×${height}`);
  }
}

function assertStroke(stroke: BrushStroke): void {
  const finite = [stroke.radius, stroke.hardness, stroke.strength].every(Number.isFinite);
  if (!finite || stroke.radius < 0) {
    throw new RangeError(
      `Stroke ${stroke.id}: radius, hardness and strength must be finite, radius ≥ 0`,
    );
  }
  for (const p of stroke.points) {
    const pressureOk = p.pressure === undefined || Number.isFinite(p.pressure);
    if (!Number.isFinite(p.x) || !Number.isFinite(p.y) || !pressureOk) {
      throw new RangeError(`Stroke ${stroke.id}: point coordinates and pressure must be finite`);
    }
  }
}

function toPixelPoints(stroke: BrushStroke, width: number, height: number): PixelPoint[] {
  const base = stroke.radius * Math.max(width, height);
  return stroke.points.map((p) => ({
    x: p.x * width,
    y: p.y * height,
    r: Math.max(MIN_RADIUS_PX, base * clamp(p.pressure ?? 1, 0, 1)),
  }));
}

/** First pixel index whose centre lies within `r` of `c` along one axis. */
function firstPixel(c: number, r: number): number {
  return Math.ceil(c - r - 0.5);
}

/** Last pixel index whose centre lies within `r` of `c` along one axis. */
function lastPixel(c: number, r: number): number {
  return Math.floor(c + r - 0.5);
}

function toRegion(rect: Rect): Region {
  return { x0: rect.x, y0: rect.y, x1: rect.x + rect.width, y1: rect.y + rect.height };
}

function edgeAwareRadius(stroke: BrushStroke, width: number, height: number): number {
  const radiusPx = Math.max(MIN_RADIUS_PX, stroke.radius * Math.max(width, height));
  return Math.min(MAX_GUIDE_RADIUS, Math.max(MIN_GUIDE_RADIUS, Math.round(radiusPx / 4)));
}

// ---------------------------------------------------------------------------------------
// Stamp placement
// ---------------------------------------------------------------------------------------

/** Walk state: distance travelled since the last stamp and that stamp's radius. */
interface Walk {
  carry: number;
  lastR: number;
  active: boolean;
}

/**
 * Places stamps along the stroke at a fixed arc-length spacing (independent of how densely
 * the pointer was sampled). Segments are clipped to the image grown by their radius, so
 * far off-image excursions cost nothing; each in-image run ends with a stamp at its end.
 */
function buildStamps(stroke: BrushStroke, width: number, height: number): Stamps {
  const pts = toPixelPoints(stroke, width, height);
  const stamps: Stamps = { x: [], y: [], r: [] };
  const first = pts[0];
  if (pts.length === 1 && first) pushStamp(stamps, first);
  const walk: Walk = { carry: 0, lastR: 0, active: false };
  let runEnd: PixelPoint | null = null;
  for (let i = 0; i + 1 < pts.length; i++) {
    const a = pts[i] as PixelPoint;
    const b = pts[i + 1] as PixelPoint;
    const clip = clipSegment(a, b, Math.max(a.r, b.r), width, height);
    if (!clip || clip[0] > 0) endRun(stamps, walk, runEnd);
    if (!clip) continue;
    const start = lerpPoint(a, b, clip[0]);
    const end = lerpPoint(a, b, clip[1]);
    if (!walk.active) startRun(stamps, walk, start);
    walkSegment(stamps, walk, start, end);
    runEnd = end;
    if (clip[1] < 1) endRun(stamps, walk, runEnd);
  }
  endRun(stamps, walk, runEnd);
  return stamps;
}

function pushStamp(stamps: Stamps, p: PixelPoint): void {
  stamps.x.push(p.x);
  stamps.y.push(p.y);
  stamps.r.push(p.r);
}

function startRun(stamps: Stamps, walk: Walk, p: PixelPoint): void {
  pushStamp(stamps, p);
  walk.carry = 0;
  walk.lastR = p.r;
  walk.active = true;
}

function endRun(stamps: Stamps, walk: Walk, end: PixelPoint | null): void {
  if (walk.active && end && walk.carry > 0) pushStamp(stamps, end);
  walk.active = false;
  walk.carry = 0;
}

function walkSegment(stamps: Stamps, walk: Walk, a: PixelPoint, b: PixelPoint): void {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len = Math.hypot(dx, dy);
  if (len === 0) {
    // Pressure may change on the spot: keep the larger disc.
    if (b.r > walk.lastR) startRun(stamps, walk, b);
    return;
  }
  const step = STAMP_SPACING * Math.min(walk.lastR, a.r, b.r);
  let lastPos = -walk.carry;
  for (let pos = Math.max(0, lastPos + step); pos <= len; pos = lastPos + step) {
    const t = pos / len;
    pushStamp(stamps, { x: a.x + dx * t, y: a.y + dy * t, r: a.r + (b.r - a.r) * t });
    walk.lastR = a.r + (b.r - a.r) * t;
    lastPos = pos;
  }
  walk.carry = len - lastPos;
}

function lerpPoint(a: PixelPoint, b: PixelPoint, t: number): PixelPoint {
  if (t === 0) return a;
  if (t === 1) return b;
  return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t, r: a.r + (b.r - a.r) * t };
}

/** Liang–Barsky clip of a→b against the image grown by `pad`; returns [t0, t1] or null. */
function clipSegment(
  a: PixelPoint,
  b: PixelPoint,
  pad: number,
  width: number,
  height: number,
): [number, number] | null {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const p = [-dx, dx, -dy, dy];
  const q = [a.x + pad, width + pad - a.x, a.y + pad, height + pad - a.y];
  let t0 = 0;
  let t1 = 1;
  for (let k = 0; k < 4; k++) {
    const pk = p[k] as number;
    const qk = q[k] as number;
    if (pk === 0) {
      if (qk < 0) return null;
      continue;
    }
    const t = qk / pk;
    if (pk < 0) t0 = Math.max(t0, t);
    else t1 = Math.min(t1, t);
    if (t0 > t1) return null;
  }
  return [t0, t1];
}

// ---------------------------------------------------------------------------------------
// Tiled rasterisation
// ---------------------------------------------------------------------------------------

function processTiles(job: StrokeJob, bounds: Region): Rect | null {
  const tilesX = Math.ceil((bounds.x1 - bounds.x0) / TILE_SIZE);
  const tilesY = Math.ceil((bounds.y1 - bounds.y0) / TILE_SIZE);
  const bins = binStamps(job, bounds, tilesX, tilesY);
  const dirty: Dirty = { x0: Infinity, y0: Infinity, x1: -Infinity, y1: -Infinity };
  for (let ty = 0; ty < tilesY; ty++) {
    for (let tx = 0; tx < tilesX; tx++) {
      const indices = bins[ty * tilesX + tx] as number[];
      if (indices.length === 0) continue;
      const x0 = bounds.x0 + tx * TILE_SIZE;
      const y0 = bounds.y0 + ty * TILE_SIZE;
      const core = {
        x0,
        y0,
        x1: Math.min(x0 + TILE_SIZE, bounds.x1),
        y1: Math.min(y0 + TILE_SIZE, bounds.y1),
      };
      processTile(job, core, indices, dirty);
    }
  }
  if (dirty.x1 < dirty.x0) return null;
  return {
    x: dirty.x0,
    y: dirty.y0,
    width: dirty.x1 - dirty.x0 + 1,
    height: dirty.y1 - dirty.y0 + 1,
  };
}

/** Lists, per tile, the stamps whose disc (grown by the job margin) reaches the tile. */
function binStamps(job: StrokeJob, bounds: Region, tilesX: number, tilesY: number): number[][] {
  const bins: number[][] = Array.from({ length: tilesX * tilesY }, () => []);
  const { x, y, r } = job.stamps;
  const m = job.margin;
  for (let i = 0; i < x.length; i++) {
    const cx = x[i] as number;
    const cy = y[i] as number;
    const cr = r[i] as number;
    const px0 = firstPixel(cx, cr) - m;
    const px1 = lastPixel(cx, cr) + m;
    const py0 = firstPixel(cy, cr) - m;
    const py1 = lastPixel(cy, cr) + m;
    if (px1 < bounds.x0 || py1 < bounds.y0 || px0 >= bounds.x1 || py0 >= bounds.y1) continue;
    const tx0 = Math.max(0, Math.floor((px0 - bounds.x0) / TILE_SIZE));
    const tx1 = Math.min(tilesX - 1, Math.floor((px1 - bounds.x0) / TILE_SIZE));
    const ty0 = Math.max(0, Math.floor((py0 - bounds.y0) / TILE_SIZE));
    const ty1 = Math.min(tilesY - 1, Math.floor((py1 - bounds.y0) / TILE_SIZE));
    for (let ty = ty0; ty <= ty1; ty++) {
      for (let tx = tx0; tx <= tx1; tx++) (bins[ty * tilesX + tx] as number[]).push(i);
    }
  }
  return bins;
}

function processTile(job: StrokeJob, core: Region, indices: readonly number[], dirty: Dirty): void {
  const { width, height } = job.layer;
  const m = job.margin;
  const region: Region = {
    x0: Math.max(0, core.x0 - m),
    y0: Math.max(0, core.y0 - m),
    x1: Math.min(width, core.x1 + m),
    y1: Math.min(height, core.y1 + m),
  };
  const coverage = new Float32Array((region.x1 - region.x0) * (region.y1 - region.y0));
  const { x, y, r } = job.stamps;
  for (const i of indices) {
    renderStamp(coverage, region, x[i] as number, y[i] as number, r[i] as number, job.hardness);
  }
  const refined = job.guide
    ? refineCoverage(coverage, region, job.guide, job.guideRadius)
    : coverage;
  applyCoverage(job, coverage, refined, region, core, dirty);
}

/** Max-composites one disc stamp into `cov` (laid out over `region`). */
function renderStamp(
  cov: Float32Array,
  region: Region,
  cx: number,
  cy: number,
  r: number,
  hardness: number,
): void {
  const inner = hardness * r;
  const inner2 = inner * inner;
  const r2 = r * r;
  const falloff = r - inner;
  const stride = region.x1 - region.x0;
  const yStart = Math.max(region.y0, firstPixel(cy, r));
  const yEnd = Math.min(region.y1 - 1, lastPixel(cy, r));
  for (let py = yStart; py <= yEnd; py++) {
    const dy = py + 0.5 - cy;
    const half = Math.sqrt(Math.max(0, r2 - dy * dy));
    const xStart = Math.max(region.x0, firstPixel(cx, half));
    const xEnd = Math.min(region.x1 - 1, lastPixel(cx, half));
    const row = (py - region.y0) * stride - region.x0;
    for (let px = xStart; px <= xEnd; px++) {
      const dx = px + 0.5 - cx;
      const d2 = dx * dx + dy * dy;
      let v = 1;
      if (d2 > inner2) {
        if (d2 >= r2) continue;
        const t = (Math.sqrt(d2) - inner) / falloff;
        v = 1 - t * t * (3 - 2 * t);
      }
      if (v > (cov[row + px] as number)) cov[row + px] = v;
    }
  }
}

/**
 * Snaps coverage to image edges with the colour guided filter. Constant coverage (all 0 or
 * all 1) is a fixed point of the filter, so it is returned unchanged without filtering.
 */
function refineCoverage(
  cov: Float32Array,
  region: Region,
  guide: RgbaImage,
  radius: number,
): Float32Array {
  const first = cov[0] as number;
  if ((first === 0 || first === 1) && cov.every((v) => v === first)) return cov;
  const width = region.x1 - region.x0;
  const height = region.y1 - region.y0;
  const crop = cropRgba(guide, region);
  const refined = guidedFilterColor(crop, { width, height, data: cov }, radius, EDGE_AWARE_EPSILON);
  if (refined.data.length !== cov.length) {
    throw new RangeError(
      `guidedFilterColor returned ${refined.data.length} values, expected ${cov.length}`,
    );
  }
  return refined.data;
}

function cropRgba(image: RgbaImage, region: Region): RgbaImage {
  const width = region.x1 - region.x0;
  const height = region.y1 - region.y0;
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    const src = ((region.y0 + y) * image.width + region.x0) * 4;
    data.set(image.data.subarray(src, src + width * 4), y * width * 4);
  }
  return { width, height, data };
}

/**
 * Blends the tile's coverage into the layer over `core`. Refined (edge-aware) coverage is
 * clamped to [0, 1] and limited to the brush footprint, so a stroke never paints outside
 * its discs. Records the changed pixels in `dirty`.
 */
function applyCoverage(
  job: StrokeJob,
  coverage: Float32Array,
  refined: Float32Array,
  region: Region,
  core: Region,
  dirty: Dirty,
): void {
  const { layer, strength, target } = job;
  const data = layer.data;
  const stride = region.x1 - region.x0;
  for (let y = core.y0; y < core.y1; y++) {
    const covRow = (y - region.y0) * stride - region.x0;
    const layerRow = y * layer.width;
    for (let x = core.x0; x < core.x1; x++) {
      const k = covRow + x;
      if ((coverage[k] as number) <= 0) continue;
      const amount = clamp(refined[k] as number, 0, 1) * strength;
      const old = data[layerRow + x] as number;
      const next = Math.fround(old + amount * (target - old));
      if (next === old) continue;
      data[layerRow + x] = next;
      if (x < dirty.x0) dirty.x0 = x;
      if (x > dirty.x1) dirty.x1 = x;
      if (y < dirty.y0) dirty.y0 = y;
      if (y > dirty.y1) dirty.y1 = y;
    }
  }
}
