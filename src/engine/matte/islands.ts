import type { Matte } from '../types';

/** Options for {@link removeSpecks}. */
export interface SpeckOptions {
  /** Pixels with alpha above this count as solid foreground (default 0.5). */
  threshold?: number;
  /** Foreground components whose SOLID area (pixels > threshold) is smaller than this many pixels are removed. */
  minArea: number;
  /** Pixels with alpha above this belong to a component's footprint (default 0.02), so faint fringes around a removed speck are removed with it. */
  footprintThreshold?: number;
  /** Also fill enclosed background holes (not touching the image border) whose area is below minArea (default false). */
  fillHoles?: boolean;
}

const DEFAULT_THRESHOLD = 0.5;
const DEFAULT_FOOTPRINT_THRESHOLD = 0.02;
const INITIAL_LABEL_CAPACITY = 1024;

type Connectivity = 4 | 8;

interface ResolvedSpeckOptions {
  readonly threshold: number;
  readonly footprint: number;
  readonly minArea: number;
  readonly fillHoles: boolean;
}

/**
 * Removes small disconnected foreground specks and optionally fills small enclosed holes.
 *
 * Components are 8-connected regions of the footprint (alpha > footprintThreshold), so
 * faint fringes go with their speck and a small solid clump joined to the subject by
 * semi-transparent strands (hair) is kept. A component is removed (set to 0) when its
 * solid area is in (0, minArea); the largest component (all components tied for
 * largest) is never removed, and footprint regions with no solid pixel are not
 * foreground and are left untouched.
 *
 * With `fillHoles`, background regions (alpha <= threshold, 4-connected, the dual of
 * 8-connected foreground) that do not touch the image border and have fewer than
 * `minArea` pixels are set to 1. Holes are measured after speck removal, so a speck
 * inside a small hole is filled over. Two-pass union-find labelling, O(N), no recursion.
 *
 * @param matte Input matte; never modified.
 * @param options Thresholds and area limits; see {@link SpeckOptions}.
 * @returns A new matte with the same dimensions.
 * @throws RangeError for invalid options or a malformed matte buffer.
 */
export function removeSpecks(matte: Matte, options: SpeckOptions): Matte {
  assertMatteBuffer(matte, 'removeSpecks');
  const settings = resolveOptions(options);
  const { width, height, data } = matte;
  const out = new Float32Array(data);
  if (settings.minArea <= 0) return { width, height, data: out };

  const labels = new Int32Array(out.length);
  const mask = new Uint8Array(out.length);
  removeSmallComponents(out, width, height, settings, labels, mask);
  if (settings.fillHoles) fillSmallHoles(out, width, height, settings, labels, mask);
  return { width, height, data: out };
}

function resolveOptions(options: SpeckOptions): ResolvedSpeckOptions {
  const { minArea } = options;
  if (!Number.isFinite(minArea) || minArea < 0) {
    throw new RangeError(`removeSpecks: minArea must be a finite number >= 0, got ${minArea}`);
  }
  const threshold = unitInterval(options.threshold ?? DEFAULT_THRESHOLD, 'threshold');
  const footprint = unitInterval(
    options.footprintThreshold ?? DEFAULT_FOOTPRINT_THRESHOLD,
    'footprintThreshold',
  );
  // Compare in float32 precision so a pixel stored exactly at a threshold is not "above" it.
  // The footprint never excludes solid pixels.
  return {
    threshold: Math.fround(threshold),
    footprint: Math.fround(Math.min(footprint, threshold)),
    minArea,
    fillHoles: options.fillHoles ?? false,
  };
}

function unitInterval(value: number, name: string): number {
  if (!Number.isFinite(value) || value < 0 || value > 1) {
    throw new RangeError(`removeSpecks: ${name} must be within [0, 1], got ${value}`);
  }
  return value;
}

/** Zeroes footprint components whose solid area is in (0, minArea), except the largest. */
function removeSmallComponents(
  alpha: Float32Array,
  w: number,
  h: number,
  settings: ResolvedSpeckOptions,
  labels: Int32Array,
  mask: Uint8Array,
): void {
  for (let i = 0; i < alpha.length; i++)
    mask[i] = (alpha[i] as number) > settings.footprint ? 1 : 0;
  const count = labelComponents(mask, w, h, 8, labels);
  if (count === 0) return;

  const solidArea = new Float64Array(count + 1);
  for (let i = 0; i < alpha.length; i++) {
    const label = labels[i] as number;
    if (label !== 0 && (alpha[i] as number) > settings.threshold) solidArea[label] += 1;
  }
  let largest = 0;
  for (let l = 1; l <= count; l++) largest = Math.max(largest, solidArea[l] as number);

  const remove = new Uint8Array(count + 1);
  let anyRemoved = false;
  for (let l = 1; l <= count; l++) {
    const area = solidArea[l] as number;
    if (area > 0 && area < settings.minArea && area < largest) {
      remove[l] = 1;
      anyRemoved = true;
    }
  }
  if (!anyRemoved) return;
  for (let i = 0; i < alpha.length; i++) if (remove[labels[i] as number] === 1) alpha[i] = 0;
}

/** Sets enclosed background components smaller than minArea to fully opaque. */
function fillSmallHoles(
  alpha: Float32Array,
  w: number,
  h: number,
  settings: ResolvedSpeckOptions,
  labels: Int32Array,
  mask: Uint8Array,
): void {
  for (let i = 0; i < alpha.length; i++)
    mask[i] = (alpha[i] as number) > settings.threshold ? 0 : 1;
  const count = labelComponents(mask, w, h, 4, labels);
  if (count === 0) return;

  const area = new Float64Array(count + 1);
  for (let i = 0; i < alpha.length; i++) area[labels[i] as number] += 1;
  const touchesBorder = markBorderLabels(labels, w, h, count);

  const fill = new Uint8Array(count + 1);
  let anyFilled = false;
  for (let l = 1; l <= count; l++) {
    if (touchesBorder[l] === 0 && (area[l] as number) < settings.minArea) {
      fill[l] = 1;
      anyFilled = true;
    }
  }
  if (!anyFilled) return;
  for (let i = 0; i < alpha.length; i++) if (fill[labels[i] as number] === 1) alpha[i] = 1;
}

function markBorderLabels(labels: Int32Array, w: number, h: number, count: number): Uint8Array {
  const touches = new Uint8Array(count + 1);
  const lastRow = (h - 1) * w;
  for (let x = 0; x < w; x++) {
    touches[labels[x] as number] = 1;
    touches[labels[lastRow + x] as number] = 1;
  }
  for (let y = 0; y < h; y++) {
    touches[labels[y * w] as number] = 1;
    touches[labels[y * w + w - 1] as number] = 1;
  }
  return touches;
}

/**
 * Two-pass connected-component labelling of `mask` (non-zero = member) into `labels`
 * (0 = not a member, 1..count otherwise). Returns the component count.
 */
function labelComponents(
  mask: Uint8Array,
  w: number,
  h: number,
  connectivity: Connectivity,
  labels: Int32Array,
): number {
  const forest = new LabelForest();
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      const i = row + x;
      if (mask[i] === 0) labels[i] = 0;
      else if (connectivity === 8) labels[i] = provisional8(labels, forest, i, x, y, w);
      else labels[i] = provisional4(labels, forest, i, x, y, w);
    }
  }
  const { map, count } = forest.compact();
  for (let i = 0; i < labels.length; i++) labels[i] = map[labels[i] as number] as number;
  return count;
}

/**
 * Provisional label for an 8-connected pixel. Every already-labelled pixel is in the
 * same set as its earlier 8-neighbours, so a labelled north neighbour already joins
 * west, north-west and north-east; otherwise only (west | north-west) and north-east
 * can belong to different sets.
 */
function provisional8(
  labels: Int32Array,
  forest: LabelForest,
  i: number,
  x: number,
  y: number,
  w: number,
): number {
  const hasUp = y > 0;
  const north = hasUp ? (labels[i - w] as number) : 0;
  if (north !== 0) return north;
  const west = x > 0 ? (labels[i - 1] as number) : 0;
  const westish = west !== 0 ? west : hasUp && x > 0 ? (labels[i - w - 1] as number) : 0;
  const northEast = hasUp && x + 1 < w ? (labels[i - w + 1] as number) : 0;
  if (westish !== 0) {
    if (northEast !== 0) forest.union(westish, northEast);
    return westish;
  }
  return northEast !== 0 ? northEast : forest.make();
}

function provisional4(
  labels: Int32Array,
  forest: LabelForest,
  i: number,
  x: number,
  y: number,
  w: number,
): number {
  const north = y > 0 ? (labels[i - w] as number) : 0;
  const west = x > 0 ? (labels[i - 1] as number) : 0;
  if (north !== 0) {
    if (west !== 0 && west !== north) forest.union(north, west);
    return north;
  }
  return west !== 0 ? west : forest.make();
}

/**
 * Growable union-find over provisional labels (index 0 is reserved for "none").
 * Union always links the larger root under the smaller, and path halving only moves
 * links towards smaller labels, so `parent[l] <= l` holds throughout; `compact`
 * relies on that to resolve every label in one increasing pass.
 */
class LabelForest {
  private parent = new Int32Array(INITIAL_LABEL_CAPACITY);
  private next = 1;

  make(): number {
    if (this.next === this.parent.length) {
      const grown = new Int32Array(this.parent.length * 2);
      grown.set(this.parent);
      this.parent = grown;
    }
    const label = this.next;
    this.next += 1;
    this.parent[label] = label;
    return label;
  }

  union(a: number, b: number): void {
    const ra = this.find(a);
    const rb = this.find(b);
    if (ra < rb) this.parent[rb] = ra;
    else if (rb < ra) this.parent[ra] = rb;
  }

  /** Maps each provisional label to a compact id 1..count (map[0] = 0). Consumes the forest. */
  compact(): { readonly map: Int32Array; readonly count: number } {
    const parent = this.parent;
    let count = 0;
    for (let l = 1; l < this.next; l++) {
      const p = parent[l] as number;
      // Roots get a fresh id; others copy their (already compacted) smaller parent's id.
      parent[l] = p === l ? ++count : (parent[p] as number);
    }
    return { map: parent, count };
  }

  private find(label: number): number {
    const parent = this.parent;
    let x = label;
    while (parent[x] !== x) {
      const grandparent = parent[parent[x] as number] as number;
      parent[x] = grandparent;
      x = grandparent;
    }
    return x;
  }
}

function assertMatteBuffer(matte: Matte, fn: string): void {
  if (matte.data.length !== matte.width * matte.height) {
    throw new RangeError(
      `${fn}: buffer length ${matte.data.length} != ${matte.width}×${matte.height}`,
    );
  }
}
