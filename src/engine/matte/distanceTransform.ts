/**
 * Exact Euclidean distance transform (Felzenszwalb & Huttenlocher, 2012), O(N).
 * For every pixel, returns the distance to the nearest pixel where `mask` is non-zero.
 * Pixels with no feature pixel anywhere get `Infinity`.
 *
 * Used for circular edge shifting (grow/shrink), sticker outlines and tile planning.
 */
export function distanceTransform(mask: Uint8Array, width: number, height: number): Float32Array {
  if (mask.length !== width * height) {
    throw new RangeError(`distanceTransform: mask length ${mask.length} != ${width}×${height}`);
  }
  const INF = 1e20;
  const n = Math.max(width, height);
  const grid = new Float64Array(width * height);
  for (let i = 0; i < grid.length; i++) grid[i] = mask[i] ? 0 : INF;

  const f = new Float64Array(n);
  const d = new Float64Array(n);
  const v = new Int32Array(n);
  const z = new Float64Array(n + 1);

  // Pass 1: columns.
  for (let x = 0; x < width; x++) {
    for (let y = 0; y < height; y++) f[y] = grid[y * width + x] as number;
    edt1d(f, d, v, z, height);
    for (let y = 0; y < height; y++) grid[y * width + x] = d[y] as number;
  }
  // Pass 2: rows.
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) f[x] = grid[row + x] as number;
    edt1d(f, d, v, z, width);
    for (let x = 0; x < width; x++) grid[row + x] = d[x] as number;
  }

  const out = new Float32Array(width * height);
  for (let i = 0; i < out.length; i++) {
    const sq = grid[i] as number;
    out[i] = sq >= INF / 2 ? Infinity : Math.sqrt(sq);
  }
  return out;
}

/** 1-D squared distance transform of sampled function f (lower envelope of parabolas). */
function edt1d(f: Float64Array, d: Float64Array, v: Int32Array, z: Float64Array, n: number): void {
  let k = 0;
  v[0] = 0;
  z[0] = -Infinity;
  z[1] = Infinity;
  for (let q = 1; q < n; q++) {
    const fq = f[q] as number;
    let s: number;
    for (;;) {
      const vk = v[k] as number;
      s = (fq + q * q - ((f[vk] as number) + vk * vk)) / (2 * q - 2 * vk);
      if (s <= (z[k] as number) && k > 0) {
        k--;
        continue;
      }
      break;
    }
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = Infinity;
  }
  k = 0;
  for (let q = 0; q < n; q++) {
    while ((z[k + 1] as number) < q) k++;
    const vk = v[k] as number;
    d[q] = (q - vk) * (q - vk) + (f[vk] as number);
  }
}
