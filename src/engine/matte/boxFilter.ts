/**
 * O(N) box (mean) filter with edge-normalised windows: each output pixel is the mean
 * of the in-bounds pixels in the (2r+1)×(2r+1) window around it. Separable running sums
 * make the cost independent of the radius, which the guided filter and Blur-Fusion
 * foreground estimation rely on for large radii.
 *
 * Returns a new array; the input is never modified.
 */
export function boxFilter(
  src: Float32Array,
  width: number,
  height: number,
  radius: number,
): Float32Array {
  if (src.length !== width * height) {
    throw new RangeError(`boxFilter: buffer length ${src.length} != ${width}×${height}`);
  }
  if (!Number.isFinite(radius) || radius < 0) {
    throw new RangeError(`boxFilter: invalid radius ${radius}`);
  }
  const r = Math.floor(radius);
  if (r === 0) return new Float32Array(src);

  const horizontal = new Float32Array(width * height);
  blurRows(src, horizontal, width, height, r);
  const out = new Float32Array(width * height);
  blurColumns(horizontal, out, width, height, r);
  return out;
}

function blurRows(src: Float32Array, dst: Float32Array, w: number, h: number, r: number): void {
  for (let y = 0; y < h; y++) {
    const row = y * w;
    let sum = 0;
    // Prime the window with pixels [0, r] (clamped to the row length).
    const initialEnd = Math.min(r, w - 1);
    for (let x = 0; x <= initialEnd; x++) sum += src[row + x] as number;
    for (let x = 0; x < w; x++) {
      const left = x - r;
      const right = x + r;
      const count = Math.min(right, w - 1) - Math.max(left, 0) + 1;
      dst[row + x] = sum / count;
      // Slide: add the pixel entering on the right, drop the one leaving on the left.
      if (right + 1 < w) sum += src[row + right + 1] as number;
      if (left >= 0) sum -= src[row + left] as number;
    }
  }
}

function blurColumns(src: Float32Array, dst: Float32Array, w: number, h: number, r: number): void {
  // Process all columns at once, row by row, for cache-friendly access.
  const sums = new Float64Array(w);
  const initialEnd = Math.min(r, h - 1);
  for (let y = 0; y <= initialEnd; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) sums[x] = (sums[x] as number) + (src[row + x] as number);
  }
  for (let y = 0; y < h; y++) {
    const top = y - r;
    const bottom = y + r;
    const count = Math.min(bottom, h - 1) - Math.max(top, 0) + 1;
    const row = y * w;
    for (let x = 0; x < w; x++) dst[row + x] = (sums[x] as number) / count;
    if (bottom + 1 < h) {
      const add = (bottom + 1) * w;
      for (let x = 0; x < w; x++) sums[x] = (sums[x] as number) + (src[add + x] as number);
    }
    if (top >= 0) {
      const sub = top * w;
      for (let x = 0; x < w; x++) sums[x] = (sums[x] as number) - (src[sub + x] as number);
    }
  }
}
