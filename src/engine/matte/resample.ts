import { assertDimensions, createRgba, type RgbaImage } from '../types';

/**
 * Bilinear resize of a single-channel float image using pixel-centre alignment
 * (same convention as OpenCV/PyTorch `align_corners=False`), clamping at the borders.
 * Returns a new array.
 */
export function resizeFloatBilinear(
  src: Float32Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number,
): Float32Array {
  assertDimensions(srcW, srcH);
  assertDimensions(dstW, dstH);
  if (src.length !== srcW * srcH) {
    throw new RangeError(`resizeFloatBilinear: buffer length ${src.length} != ${srcW}×${srcH}`);
  }
  if (srcW === dstW && srcH === dstH) return new Float32Array(src);

  const out = new Float32Array(dstW * dstH);
  const scaleX = srcW / dstW;
  const scaleY = srcH / dstH;

  // Precompute horizontal sample positions and weights once per column.
  const x0s = new Int32Array(dstW);
  const x1s = new Int32Array(dstW);
  const fxs = new Float32Array(dstW);
  for (let x = 0; x < dstW; x++) {
    const sx = Math.min(Math.max((x + 0.5) * scaleX - 0.5, 0), srcW - 1);
    const x0 = Math.floor(sx);
    x0s[x] = x0;
    x1s[x] = Math.min(x0 + 1, srcW - 1);
    fxs[x] = sx - x0;
  }

  for (let y = 0; y < dstH; y++) {
    const sy = Math.min(Math.max((y + 0.5) * scaleY - 0.5, 0), srcH - 1);
    const y0 = Math.floor(sy);
    const y1 = Math.min(y0 + 1, srcH - 1);
    const fy = sy - y0;
    const row0 = y0 * srcW;
    const row1 = y1 * srcW;
    const outRow = y * dstW;
    for (let x = 0; x < dstW; x++) {
      const x0 = x0s[x] as number;
      const x1 = x1s[x] as number;
      const fx = fxs[x] as number;
      const top = (src[row0 + x0] as number) * (1 - fx) + (src[row0 + x1] as number) * fx;
      const bottom = (src[row1 + x0] as number) * (1 - fx) + (src[row1 + x1] as number) * fx;
      out[outRow + x] = top * (1 - fy) + bottom * fy;
    }
  }
  return out;
}

/**
 * Area-average (box) resize of an RGBA image. Downscaling averages every source pixel
 * that overlaps each destination pixel (weighted by overlap), which avoids the aliasing
 * a plain bilinear downscale produces. Upscaling falls back to nearest-area sampling.
 */
export function resizeRgbaArea(src: RgbaImage, dstW: number, dstH: number): RgbaImage {
  assertDimensions(dstW, dstH);
  const { width: srcW, height: srcH, data } = src;
  const out = createRgba(dstW, dstH);
  if (srcW === dstW && srcH === dstH) {
    out.data.set(data);
    return out;
  }

  const scaleX = srcW / dstW;
  const scaleY = srcH / dstH;
  const acc = new Float64Array(4);

  for (let y = 0; y < dstH; y++) {
    const sy0 = y * scaleY;
    const sy1 = sy0 + scaleY;
    for (let x = 0; x < dstW; x++) {
      const sx0 = x * scaleX;
      const sx1 = sx0 + scaleX;
      acc.fill(0);
      let weightSum = 0;
      const yStart = Math.floor(sy0);
      const yEnd = Math.min(Math.ceil(sy1), srcH);
      const xStart = Math.floor(sx0);
      const xEnd = Math.min(Math.ceil(sx1), srcW);
      for (let yy = yStart; yy < yEnd; yy++) {
        const wy = Math.min(yy + 1, sy1) - Math.max(yy, sy0);
        if (wy <= 0) continue;
        for (let xx = xStart; xx < xEnd; xx++) {
          const wx = Math.min(xx + 1, sx1) - Math.max(xx, sx0);
          if (wx <= 0) continue;
          const weight = wx * wy;
          const i = (yy * srcW + xx) * 4;
          acc[0] = (acc[0] as number) + (data[i] as number) * weight;
          acc[1] = (acc[1] as number) + (data[i + 1] as number) * weight;
          acc[2] = (acc[2] as number) + (data[i + 2] as number) * weight;
          acc[3] = (acc[3] as number) + (data[i + 3] as number) * weight;
          weightSum += weight;
        }
      }
      const o = (y * dstW + x) * 4;
      for (let c = 0; c < 4; c++) out.data[o + c] = (acc[c] as number) / weightSum;
    }
  }
  return out;
}

/** Splits an RGBA image into three float planes (R, G, B) scaled to [0, 1]. */
export function rgbaToPlanarFloat(src: RgbaImage): [Float32Array, Float32Array, Float32Array] {
  const n = src.width * src.height;
  const r = new Float32Array(n);
  const g = new Float32Array(n);
  const b = new Float32Array(n);
  const d = src.data;
  for (let i = 0; i < n; i++) {
    r[i] = (d[i * 4] as number) / 255;
    g[i] = (d[i * 4 + 1] as number) / 255;
    b[i] = (d[i * 4 + 2] as number) / 255;
  }
  return [r, g, b];
}

/** Rec. 709 luma in [0, 1]. */
export function rgbaToLuma(src: RgbaImage): Float32Array {
  const n = src.width * src.height;
  const out = new Float32Array(n);
  const d = src.data;
  for (let i = 0; i < n; i++) {
    out[i] =
      (0.2126 * (d[i * 4] as number) +
        0.7152 * (d[i * 4 + 1] as number) +
        0.0722 * (d[i * 4 + 2] as number)) /
      255;
  }
  return out;
}
