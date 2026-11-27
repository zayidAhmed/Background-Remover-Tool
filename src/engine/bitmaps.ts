/**
 * Conversions between ImageBitmap (what the UI draws) and RgbaImage/Matte (what the engine
 * computes on). Works in workers via OffscreenCanvas.
 */
import { createRgba, type Matte, type RgbaImage } from './types';

function context2d(width: number, height: number): OffscreenCanvasRenderingContext2D {
  const canvas = new OffscreenCanvas(width, height);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('2D canvas is not available');
  return ctx;
}

/** Reads the pixels of a bitmap (optionally resized with high-quality smoothing). */
export function bitmapToRgba(
  bitmap: ImageBitmap,
  width = bitmap.width,
  height = bitmap.height,
): RgbaImage {
  const ctx = context2d(width, height);
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(bitmap, 0, 0, width, height);
  const { data } = ctx.getImageData(0, 0, width, height, { colorSpace: 'srgb' });
  return { width, height, data };
}

/** Uploads RGBA pixels as an ImageBitmap (straight alpha in, browser premultiplies on draw). */
export function rgbaToBitmap(image: RgbaImage): Promise<ImageBitmap> {
  const data = new Uint8ClampedArray(image.data);
  return createImageBitmap(new ImageData(data, image.width, image.height), {
    premultiplyAlpha: 'default',
  });
}

/** White pixels carrying the matte as alpha: used for the mask view and outline tinting. */
export function matteToWhiteRgba(matte: Matte): RgbaImage {
  const out = createRgba(matte.width, matte.height);
  const d = out.data;
  for (let i = 0; i < matte.data.length; i++) {
    const o = i * 4;
    d[o] = 255;
    d[o + 1] = 255;
    d[o + 2] = 255;
    d[o + 3] = Math.round((matte.data[i] as number) * 255);
  }
  return out;
}

/** Opaque grayscale mask (white = subject) for "export mask only". */
export function matteToGrayRgba(matte: Matte): RgbaImage {
  const out = createRgba(matte.width, matte.height);
  const d = out.data;
  for (let i = 0; i < matte.data.length; i++) {
    const v = Math.round((matte.data[i] as number) * 255);
    const o = i * 4;
    d[o] = v;
    d[o + 1] = v;
    d[o + 2] = v;
    d[o + 3] = 255;
  }
  return out;
}

/** Largest size with the same aspect ratio whose long side is at most maxSide. */
export function fitWithin(
  width: number,
  height: number,
  maxSide: number,
): { width: number; height: number } {
  const longSide = Math.max(width, height);
  if (longSide <= maxSide) return { width, height };
  const s = maxSide / longSide;
  return { width: Math.max(1, Math.round(width * s)), height: Math.max(1, Math.round(height * s)) };
}
