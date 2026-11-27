/**
 * Composition effects geometry: sticker outline mask, drop shadow and ground shadow.
 * Pure functions; painting happens in render.ts.
 */
import { createMatte } from '../types';
import type { Matte, Rect } from '../types';
import { distanceTransform } from '../matte/distanceTransform';
import type { CanvasPlan } from './layout';

/** Alpha at or above this is "solid subject" for the outline. */
const SOLID_ALPHA = 0.5;

/**
 * Sticker outline mask at source resolution. A pixel's ring value is 1 within `widthPx` of the
 * solid subject (alpha >= 0.5), falling linearly to 0 over one more pixel (anti-aliased edge),
 * measured with the exact Euclidean distance transform. The result is max(ring, alpha), so the
 * outline also backs semi-transparent subject pixels and can be drawn behind the subject.
 * `widthPx <= 0` (or NaN) returns all zeros. The distance transform only runs on the solid
 * subject's bounding box grown by the outline reach, which bounds memory for small subjects.
 */
export function outlineMatte(alpha: Matte, widthPx: number): Matte {
  const { width, height, data } = alpha;
  if (!(widthPx > 0)) return createMatte(width, height);

  const out: Matte = { width, height, data: new Float32Array(data) };
  const solid = solidBounds(alpha);
  if (!solid) return out;

  const reach = Math.ceil(widthPx) + 1;
  const x0 = Math.max(0, solid.x - reach);
  const y0 = Math.max(0, solid.y - reach);
  const rw = Math.min(width, solid.x + solid.width + reach) - x0;
  const rh = Math.min(height, solid.y + solid.height + reach) - y0;

  const mask = new Uint8Array(rw * rh);
  for (let y = 0; y < rh; y++) {
    const src = (y + y0) * width + x0;
    const dst = y * rw;
    for (let x = 0; x < rw; x++) mask[dst + x] = (data[src + x] as number) >= SOLID_ALPHA ? 1 : 0;
  }
  const dist = distanceTransform(mask, rw, rh);

  const edge = widthPx + 1;
  for (let y = 0; y < rh; y++) {
    const row = (y + y0) * width + x0;
    const dRow = y * rw;
    for (let x = 0; x < rw; x++) {
      const ring = edge - (dist[dRow + x] as number);
      if (ring <= 0) continue;
      const i = row + x;
      const value = ring >= 1 ? 1 : ring;
      if (value > (out.data[i] as number)) out.data[i] = value;
    }
  }
  return out;
}

/** Bounding box of pixels with alpha >= 0.5, or null. */
function solidBounds(alpha: Matte): Rect | null {
  const { width, height, data } = alpha;
  let left = width;
  let right = -1;
  let top = -1;
  let bottom = -1;
  for (let y = 0; y < height; y++) {
    const row = y * width;
    for (let x = 0; x < width; x++) {
      if ((data[row + x] as number) < SOLID_ALPHA) continue;
      if (top < 0) top = y;
      bottom = y;
      if (x < left) left = x;
      if (x > right) right = x;
    }
  }
  if (top < 0) return null;
  return { x: left, y: top, width: right - left + 1, height: bottom - top + 1 };
}

/** Drop shadow cast by the subject (or by subject + outline when the outline is on). */
export interface DropShadowParams {
  /** Direction the shadow falls, degrees: 0 = right, 90 = straight down. */
  angleDeg: number;
  /** Offset as a share of the subject's long side. */
  distance: number;
  /** Blur as a share of the subject's long side. */
  blur: number;
  /** 0..1 */
  opacity: number;
  /** CSS colour. */
  color: string;
}

/**
 * Drop shadow offset and blur in canvas pixels. `subject` is in source pixels and `scale` is the
 * plan scale. `blurPx` is meant for `shadowBlur` (Gaussian sigma = blurPx / 2) and is never < 0.
 */
export function dropShadowGeometry(
  params: DropShadowParams,
  subject: Rect,
  scale: number,
): { dx: number; dy: number; blurPx: number } {
  const longSide = Math.max(subject.width, subject.height) * scale;
  const distance = params.distance * longSide;
  const angle = (params.angleDeg * Math.PI) / 180;
  return {
    dx: Math.cos(angle) * distance,
    dy: Math.sin(angle) * distance,
    blurPx: Math.max(0, params.blur * longSide),
  };
}

/** Soft elliptical contact shadow under the subject. */
export interface GroundShadowParams {
  /** Ellipse width as a share of the subject width. */
  width: number;
  /** Ellipse height as a share of the subject width. */
  height: number;
  /** Blur as a share of the subject width. */
  blur: number;
  /** 0..1 */
  opacity: number;
  /** Vertical offset of the ellipse centre from the subject's bottom edge, share of subject height. */
  offsetY: number;
}

/**
 * Ground shadow ellipse in canvas pixels: centred horizontally on the subject, at its bottom edge
 * plus offsetY. `blurPx` is a CSS `blur()` radius. Radii and blur are never negative.
 */
export function groundShadowEllipse(
  params: GroundShadowParams,
  subject: Rect,
  plan: CanvasPlan,
): { cx: number; cy: number; rx: number; ry: number; blurPx: number } {
  const subjectWidth = subject.width * plan.scale;
  const subjectHeight = subject.height * plan.scale;
  return {
    cx: plan.drawX + (subject.x + subject.width / 2) * plan.scale,
    cy: plan.drawY + (subject.y + subject.height) * plan.scale + params.offsetY * subjectHeight,
    rx: Math.max(0, (params.width * subjectWidth) / 2),
    ry: Math.max(0, (params.height * subjectWidth) / 2),
    blurPx: Math.max(0, params.blur * subjectWidth),
  };
}
