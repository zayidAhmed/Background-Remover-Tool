/**
 * Composition layout: subject bounds, canvas/crop presets and the canvas plan that
 * maps the full-size source image onto the output canvas.
 */
import { assertDimensions, clamp } from '../types';
import type { Matte, Rect } from '../types';

/** Alpha above this counts as subject when measuring bounds (matches the haze floor). */
const DEFAULT_BOUNDS_THRESHOLD = 0.04;
/** Default output cap; larger canvases are scaled down uniformly. */
const DEFAULT_MAX_OUTPUT_PIXELS = 50e6;
const MAX_PADDING = 0.5;

/**
 * Tight bounding box of pixels with alpha > threshold (default 0.04); null if none.
 * Scans inwards from each edge, so a centred subject touches far fewer than N pixels.
 */
export function subjectBounds(
  alpha: Matte,
  threshold: number = DEFAULT_BOUNDS_THRESHOLD,
): Rect | null {
  const { width, height, data } = alpha;
  const rowHasSubject = (y: number): boolean => {
    const row = y * width;
    for (let x = 0; x < width; x++) if ((data[row + x] as number) > threshold) return true;
    return false;
  };

  let top = 0;
  while (top < height && !rowHasSubject(top)) top++;
  if (top === height) return null;
  let bottom = height - 1;
  while (bottom > top && !rowHasSubject(bottom)) bottom--;

  let left = width - 1;
  let right = 0;
  for (let y = top; y <= bottom; y++) {
    const row = y * width;
    for (let x = 0; x < left; x++) {
      if ((data[row + x] as number) > threshold) {
        left = x;
        break;
      }
    }
    for (let x = width - 1; x > right; x--) {
      if ((data[row + x] as number) > threshold) {
        right = x;
        break;
      }
    }
  }
  return { x: left, y: top, width: right - left + 1, height: bottom - top + 1 };
}

/** An output canvas preset offered in the composition panel. */
export interface CanvasPreset {
  readonly id: string;
  readonly label: string;
  /** original = source framing; aspect = fixed ratio, size follows the subject; fixed = exact pixels. */
  readonly kind: 'original' | 'aspect' | 'fixed';
  /** Width / height ratio for `aspect` presets. */
  readonly aspect?: number;
  /** Canvas width in pixels for `fixed` presets. */
  readonly width?: number;
  /** Canvas height in pixels for `fixed` presets. */
  readonly height?: number;
  /** Share of the canvas the subject's larger relative dimension fills (`fixed` presets). */
  readonly subjectFill?: number;
  /** Background the UI should switch to when the preset is chosen. */
  readonly suggestedBackground?: 'transparent' | 'white';
}

/** Built-in presets. Deliberately excludes passport/ID formats, which carry legal requirements. */
export const CANVAS_PRESETS: readonly CanvasPreset[] = [
  { id: 'original', label: 'Original', kind: 'original' },
  { id: 'square', label: 'Square 1:1', kind: 'aspect', aspect: 1 },
  { id: 'portrait', label: 'Portrait 4:5', kind: 'aspect', aspect: 4 / 5 },
  { id: 'landscape', label: 'Landscape 16:9', kind: 'aspect', aspect: 16 / 9 },
  { id: 'story', label: 'Story 9:16', kind: 'aspect', aspect: 9 / 16 },
  {
    id: 'marketplace',
    label: 'Marketplace 2000×2000',
    kind: 'fixed',
    width: 2000,
    height: 2000,
    subjectFill: 0.85,
    suggestedBackground: 'white',
  },
  {
    id: 'shopify',
    label: 'Shopify 2048×2048',
    kind: 'fixed',
    width: 2048,
    height: 2048,
    subjectFill: 0.85,
  },
];

/** Output canvas size plus where to draw the full source image: at (drawX, drawY) scaled by `scale`. */
export interface CanvasPlan {
  readonly width: number;
  readonly height: number;
  readonly drawX: number;
  readonly drawY: number;
  readonly scale: number;
}

/** Inputs for {@link planCanvas}. */
export interface PlanInput {
  imageWidth: number;
  imageHeight: number;
  bounds: Rect | null;
  preset: CanvasPreset;
  autoCrop: boolean;
  /** Margin added on each side as a share of the subject's long side, 0..0.5 (clamped). */
  padding: number;
  /** Output pixel cap (default 50e6); larger plans are scaled down uniformly. */
  maxOutputPixels?: number;
}

/**
 * Plans the output canvas.
 * - original + !autoCrop (or no bounds): identity plan.
 * - original + autoCrop: crop to bounds + padding, clamped to the image.
 * - aspect: smallest canvas of that aspect containing bounds + padding (the whole image,
 *   unpadded, when !autoCrop or bounds are null), subject centred.
 * - fixed: preset width × height; the subject (bounds, or the whole image) is scaled so its
 *   larger relative dimension fills `subjectFill` (default 1) of the canvas, centred.
 *   Padding does not apply; subjectFill controls the margin.
 * Plans above maxOutputPixels are scaled down uniformly. width/height are integers >= 1 and
 * drawX/drawY are integers.
 */
export function planCanvas(input: PlanInput): CanvasPlan {
  const { imageWidth, imageHeight, preset } = input;
  assertDimensions(imageWidth, imageHeight);
  const maxPixels = input.maxOutputPixels ?? DEFAULT_MAX_OUTPUT_PIXELS;
  if (!Number.isFinite(maxPixels) || maxPixels < 1) {
    throw new RangeError(`planCanvas: maxOutputPixels must be >= 1, got ${maxPixels}`);
  }
  const bounds = input.bounds ? clipRect(input.bounds, imageWidth, imageHeight) : null;
  const subject = input.autoCrop ? bounds : null;
  const padding = Number.isFinite(input.padding) ? clamp(input.padding, 0, MAX_PADDING) : 0;
  const plan = limitPixels(basePlan(preset, imageWidth, imageHeight, subject, padding), maxPixels);
  // `+ 0` turns -0 (from rounding or negating 0) into 0 so plans compare and serialise cleanly.
  return { ...plan, drawX: plan.drawX + 0, drawY: plan.drawY + 0 };
}

/** Plan before the output pixel cap; `subject` is null when the whole image is the subject. */
function basePlan(
  preset: CanvasPreset,
  imageWidth: number,
  imageHeight: number,
  subject: Rect | null,
  padding: number,
): CanvasPlan {
  const whole: Rect = { x: 0, y: 0, width: imageWidth, height: imageHeight };
  switch (preset.kind) {
    case 'original':
      return subject
        ? planCrop(padRect(subject, padding), imageWidth, imageHeight)
        : identityPlan(imageWidth, imageHeight);
    case 'aspect':
      return planAspect(subject ? padRect(subject, padding) : whole, requireAspect(preset));
    case 'fixed':
      return planFixed(subject ?? whole, preset);
    default:
      throw new RangeError(
        `Unknown canvas preset kind "${String((preset as { kind: unknown }).kind)}"`,
      );
  }
}

function identityPlan(width: number, height: number): CanvasPlan {
  return { width, height, drawX: 0, drawY: 0, scale: 1 };
}

/** Intersection of `r` with the image, or null when empty. */
function clipRect(r: Rect, width: number, height: number): Rect | null {
  const x0 = Math.max(0, Math.floor(r.x));
  const y0 = Math.max(0, Math.floor(r.y));
  const x1 = Math.min(width, Math.ceil(r.x + r.width));
  const y1 = Math.min(height, Math.ceil(r.y + r.height));
  if (x1 <= x0 || y1 <= y0) return null;
  return { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
}

/** Grows `r` by an integer margin of `padding` × its long side on every side (may leave the image). */
function padRect(r: Rect, padding: number): Rect {
  const pad = Math.round(padding * Math.max(r.width, r.height));
  return { x: r.x - pad, y: r.y - pad, width: r.width + 2 * pad, height: r.height + 2 * pad };
}

function planCrop(region: Rect, imageWidth: number, imageHeight: number): CanvasPlan {
  const crop = clipRect(region, imageWidth, imageHeight);
  if (!crop) return identityPlan(imageWidth, imageHeight);
  return { width: crop.width, height: crop.height, drawX: -crop.x, drawY: -crop.y, scale: 1 };
}

function requireAspect(preset: CanvasPreset): number {
  const { aspect } = preset;
  if (aspect === undefined || !Number.isFinite(aspect) || aspect <= 0) {
    throw new RangeError(`Canvas preset "${preset.id}" needs a positive aspect ratio`);
  }
  return aspect;
}

/** Smallest integer canvas of `aspect` containing `region` (integer rect), region centred. */
function planAspect(region: Rect, aspect: number): CanvasPlan {
  let width: number;
  let height: number;
  if (region.width / region.height > aspect) {
    width = region.width;
    height = Math.max(1, Math.round(width / aspect));
  } else {
    height = region.height;
    width = Math.max(1, Math.round(height * aspect));
  }
  return {
    width,
    height,
    drawX: Math.round((width - region.width) / 2) - region.x,
    drawY: Math.round((height - region.height) / 2) - region.y,
    scale: 1,
  };
}

function planFixed(subject: Rect, preset: CanvasPreset): CanvasPlan {
  const { width, height } = preset;
  if (
    width === undefined ||
    height === undefined ||
    !Number.isInteger(width) ||
    !Number.isInteger(height)
  ) {
    throw new RangeError(`Canvas preset "${preset.id}" needs integer width and height`);
  }
  assertDimensions(width, height);
  const fill = preset.subjectFill ?? 1;
  const scale = fill * Math.min(width / subject.width, height / subject.height);
  return {
    width,
    height,
    drawX: Math.round(width / 2 - (subject.x + subject.width / 2) * scale),
    drawY: Math.round(height / 2 - (subject.y + subject.height / 2) * scale),
    scale,
  };
}

/** Scales a plan down uniformly so width × height <= maxPixels, keeping integer sizes >= 1. */
function limitPixels(plan: CanvasPlan, maxPixels: number): CanvasPlan {
  if (plan.width * plan.height <= maxPixels) return plan;
  const f = Math.sqrt(maxPixels / (plan.width * plan.height));
  let width = Math.max(1, Math.floor(plan.width * f));
  let height = Math.max(1, Math.floor(plan.height * f));
  if (width * height > maxPixels) {
    // One side hit the 1 px floor; shrink the other side to fit.
    if (height === 1) width = Math.max(1, Math.floor(maxPixels));
    else height = Math.max(1, Math.floor(maxPixels / width));
  }
  const factor = Math.min(width / plan.width, height / plan.height);
  return {
    width,
    height,
    drawX: Math.round(plan.drawX * factor),
    drawY: Math.round(plan.drawY * factor),
    scale: plan.scale * factor,
  };
}
