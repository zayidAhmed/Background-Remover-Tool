/**
 * Preview composition: paints what the export will look like, at preview resolution, using
 * the same planCanvas/renderComposition code as the full-resolution export.
 */
import { CANVAS_PRESETS, planCanvas, type CanvasPlan } from '../../engine/compose/layout';
import {
  renderComposition,
  type Background,
  type Composition,
  type Context2D,
} from '../../engine/compose/render';
import type { RenderOutput } from '../../engine/inference/protocol';
import type { LayoutState, PreviewImage, StyleState, UiBackground } from '../../app/store';
import { identityPlan } from './viewportMath';

/** Preview canvases are capped at this many pixels (fixed presets can ask for more). */
export const PREVIEW_MAX_PIXELS = 2560 * 2560;

export function presetById(id: string) {
  return CANVAS_PRESETS.find((p) => p.id === id) ?? CANVAS_PRESETS[0]!;
}

/** Plan for the composed preview (result view). */
export function previewPlan(render: RenderOutput, layout: LayoutState): CanvasPlan {
  return planCanvas({
    imageWidth: render.width,
    imageHeight: render.height,
    bounds: render.bounds,
    preset: presetById(layout.presetId),
    autoCrop: layout.autoCrop,
    padding: layout.padding,
    maxOutputPixels: PREVIEW_MAX_PIXELS,
  });
}

/**
 * Full-resolution output size for the current layout: the render bounds are scaled up to the
 * working image size, mirroring what the worker computes at export time.
 */
export function outputSize(
  render: RenderOutput,
  layout: LayoutState,
  full: { width: number; height: number },
): { width: number; height: number } {
  const sx = full.width / render.width;
  const sy = full.height / render.height;
  const bounds = render.bounds
    ? {
        x: Math.floor(render.bounds.x * sx),
        y: Math.floor(render.bounds.y * sy),
        width: Math.max(1, Math.round(render.bounds.width * sx)),
        height: Math.max(1, Math.round(render.bounds.height * sy)),
      }
    : null;
  const plan = planCanvas({
    imageWidth: full.width,
    imageHeight: full.height,
    bounds,
    preset: presetById(layout.presetId),
    autoCrop: layout.autoCrop,
    padding: layout.padding,
  });
  return { width: plan.width, height: plan.height };
}

function toBackground(background: UiBackground): Background {
  if (background.type !== 'image') return background;
  return {
    type: 'image',
    image: background.bitmap,
    imageWidth: background.bitmap.width,
    imageHeight: background.bitmap.height,
    fit: background.fit,
  };
}

function scratchFactory(
  w: number,
  h: number,
): { canvas: OffscreenCanvas | HTMLCanvasElement; ctx: Context2D } {
  const canvas =
    typeof OffscreenCanvas === 'undefined'
      ? document.createElement('canvas')
      : new OffscreenCanvas(w, h);
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d') as unknown as Context2D | null;
  if (!ctx) throw new Error('2D canvas is not available');
  return { canvas, ctx };
}

export interface PreviewInput {
  readonly render: RenderOutput;
  readonly original: PreviewImage;
  readonly style: StyleState;
  readonly plan: CanvasPlan;
  /** Full-resolution working width, to scale the outline width into preview pixels. */
  readonly fullWidth: number;
}

/** Paints the composition into `canvas`, resizing it to the plan. */
export function paintPreview(canvas: HTMLCanvasElement, input: PreviewInput): void {
  const { render, original, style, plan } = input;
  if (canvas.width !== plan.width) canvas.width = plan.width;
  if (canvas.height !== plan.height) canvas.height = plan.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  const previewScale = render.width / Math.max(1, input.fullWidth);
  const { enabled: dropOn, ...drop } = style.dropShadow;
  const { enabled: groundOn, ...ground } = style.groundShadow;
  const outlineOn = style.outline.enabled && render.outline !== undefined;
  const composition: Composition = {
    plan,
    background: toBackground(style.background),
    subjectBounds: render.bounds,
    ...(dropOn ? { dropShadow: drop } : {}),
    ...(groundOn ? { groundShadow: ground } : {}),
    ...(outlineOn
      ? {
          outline: {
            widthPx: Math.max(1, style.outline.widthPx * previewScale),
            color: style.outline.color,
          },
        }
      : {}),
  };
  renderComposition(
    ctx as unknown as Context2D,
    {
      foreground: render.foreground,
      original: original.bitmap,
      ...(outlineOn && render.outline ? { outline: render.outline } : {}),
      sourceWidth: render.width,
      sourceHeight: render.height,
    },
    composition,
    scratchFactory,
  );
}

/** Paints the alpha mask as white-on-black. */
export function paintMask(canvas: HTMLCanvasElement, render: RenderOutput): void {
  const plan = identityPlan(render);
  canvas.width = plan.width;
  canvas.height = plan.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.fillStyle = '#000';
  ctx.fillRect(0, 0, plan.width, plan.height);
  ctx.drawImage(render.mask, 0, 0, plan.width, plan.height);
}

/** Paints a bitmap 1:1 into the canvas, resized to `size`. */
export function paintBitmap(
  canvas: HTMLCanvasElement,
  bitmap: ImageBitmap,
  size: { width: number; height: number },
): void {
  canvas.width = size.width;
  canvas.height = size.height;
  const ctx = canvas.getContext('2d');
  if (!ctx) return;
  ctx.imageSmoothingQuality = 'high';
  ctx.clearRect(0, 0, size.width, size.height);
  ctx.drawImage(bitmap, 0, 0, size.width, size.height);
}
