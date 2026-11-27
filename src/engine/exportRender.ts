/**
 * Full-resolution export: lays out the canvas, paints the composition and encodes it.
 * Shares planCanvas/renderComposition with the UI preview so both always agree.
 */
import { outlineMatte } from './compose/effects';
import { encodeCanvas } from './compose/exportImage';
import { CANVAS_PRESETS, planCanvas, subjectBounds } from './compose/layout';
import {
  renderComposition,
  type Background,
  type Composition,
  type Context2D,
} from './compose/render';
import { matteToWhiteRgba } from './bitmaps';
import type {
  ExportRequestOptions,
  SerializableBackground,
  StyleIntent,
} from './inference/protocol';
import type { Matte, RgbaImage } from './types';

export interface CompositeInput {
  readonly foreground: ImageBitmap;
  readonly original: ImageBitmap;
  readonly alpha: Matte;
  readonly outline: ImageBitmap | undefined;
  readonly options: ExportRequestOptions;
}

function canvasWithContext(
  width: number,
  height: number,
): { canvas: OffscreenCanvas; ctx: OffscreenCanvasRenderingContext2D } {
  const canvas = new OffscreenCanvas(width, height);
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('2D canvas is not available');
  return { canvas, ctx };
}

/** Resolves a background that crossed the worker boundary (image backgrounds arrive as Blobs). */
export async function resolveBackground(background: SerializableBackground): Promise<Background> {
  if (background.type !== 'image') return background;
  const image = await createImageBitmap(background.blob);
  return {
    type: 'image',
    image,
    imageWidth: image.width,
    imageHeight: image.height,
    fit: background.fit,
  };
}

/** Builds the optional outline bitmap for a style. */
export async function effectsForRender(
  alpha: Matte,
  style: StyleIntent,
  toBitmap: (image: RgbaImage) => Promise<ImageBitmap>,
): Promise<{ outline: ImageBitmap | undefined }> {
  if (!style.outline || style.outline.widthPx <= 0) return { outline: undefined };
  return { outline: await toBitmap(matteToWhiteRgba(outlineMatte(alpha, style.outline.widthPx))) };
}

export const renderExport = {
  /** Encodes an opaque grayscale mask bitmap as PNG at its own size. */
  async mask(maskBitmap: ImageBitmap): Promise<Blob> {
    const { canvas, ctx } = canvasWithContext(maskBitmap.width, maskBitmap.height);
    ctx.drawImage(maskBitmap, 0, 0);
    maskBitmap.close();
    return encodeCanvas(canvas, 'png');
  },

  /** Lays out, paints and encodes the final composition at full resolution. */
  async composite(input: CompositeInput): Promise<{ blob: Blob; width: number; height: number }> {
    const { options, alpha } = input;
    const preset =
      CANVAS_PRESETS.find((p) => p.id === options.layout.presetId) ?? CANVAS_PRESETS[0];
    if (!preset) throw new Error('No canvas presets are defined');
    const bounds = subjectBounds(alpha);
    const plan = planCanvas({
      imageWidth: alpha.width,
      imageHeight: alpha.height,
      bounds,
      preset,
      autoCrop: options.layout.autoCrop,
      padding: options.layout.padding,
    });
    const requested = await resolveBackground(options.style.background);
    // JPEG has no alpha channel: flatten transparent exports onto white.
    const background: Background =
      options.format === 'jpeg' && requested.type === 'transparent'
        ? { type: 'color', color: '#ffffff' }
        : requested;

    const composition: Composition = {
      plan,
      background,
      subjectBounds: bounds,
      ...(options.style.dropShadow ? { dropShadow: options.style.dropShadow } : {}),
      ...(options.style.groundShadow ? { groundShadow: options.style.groundShadow } : {}),
      ...(options.style.outline ? { outline: options.style.outline } : {}),
    };
    const { canvas, ctx } = canvasWithContext(plan.width, plan.height);
    try {
      renderComposition(
        ctx as unknown as Context2D,
        {
          foreground: input.foreground,
          original: input.original,
          ...(input.outline ? { outline: input.outline } : {}),
          sourceWidth: alpha.width,
          sourceHeight: alpha.height,
        },
        composition,
        (w, h) => {
          const scratch = canvasWithContext(w, h);
          return { canvas: scratch.canvas, ctx: scratch.ctx as unknown as Context2D };
        },
      );
      const blob = await encodeCanvas(canvas, options.format, options.quality);
      return { blob, width: plan.width, height: plan.height };
    } finally {
      input.foreground.close();
      input.outline?.close();
      if (background.type === 'image' && background.image instanceof ImageBitmap)
        background.image.close();
    }
  },
};
