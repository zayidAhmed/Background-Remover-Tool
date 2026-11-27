/**
 * Matte refinement pipeline (plan steps 5–7): edge-aware upscale, haze cleanup, speck
 * removal, edge shift, feather, manual brush edits, then colour decontamination.
 * Pure function of its inputs, so slider changes re-run only this, never the model.
 */
import { estimateForeground } from './matte/blurFusion';
import { guidedUpsample } from './matte/guidedFilter';
import { applyLevels } from './matte/levels';
import { featherMatte, shiftEdge } from './matte/morphology';
import { removeSpecks } from './matte/islands';
import { resizeFloatBilinear } from './matte/resample';
import { applyEdits, rasterizeStrokes, type BrushStroke } from './editing/brush';
import { createRgba, type Matte, type RefineSettings, type RgbaImage } from './types';

export interface PipelineInput {
  /** Colour guide at the TARGET size (preview or full resolution). */
  readonly guide: RgbaImage;
  /** Model matte at model resolution, or a full-resolution matte from HD edges. */
  readonly baseMatte: Matte;
  readonly settings: RefineSettings;
  readonly strokes: readonly BrushStroke[];
  /**
   * Target pixels per full-resolution pixel (1 for export, <1 for previews), so pixel-based
   * settings (edge shift, feather) look the same at every size.
   */
  readonly scale: number;
}

export interface PipelineOutput {
  readonly alpha: Matte;
  /** RGBA cut-out: RGB = (decontaminated) foreground colour, A = alpha. */
  readonly foreground: RgbaImage;
}

/** Step 5: edge-aware upscale of the base matte to the guide's size. */
export function upscaleMatte(guide: RgbaImage, base: Matte, settings: RefineSettings): Matte {
  const longSide = Math.max(guide.width, guide.height);
  const radius = Math.round(settings.edgeSnap * longSide);
  if (radius >= 1) {
    return guidedUpsample(guide, base, { radius, epsilon: settings.edgeSnapEpsilon });
  }
  return {
    width: guide.width,
    height: guide.height,
    data: resizeFloatBilinear(base.data, base.width, base.height, guide.width, guide.height),
  };
}

/** Step 6: haze levels, speck removal, edge shift and feather. */
export function cleanupMatte(matte: Matte, settings: RefineSettings, scale: number): Matte {
  let out = applyLevels(matte, settings.hazeLow, settings.hazeHigh);
  if (settings.speckArea > 0) {
    const minArea = Math.max(1, Math.round(settings.speckArea * out.width * out.height));
    out = removeSpecks(out, { minArea });
  }
  const shift = settings.edgeShift * scale;
  if (Math.abs(shift) >= 0.25) out = shiftEdge(out, shift);
  const feather = settings.feather * scale;
  if (feather >= 0.25) out = featherMatte(out, feather);
  return out;
}

/** Combines a guide with an alpha matte without colour estimation. */
export function attachAlpha(guide: RgbaImage, alpha: Matte): RgbaImage {
  const out = createRgba(guide.width, guide.height);
  out.data.set(guide.data);
  for (let i = 0; i < alpha.data.length; i++) {
    out.data[i * 4 + 3] = Math.round((alpha.data[i] as number) * 255);
  }
  return out;
}

/** Runs the full refinement pipeline. */
export function refineMatte(input: PipelineInput): PipelineOutput {
  const { guide, settings } = input;
  const upscaled = upscaleMatte(guide, input.baseMatte, settings);
  const cleaned = cleanupMatte(upscaled, settings, input.scale);
  const alpha =
    input.strokes.length > 0
      ? applyEdits(cleaned, rasterizeStrokes(input.strokes, guide.width, guide.height, guide))
      : cleaned;
  const foreground = settings.decontaminate
    ? estimateForeground(guide, alpha)
    : attachAlpha(guide, alpha);
  return { alpha, foreground };
}
