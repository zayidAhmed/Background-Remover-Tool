/**
 * Canvas 2D composition renderer. Works with CanvasRenderingContext2D (main thread) and
 * OffscreenCanvasRenderingContext2D (worker) through the minimal {@link Context2D} surface.
 *
 * Shadow technique: drop shadows (and the scratch-free outline tint) use the "shadow-only" trick:
 * the caster image is drawn fully off-canvas and `shadowOffsetX` brings only its shadow back into
 * place. This needs no extra canvas and relies on `shadowBlur`, which every engine supports.
 */
import { clamp } from '../types';
import type { Rect } from '../types';
import { dropShadowGeometry, groundShadowEllipse } from './effects';
import type { DropShadowParams, GroundShadowParams } from './effects';
import type { CanvasPlan } from './layout';

/** Canvas background behind the subject. */
export type Background =
  | { type: 'transparent' }
  | { type: 'color'; color: string }
  | { type: 'gradient'; angleDeg: number; stops: ReadonlyArray<{ offset: number; color: string }> }
  | {
      type: 'image';
      image: CanvasImageSource;
      imageWidth: number;
      imageHeight: number;
      fit: 'cover' | 'contain';
    }
  | { type: 'blur'; amount: number /* share of canvas long side */; dim: number /* 0..1 darken */ };

/** Everything needed to paint one output image. */
export interface Composition {
  plan: CanvasPlan;
  background: Background;
  dropShadow?: DropShadowParams;
  groundShadow?: GroundShadowParams;
  /** `widthPx` is in source pixels (the width the outline mask was built with). */
  outline?: { widthPx: number; color: string };
  /** Subject bounds in source pixels; null means the whole source is the subject. */
  subjectBounds: Rect | null;
}

/** Full-resolution image sources; all share sourceWidth × sourceHeight. */
export interface RenderSources {
  /** Full-size RGBA cut-out, colour-decontaminated. */
  foreground: CanvasImageSource;
  /** Full-size original, used by the blur background. */
  original: CanvasImageSource;
  /** Full-size outline mask image (white with alpha) when the outline is enabled. */
  outline?: CanvasImageSource;
  sourceWidth: number;
  sourceHeight: number;
}

/** The subset of the canvas 2D API the renderer uses. */
export type Context2D = Pick<
  CanvasRenderingContext2D,
  | 'save'
  | 'restore'
  | 'clearRect'
  | 'fillRect'
  | 'drawImage'
  | 'createLinearGradient'
  | 'beginPath'
  | 'ellipse'
  | 'fill'
  | 'translate'
  | 'scale'
  | 'setTransform'
  | 'globalCompositeOperation'
  | 'globalAlpha'
  | 'fillStyle'
  | 'filter'
  | 'shadowColor'
  | 'shadowBlur'
  | 'shadowOffsetX'
  | 'shadowOffsetY'
  | 'imageSmoothingEnabled'
  | 'imageSmoothingQuality'
>;

/** Creates a w × h scratch canvas (e.g. an OffscreenCanvas) and its 2D context. */
export type ScratchFactory = (
  w: number,
  h: number,
) => { canvas: CanvasImageSource; ctx: Context2D };

const GROUND_SHADOW_COLOR = '#000000';
/** Extra gap between the canvas edge and an off-canvas shadow caster. */
const OFFSCREEN_MARGIN = 16;
/** Source pixels added around the outline reach when sizing the scratch region. */
const OUTLINE_REGION_MARGIN = 2;
/** The blurred backdrop is overscanned by this many blur radii so its soft edge stays hidden. */
const BLUR_OVERSCAN = 2;

interface DestRect {
  readonly x: number;
  readonly y: number;
  readonly w: number;
  readonly h: number;
}

interface ActiveOutline {
  readonly source: CanvasImageSource;
  readonly widthPx: number;
  readonly color: string;
}

/**
 * Paints the composition onto ctx (whose canvas is plan.width × plan.height) in this order:
 * background, ground shadow (ellipse blurred with `filter`), drop shadow (shadow-only draw of
 * the foreground, or of the outline mask when the outline is on so the sticker casts it),
 * outline (tinted with 'source-in' on a scratch canvas from `createScratch`, or with a
 * shadow-only draw when no factory is given), foreground. Uses imageSmoothingQuality 'high'.
 * The context state is fully restored afterwards, even if a step throws.
 */
export function renderComposition(
  ctx: Context2D,
  sources: RenderSources,
  composition: Composition,
  createScratch?: ScratchFactory,
): void {
  const { plan } = composition;
  const placement: DestRect = {
    x: plan.drawX,
    y: plan.drawY,
    w: sources.sourceWidth * plan.scale,
    h: sources.sourceHeight * plan.scale,
  };
  const subject = composition.subjectBounds ?? {
    x: 0,
    y: 0,
    width: sources.sourceWidth,
    height: sources.sourceHeight,
  };
  const outline = activeOutline(composition, sources);

  withState(ctx, () => {
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, plan.width, plan.height);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';

    paintBackground(ctx, composition.background, plan, sources, placement);
    if (composition.groundShadow) paintGroundShadow(ctx, composition.groundShadow, subject, plan);
    if (composition.dropShadow) {
      const caster = outline ? outline.source : sources.foreground;
      paintDropShadow(ctx, composition.dropShadow, caster, placement, subject, plan.scale);
    }
    if (outline) {
      paintOutline(ctx, outline, placement, composition.subjectBounds, plan, createScratch);
    }
    ctx.drawImage(sources.foreground, placement.x, placement.y, placement.w, placement.h);
  });
}

/**
 * Gradient endpoints across a w × h canvas for an angle in degrees (CSS convention:
 * 0 = to top, 90 = to right). The line length matches CSS, so corners get the end colours.
 */
export function gradientLine(
  angleDeg: number,
  w: number,
  h: number,
): { x0: number; y0: number; x1: number; y1: number } {
  const angle = (angleDeg * Math.PI) / 180;
  const dx = Math.sin(angle);
  const dy = -Math.cos(angle);
  const half = (Math.abs(w * dx) + Math.abs(h * dy)) / 2;
  const cx = w / 2;
  const cy = h / 2;
  return { x0: cx - dx * half, y0: cy - dy * half, x1: cx + dx * half, y1: cy + dy * half };
}

function withState(ctx: Context2D, paint: () => void): void {
  ctx.save();
  try {
    paint();
  } finally {
    ctx.restore();
  }
}

function activeOutline(composition: Composition, sources: RenderSources): ActiveOutline | null {
  const { outline } = composition;
  if (!outline || !sources.outline || !(outline.widthPx > 0)) return null;
  return { source: sources.outline, widthPx: outline.widthPx, color: outline.color };
}

function blurFilter(px: number): string {
  return px > 0 ? `blur(${Math.round(px * 1000) / 1000}px)` : 'none';
}

function fillCanvas(ctx: Context2D, plan: CanvasPlan, style: string | CanvasGradient): void {
  withState(ctx, () => {
    ctx.fillStyle = style;
    ctx.fillRect(0, 0, plan.width, plan.height);
  });
}

/** Scales a w × h image to cover or fit inside the canvas, centred. */
function fitRect(w: number, h: number, plan: CanvasPlan, fit: 'cover' | 'contain'): DestRect {
  const sx = plan.width / w;
  const sy = plan.height / h;
  const s = fit === 'cover' ? Math.max(sx, sy) : Math.min(sx, sy);
  const dw = w * s;
  const dh = h * s;
  return { x: (plan.width - dw) / 2, y: (plan.height - dh) / 2, w: dw, h: dh };
}

function paintBackground(
  ctx: Context2D,
  background: Background,
  plan: CanvasPlan,
  sources: RenderSources,
  placement: DestRect,
): void {
  switch (background.type) {
    case 'transparent':
      return;
    case 'color':
      fillCanvas(ctx, plan, background.color);
      return;
    case 'gradient':
      paintGradient(ctx, background.angleDeg, background.stops, plan);
      return;
    case 'image': {
      const { imageWidth, imageHeight } = background;
      if (!(imageWidth > 0 && imageHeight > 0 && Number.isFinite(imageWidth * imageHeight))) {
        throw new RangeError(`Invalid background image size ${imageWidth}×${imageHeight}`);
      }
      const r = fitRect(imageWidth, imageHeight, plan, background.fit);
      withState(ctx, () => ctx.drawImage(background.image, r.x, r.y, r.w, r.h));
      return;
    }
    case 'blur':
      paintBlurBackground(ctx, background.amount, background.dim, plan, sources, placement);
      return;
    default:
      throw new TypeError(
        `Unknown background type "${String((background as { type: unknown }).type)}"`,
      );
  }
}

function paintGradient(
  ctx: Context2D,
  angleDeg: number,
  stops: ReadonlyArray<{ offset: number; color: string }>,
  plan: CanvasPlan,
): void {
  const line = gradientLine(angleDeg, plan.width, plan.height);
  const gradient = ctx.createLinearGradient(line.x0, line.y0, line.x1, line.y1);
  for (const stop of stops) {
    if (Number.isFinite(stop.offset)) gradient.addColorStop(clamp(stop.offset, 0, 1), stop.color);
  }
  fillCanvas(ctx, plan, gradient);
}

/**
 * Blurred copy of the original behind the subject. Drawn at the plan placement (so it lines up
 * with the subject) when that covers the canvas, otherwise cover-fitted; overscanned by
 * {@link BLUR_OVERSCAN} blur radii so the filter's transparent fringe falls outside the canvas.
 */
function paintBlurBackground(
  ctx: Context2D,
  amount: number,
  dim: number,
  plan: CanvasPlan,
  sources: RenderSources,
  placement: DestRect,
): void {
  const blurPx = Math.max(0, amount) * Math.max(plan.width, plan.height);
  const base = covers(placement, plan)
    ? placement
    : fitRect(sources.sourceWidth, sources.sourceHeight, plan, 'cover');
  const r = blurPx > 0 ? overscan(base, BLUR_OVERSCAN * blurPx) : base;
  withState(ctx, () => {
    ctx.filter = blurFilter(blurPx);
    ctx.drawImage(sources.original, r.x, r.y, r.w, r.h);
  });
  const darken = clamp(dim, 0, 1);
  if (darken > 0) fillCanvas(ctx, plan, `rgba(0, 0, 0, ${darken})`);
}

function covers(r: DestRect, plan: CanvasPlan): boolean {
  return r.x <= 0 && r.y <= 0 && r.x + r.w >= plan.width && r.y + r.h >= plan.height;
}

/** Uniformly enlarges a rect about its centre so it grows by at least `margin` on every side. */
function overscan(r: DestRect, margin: number): DestRect {
  const k = Math.max((r.w + 2 * margin) / r.w, (r.h + 2 * margin) / r.h);
  const w = r.w * k;
  const h = r.h * k;
  return { x: r.x + (r.w - w) / 2, y: r.y + (r.h - h) / 2, w, h };
}

function paintGroundShadow(
  ctx: Context2D,
  params: GroundShadowParams,
  subject: Rect,
  plan: CanvasPlan,
): void {
  const opacity = clamp(params.opacity, 0, 1);
  const e = groundShadowEllipse(params, subject, plan);
  if (!(opacity > 0) || !(e.rx > 0) || !(e.ry > 0)) return;
  withState(ctx, () => {
    ctx.filter = blurFilter(e.blurPx);
    ctx.globalAlpha = opacity;
    ctx.fillStyle = GROUND_SHADOW_COLOR;
    ctx.beginPath();
    ctx.ellipse(e.cx, e.cy, e.rx, e.ry, 0, 0, Math.PI * 2);
    ctx.fill();
  });
}

function paintDropShadow(
  ctx: Context2D,
  params: DropShadowParams,
  caster: CanvasImageSource,
  placement: DestRect,
  subject: Rect,
  scale: number,
): void {
  const opacity = clamp(params.opacity, 0, 1);
  if (!(opacity > 0)) return;
  const g = dropShadowGeometry(params, subject, scale);
  withState(ctx, () => {
    ctx.globalAlpha = opacity;
    drawShadowOnly(ctx, caster, placement, g.dx, g.dy, g.blurPx, params.color);
  });
}

/** Draws `image` off-canvas so that only its shadow lands at placement + (dx, dy). */
function drawShadowOnly(
  ctx: Context2D,
  image: CanvasImageSource,
  placement: DestRect,
  dx: number,
  dy: number,
  blurPx: number,
  color: string,
): void {
  const shift = Math.ceil(Math.max(0, placement.x + placement.w)) + OFFSCREEN_MARGIN;
  ctx.shadowColor = color;
  ctx.shadowBlur = blurPx;
  ctx.shadowOffsetX = shift + dx;
  ctx.shadowOffsetY = dy;
  ctx.drawImage(image, placement.x - shift, placement.y, placement.w, placement.h);
}

function paintOutline(
  ctx: Context2D,
  outline: ActiveOutline,
  placement: DestRect,
  bounds: Rect | null,
  plan: CanvasPlan,
  createScratch: ScratchFactory | undefined,
): void {
  if (!createScratch) {
    withState(ctx, () => drawShadowOnly(ctx, outline.source, placement, 0, 0, 0, outline.color));
    return;
  }
  const region = outlineRegion(bounds, outline.widthPx, plan, placement);
  if (!region) return;
  const scratch = createScratch(region.w, region.h);
  const sctx = scratch.ctx;
  withState(sctx, () => {
    sctx.setTransform(1, 0, 0, 1, 0, 0);
    sctx.clearRect(0, 0, region.w, region.h);
    sctx.imageSmoothingEnabled = true;
    sctx.imageSmoothingQuality = 'high';
    sctx.drawImage(
      outline.source,
      placement.x - region.x,
      placement.y - region.y,
      placement.w,
      placement.h,
    );
    sctx.globalCompositeOperation = 'source-in';
    sctx.fillStyle = outline.color;
    sctx.fillRect(0, 0, region.w, region.h);
  });
  withState(ctx, () => ctx.drawImage(scratch.canvas, region.x, region.y));
}

/**
 * Integer canvas-space region that can contain outline pixels: the subject bounds grown by the
 * outline reach (or the whole placement without bounds), clipped to the canvas. Keeps the
 * scratch canvas small for small subjects.
 */
function outlineRegion(
  bounds: Rect | null,
  widthPx: number,
  plan: CanvasPlan,
  placement: DestRect,
): DestRect | null {
  let area: DestRect = placement;
  if (bounds) {
    const m = widthPx + OUTLINE_REGION_MARGIN;
    area = {
      x: plan.drawX + (bounds.x - m) * plan.scale,
      y: plan.drawY + (bounds.y - m) * plan.scale,
      w: (bounds.width + 2 * m) * plan.scale,
      h: (bounds.height + 2 * m) * plan.scale,
    };
  }
  const x0 = Math.max(0, Math.floor(area.x));
  const y0 = Math.max(0, Math.floor(area.y));
  const x1 = Math.min(plan.width, Math.ceil(area.x + area.w));
  const y1 = Math.min(plan.height, Math.ceil(area.y + area.h));
  if (x1 <= x0 || y1 <= y0) return null;
  return { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
}
