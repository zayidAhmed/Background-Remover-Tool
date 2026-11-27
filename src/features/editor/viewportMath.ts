/**
 * Pure geometry for the studio viewport: fitting, zooming about a point and mapping
 * between screen, stage (preview canvas) and normalised image coordinates.
 */
import type { CanvasPlan } from '../../engine/compose/layout';

export const MIN_ZOOM = 0.05;
export const MAX_ZOOM = 16;
/** Breathing room around the image when fitted, in CSS pixels. */
export const FIT_MARGIN = 32;
/** Multiplicative step for zoom buttons and keyboard shortcuts. */
export const ZOOM_STEP = 1.25;

export interface Size {
  readonly width: number;
  readonly height: number;
}

export interface Point {
  readonly x: number;
  readonly y: number;
}

/** Stage transform: stage pixel (sx, sy) is drawn at screen (x + sx·scale, y + sy·scale). */
export interface StageTransform {
  readonly x: number;
  readonly y: number;
  readonly scale: number;
}

export function clampZoom(zoom: number): number {
  if (!Number.isFinite(zoom)) return 1;
  return Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, zoom));
}

/** Largest scale that shows the whole stage inside the viewport (never above 1:1 for small images). */
export function fitScale(stage: Size, viewport: Size, margin = FIT_MARGIN): number {
  if (stage.width <= 0 || stage.height <= 0) return 1;
  const availableW = Math.max(1, viewport.width - margin * 2);
  const availableH = Math.max(1, viewport.height - margin * 2);
  return clampZoom(Math.min(1, availableW / stage.width, availableH / stage.height));
}

/**
 * Resolves the stage transform. `zoom` is 'fit' or a scale; pan is the offset of the
 * stage centre from the viewport centre, in CSS pixels.
 */
export function stageTransform(
  stage: Size,
  viewport: Size,
  zoom: number | 'fit',
  panX: number,
  panY: number,
): StageTransform {
  const scale = zoom === 'fit' ? fitScale(stage, viewport) : clampZoom(zoom);
  const offsetX = zoom === 'fit' ? 0 : panX;
  const offsetY = zoom === 'fit' ? 0 : panY;
  return {
    x: (viewport.width - stage.width * scale) / 2 + offsetX,
    y: (viewport.height - stage.height * scale) / 2 + offsetY,
    scale,
  };
}

/**
 * New zoom and pan so that the stage point under `anchor` (viewport coordinates) stays
 * under it after scaling to `nextScale`.
 */
export function zoomAbout(
  stage: Size,
  viewport: Size,
  current: StageTransform,
  nextScale: number,
  anchor: Point,
): { zoom: number; panX: number; panY: number } {
  const scale = clampZoom(nextScale);
  const stagePoint = screenToStage(anchor, current);
  const x = anchor.x - stagePoint.x * scale;
  const y = anchor.y - stagePoint.y * scale;
  return {
    zoom: scale,
    panX: x - (viewport.width - stage.width * scale) / 2,
    panY: y - (viewport.height - stage.height * scale) / 2,
  };
}

export function screenToStage(point: Point, transform: StageTransform): Point {
  return {
    x: (point.x - transform.x) / transform.scale,
    y: (point.y - transform.y) / transform.scale,
  };
}

/**
 * Maps a stage point to normalised image coordinates (0..1 across the source image) through
 * the canvas plan that placed the image on the stage.
 */
export function stageToImage(point: Point, plan: CanvasPlan, image: Size): Point {
  return {
    x: (point.x - plan.drawX) / plan.scale / image.width,
    y: (point.y - plan.drawY) / plan.scale / image.height,
  };
}

/** Brush radius on screen (CSS px) for a radius normalised to the image's long side. */
export function brushScreenRadius(
  radius: number,
  image: Size,
  plan: CanvasPlan,
  transform: StageTransform,
): number {
  return radius * Math.max(image.width, image.height) * plan.scale * transform.scale;
}

/** Identity plan: the image fills the stage 1:1. */
export function identityPlan(image: Size): CanvasPlan {
  return { width: image.width, height: image.height, drawX: 0, drawY: 0, scale: 1 };
}
