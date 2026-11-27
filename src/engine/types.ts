/**
 * Shared engine types. The engine is framework-free and runs inside a Web Worker;
 * every type here must be structured-clone friendly (plain objects + typed arrays).
 */

/** Model tier identifiers; must match `id` values in models/manifest.json. */
export type TierId = 'fast' | 'pro' | 'compatible' | 'compatible-fp32';

/** ONNX Runtime execution provider used for inference. */
export type Backend = 'webgpu' | 'wasm';

/**
 * Single-channel float image in row-major order, values in [0, 1].
 * Used for alpha mattes, edit layers and any scalar field.
 */
export interface Matte {
  readonly width: number;
  readonly height: number;
  readonly data: Float32Array;
}

/** 8-bit RGBA image in row-major order (same layout as ImageData, but worker-safe). */
export interface RgbaImage {
  readonly width: number;
  readonly height: number;
  readonly data: Uint8ClampedArray;
}

/** Axis-aligned integer rectangle in pixel coordinates. */
export interface Rect {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

/** User-adjustable matte refinement settings (pipeline steps 5–7). */
export interface RefineSettings {
  /** Guided-filter radius as a fraction of the image's long side (0 disables edge snapping). */
  readonly edgeSnap: number;
  /** Guided-filter regularisation; lower = follows image edges more tightly. */
  readonly edgeSnapEpsilon: number;
  /** Alpha at or below this becomes fully transparent (haze cleanup), 0..1. */
  readonly hazeLow: number;
  /** Alpha at or above this becomes fully opaque, 0..1. */
  readonly hazeHigh: number;
  /** Remove foreground specks smaller than this share of the image area (0 disables). */
  readonly speckArea: number;
  /** Positive grows, negative shrinks the edge, in output pixels at full resolution. */
  readonly edgeShift: number;
  /** Gaussian feather radius in output pixels at full resolution (0 disables). */
  readonly feather: number;
  /** Estimate clean foreground colours at the edges (Blur-Fusion). */
  readonly decontaminate: boolean;
}

export const DEFAULT_REFINE_SETTINGS: RefineSettings = {
  edgeSnap: 0.004,
  edgeSnapEpsilon: 1e-4,
  hazeLow: 0.04,
  hazeHigh: 0.96,
  speckArea: 0.0005,
  edgeShift: 0,
  feather: 0,
  decontaminate: true,
};

/** Creates a zero-filled matte. */
export function createMatte(width: number, height: number, fill = 0): Matte {
  assertDimensions(width, height);
  const data = new Float32Array(width * height);
  if (fill !== 0) data.fill(fill);
  return { width, height, data };
}

/** Creates a transparent-black RGBA image. */
export function createRgba(width: number, height: number): RgbaImage {
  assertDimensions(width, height);
  return { width, height, data: new Uint8ClampedArray(width * height * 4) };
}

/** Throws a RangeError unless both dimensions are positive integers. */
export function assertDimensions(width: number, height: number): void {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
    throw new RangeError(`Invalid image dimensions ${width}×${height}`);
  }
}

/** Clamps a number into [min, max]. */
export function clamp(value: number, min: number, max: number): number {
  return value < min ? min : value > max ? max : value;
}
