/**
 * Segmentation: runs the model on the whole image, then optionally on zoomed edge tiles
 * ("HD edges") and blends them into a full-resolution matte.
 */
import { toModelTensor, logitsToMatte } from './inference/preprocess';
import { blendTiles, planEdgeTiles, type EdgeTile, type TileResult } from './matte/detailBoost';
import { resizeFloatBilinear, resizeRgbaArea } from './matte/resample';
import { createRgba, type Matte, type RgbaImage } from './types';

/** Minimal model interface so segmentation can be unit-tested without ONNX Runtime. */
export interface MatteModel {
  readonly resolution: number;
  run(input: Float32Array): Promise<Float32Array>;
}

export interface SegmentOptions {
  readonly hdEdges: boolean;
  readonly maxTiles?: number;
  readonly signal?: AbortSignal;
  /** Called after each model pass with (completed, total). */
  readonly onPass?: (completed: number, total: number) => void;
}

export interface SegmentResult {
  /** Model-resolution matte when no tiles ran, otherwise a full-resolution blended matte. */
  readonly matte: Matte;
  readonly tiles: number;
}

const DEFAULT_MAX_TILES = 6;

/** Copies a square region of an RGBA image (region must be inside the image). */
export function cropRgba(image: RgbaImage, tile: EdgeTile): RgbaImage {
  const out = createRgba(tile.size, tile.size);
  const rowBytes = tile.size * 4;
  for (let y = 0; y < tile.size; y++) {
    const start = ((tile.y + y) * image.width + tile.x) * 4;
    out.data.set(image.data.subarray(start, start + rowBytes), y * rowBytes);
  }
  return out;
}

async function runModel(model: MatteModel, square: RgbaImage): Promise<Matte> {
  const logits = await model.run(toModelTensor(square));
  return logitsToMatte(logits, model.resolution);
}

function throwIfAborted(signal: AbortSignal | undefined): void {
  if (signal?.aborted) throw new DOMException('Segmentation cancelled', 'AbortError');
}

/** Segments `image` (full resolution) with `model`. */
export async function segmentImage(
  image: RgbaImage,
  model: MatteModel,
  options: SegmentOptions,
): Promise<SegmentResult> {
  const size = model.resolution;
  const base = await runModel(model, resizeRgbaArea(image, size, size));
  throwIfAborted(options.signal);

  const tiles = options.hdEdges
    ? planEdgeTiles(base, image.width, image.height, {
        modelResolution: size,
        maxTiles: options.maxTiles ?? DEFAULT_MAX_TILES,
      })
    : [];
  options.onPass?.(1, tiles.length + 1);
  if (tiles.length === 0) return { matte: base, tiles: 0 };

  const results: TileResult[] = [];
  for (const [index, tile] of tiles.entries()) {
    throwIfAborted(options.signal);
    const crop = resizeRgbaArea(cropRgba(image, tile), size, size);
    results.push({ tile, matte: await runModel(model, crop) });
    options.onPass?.(index + 2, tiles.length + 1);
  }

  const baseFull: Matte = {
    width: image.width,
    height: image.height,
    data: resizeFloatBilinear(base.data, size, size, image.width, image.height),
  };
  return { matte: blendTiles(baseFull, results), tiles: tiles.length };
}
