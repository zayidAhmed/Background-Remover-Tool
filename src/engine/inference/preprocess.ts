/**
 * Model input/output conversion for BiRefNet: ImageNet-normalised NCHW float tensors in,
 * single-channel logits out.
 */
import { assertDimensions, type Matte, type RgbaImage } from '../types';

/** ImageNet per-channel mean (RGB), applied after scaling to [0, 1]. */
export const IMAGENET_MEAN: readonly [number, number, number] = [0.485, 0.456, 0.406];

/** ImageNet per-channel standard deviation (RGB). */
export const IMAGENET_STD: readonly [number, number, number] = [0.229, 0.224, 0.225];

/** Per-channel lookup tables mapping a byte value to its normalised float32 value. */
const CHANNEL_LUTS: readonly [Float32Array, Float32Array, Float32Array] = [
  buildChannelLut(0),
  buildChannelLut(1),
  buildChannelLut(2),
];

function buildChannelLut(channel: 0 | 1 | 2): Float32Array {
  const lut = new Float32Array(256);
  const mean = IMAGENET_MEAN[channel];
  const std = IMAGENET_STD[channel];
  for (let v = 0; v < 256; v++) lut[v] = (v / 255 - mean) / std;
  return lut;
}

/**
 * Builds NCHW float32 tensor data of shape [1, 3, S, S] from a square S×S RGBA image:
 * `(v / 255 - mean) / std` per channel, alpha ignored. Returns a new array.
 * @throws RangeError when the image is not square or its buffer length is wrong.
 */
export function toModelTensor(image: RgbaImage): Float32Array {
  const { width, height, data } = image;
  assertDimensions(width, height);
  if (width !== height) {
    throw new RangeError(`toModelTensor: expected a square image, got ${width}×${height}`);
  }
  const plane = width * height;
  if (data.length !== plane * 4) {
    throw new RangeError(`toModelTensor: buffer length ${data.length} != ${width}×${height}×4`);
  }

  const [lutR, lutG, lutB] = CHANNEL_LUTS;
  const out = new Float32Array(plane * 3);
  for (let i = 0, p = 0; i < plane; i++, p += 4) {
    out[i] = lutR[data[p] as number] as number;
    out[plane + i] = lutG[data[p + 1] as number] as number;
    out[2 * plane + i] = lutB[data[p + 2] as number] as number;
  }
  return out;
}

/**
 * Converts single-channel logits (length `size * size`) to a Matte with a numerically
 * stable sigmoid. NaN logits (e.g. fp16 overflow) map to 0 (background). Returns a new matte.
 * @throws RangeError when `size` is invalid or the logits length does not match.
 */
export function logitsToMatte(logits: Float32Array, size: number): Matte {
  assertDimensions(size, size);
  const count = size * size;
  if (logits.length !== count) {
    throw new RangeError(
      `logitsToMatte: expected ${count} logits for ${size}×${size}, got ${logits.length}`,
    );
  }

  const data = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const x = logits[i] as number;
    if (x >= 0) {
      data[i] = 1 / (1 + Math.exp(-x));
    } else if (x < 0) {
      const e = Math.exp(x);
      data[i] = e / (1 + e);
    }
    // NaN fails both comparisons and keeps the zero fill.
  }
  return { width: size, height: size, data };
}
