/**
 * Image file validation and decoding to an ImageBitmap (worker-safe). Formats are sniffed
 * from magic bytes rather than trusted from the file name or MIME type.
 */

/** Image container formats recognised by `sniffFormat`. */
export type ImageFormat = 'jpeg' | 'png' | 'webp' | 'avif' | 'heic' | 'gif' | 'bmp' | 'tiff';

/** Size limits applied while decoding. */
export interface DecodeLimits {
  /** Images above this many megapixels (10^6 px) are downscaled to fit. */
  readonly maxMegapixels: number;
  /** Files above this many bytes are rejected. */
  readonly maxBytes: number;
  /** Images whose shorter side is below this are rejected. */
  readonly minSide: number;
}

const MIB = 1024 * 1024;

/** Limits for desktop browsers. */
export const DESKTOP_LIMITS: DecodeLimits = { maxMegapixels: 50, maxBytes: 150 * MIB, minSide: 16 };

/** Limits for mobile browsers (tighter memory budgets). */
export const MOBILE_LIMITS: DecodeLimits = { maxMegapixels: 16, maxBytes: 60 * MIB, minSide: 16 };

/** Why decoding failed. */
export type DecodeErrorCode = 'unsupported' | 'too-large' | 'too-small' | 'corrupt';

/** Error thrown by `decodeImage`; `message` is user-facing. */
export class DecodeError extends Error {
  readonly code: DecodeErrorCode;

  constructor(message: string, code: DecodeErrorCode, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'DecodeError';
    this.code = code;
  }
}

/** A decoded, orientation-corrected image. */
export interface DecodedImage {
  readonly bitmap: ImageBitmap;
  readonly format: ImageFormat;
  /** Bitmap size (after any downscale). */
  readonly width: number;
  readonly height: number;
  /** Oriented size of the source image before any downscale. */
  readonly originalWidth: number;
  readonly originalHeight: number;
  readonly downscaled: boolean;
}

/** Injectable platform dependencies (for tests and non-standard hosts). */
export interface DecodeDeps {
  createImageBitmap: typeof createImageBitmap;
  /** Converts a HEIC/HEIF blob into a browser-decodable blob (e.g. PNG). */
  convertHeic?: (blob: Blob) => Promise<Blob>;
}

/** Bytes read for signature sniffing; enough for the ISO-BMFF `ftyp` box brand list. */
const HEADER_BYTES = 256;
const AVIF_BRANDS = new Set(['avif', 'avis']);
const HEIC_BRANDS = new Set(['heic', 'heix', 'hevc', 'hevx', 'heim', 'heis', 'hevm', 'hevs']);
const HEIF_GENERIC_BRANDS = new Set(['mif1', 'msf1']);
/** Valid BITMAPINFOHEADER-family sizes at offset 14 of a BMP file. */
const BMP_DIB_SIZES = new Set([12, 16, 40, 52, 56, 64, 108, 124]);
const SUPPORTED_LIST = 'JPEG, PNG, WebP, AVIF, HEIC, GIF or BMP';
const CORRUPT_MESSAGE = "This image couldn't be decoded. The file may be damaged.";

function startsWith(bytes: Uint8Array, signature: readonly number[], offset = 0): boolean {
  if (bytes.length < offset + signature.length) return false;
  return signature.every((value, i) => bytes[offset + i] === value);
}

function fourCC(bytes: Uint8Array, offset: number): string {
  return String.fromCharCode(...bytes.subarray(offset, offset + 4));
}

function readUint32BE(bytes: Uint8Array, offset: number): number {
  return new DataView(bytes.buffer, bytes.byteOffset + offset, 4).getUint32(0, false);
}

function readUint32LE(bytes: Uint8Array, offset: number): number {
  return new DataView(bytes.buffer, bytes.byteOffset + offset, 4).getUint32(0, true);
}

/** Classifies an ISO-BMFF `ftyp` box by its major and compatible brands. */
function sniffFtyp(bytes: Uint8Array): ImageFormat | null {
  if (bytes.length < 12 || fourCC(bytes, 4) !== 'ftyp') return null;
  const major = fourCC(bytes, 8);
  if (AVIF_BRANDS.has(major)) return 'avif';
  if (HEIC_BRANDS.has(major)) return 'heic';

  const boxEnd = Math.min(readUint32BE(bytes, 0), bytes.length);
  const compatible: string[] = [];
  for (let offset = 16; offset + 4 <= boxEnd; offset += 4) compatible.push(fourCC(bytes, offset));
  if (compatible.some((brand) => AVIF_BRANDS.has(brand))) return 'avif';
  if (
    HEIF_GENERIC_BRANDS.has(major) ||
    compatible.some((b) => HEIC_BRANDS.has(b) || HEIF_GENERIC_BRANDS.has(b))
  ) {
    return 'heic';
  }
  return null;
}

function isBmp(bytes: Uint8Array): boolean {
  if (!startsWith(bytes, [0x42, 0x4d])) return false;
  return bytes.length < 18 || BMP_DIB_SIZES.has(readUint32LE(bytes, 14));
}

/**
 * Identifies an image format from its leading bytes (JPEG FFD8FF, PNG 89504E47, GIF8,
 * RIFF....WEBP, ISO-BMFF ftyp brands for AVIF/HEIC, BM, II*\0 / MM\0*). Returns null when
 * the signature is unknown.
 */
export function sniffFormat(bytes: Uint8Array): ImageFormat | null {
  if (startsWith(bytes, [0xff, 0xd8, 0xff])) return 'jpeg';
  if (startsWith(bytes, [0x89, 0x50, 0x4e, 0x47])) return 'png';
  if (startsWith(bytes, [0x47, 0x49, 0x46, 0x38])) return 'gif';
  if (startsWith(bytes, [0x52, 0x49, 0x46, 0x46]) && startsWith(bytes, [0x57, 0x45, 0x42, 0x50], 8))
    return 'webp';
  if (startsWith(bytes, [0x49, 0x49, 0x2a, 0x00]) || startsWith(bytes, [0x4d, 0x4d, 0x00, 0x2a]))
    return 'tiff';
  if (isBmp(bytes)) return 'bmp';
  return sniffFtyp(bytes);
}

/**
 * Largest size with the same aspect ratio whose pixel count fits in `maxPixels`.
 * Returns the input size unchanged when it already fits.
 */
export function computeDownscaleSize(
  width: number,
  height: number,
  maxPixels: number,
): { width: number; height: number } {
  if (width * height <= maxPixels) return { width, height };
  const scale = Math.sqrt(maxPixels / (width * height));
  let w = Math.max(1, Math.floor(width * scale));
  let h = Math.max(1, Math.floor(height * scale));
  // Guard against floating-point rounding pushing the product over the budget.
  while (w * h > maxPixels) {
    if (w >= h) w--;
    else h--;
  }
  return { width: w, height: h };
}

async function readHeader(file: Blob): Promise<Uint8Array> {
  try {
    return new Uint8Array(await file.slice(0, HEADER_BYTES).arrayBuffer());
  } catch (cause) {
    throw new DecodeError("The file couldn't be read.", 'corrupt', { cause });
  }
}

async function loadHeicConverter(): Promise<(blob: Blob) => Promise<Blob>> {
  // The `next` build renders through OffscreenCanvas, so it works inside Web Workers.
  const { heicTo } = await import('heic-to/next');
  return (blob) => heicTo({ blob, type: 'image/png' });
}

async function decodeBitmap(create: typeof createImageBitmap, blob: Blob): Promise<ImageBitmap> {
  try {
    return await create(blob, { imageOrientation: 'from-image' });
  } catch (cause) {
    throw new DecodeError(CORRUPT_MESSAGE, 'corrupt', { cause });
  }
}

/** Decodes HEIC natively when the browser can (Safari), otherwise converts to PNG first. */
async function decodeHeic(
  create: typeof createImageBitmap,
  file: Blob,
  deps: Partial<DecodeDeps>,
): Promise<ImageBitmap> {
  try {
    return await create(file, { imageOrientation: 'from-image' });
  } catch {
    // Not natively supported here; fall through to conversion.
  }
  let convert: (blob: Blob) => Promise<Blob>;
  try {
    convert = deps.convertHeic ?? (await loadHeicConverter());
  } catch (cause) {
    const message = "HEIC support couldn't be loaded. Check your connection and try again.";
    throw new DecodeError(message, 'unsupported', { cause });
  }
  let converted: Blob;
  try {
    converted = await convert(file);
  } catch (cause) {
    const message = "This HEIC image couldn't be converted. The file may be damaged.";
    throw new DecodeError(message, 'corrupt', { cause });
  }
  return decodeBitmap(create, converted);
}

function closeQuietly(bitmap: ImageBitmap): void {
  try {
    bitmap.close();
  } catch {
    // Closing is best-effort; the bitmap is unreachable either way.
  }
}

async function resizeBitmap(
  create: typeof createImageBitmap,
  bitmap: ImageBitmap,
  size: { width: number; height: number },
): Promise<ImageBitmap> {
  try {
    return await create(bitmap, {
      resizeWidth: size.width,
      resizeHeight: size.height,
      resizeQuality: 'high',
    });
  } catch (cause) {
    throw new DecodeError('This image is too large to process on this device.', 'too-large', {
      cause,
    });
  } finally {
    closeQuietly(bitmap);
  }
}

function resolveCreateImageBitmap(deps: Partial<DecodeDeps>): typeof createImageBitmap {
  const create =
    deps.createImageBitmap ??
    (globalThis as { createImageBitmap?: typeof createImageBitmap }).createImageBitmap;
  if (typeof create !== 'function') {
    throw new DecodeError("This browser can't decode images here.", 'unsupported');
  }
  return create;
}

async function sniffAndValidate(file: Blob, limits: DecodeLimits): Promise<ImageFormat> {
  if (file.size > limits.maxBytes) {
    const mb = Math.round(limits.maxBytes / MIB);
    const message = `This file is larger than ${mb} MB. Try a smaller or more compressed image.`;
    throw new DecodeError(message, 'too-large');
  }
  if (file.size === 0) throw new DecodeError('The file is empty.', 'corrupt');

  const format = sniffFormat(await readHeader(file));
  if (format === null) {
    throw new DecodeError(
      `This file isn't a supported image. Use ${SUPPORTED_LIST}.`,
      'unsupported',
    );
  }
  if (format === 'tiff') {
    const message =
      "TIFF images can't be opened in the browser. Convert it to PNG or JPEG first, then try again.";
    throw new DecodeError(message, 'unsupported');
  }
  return format;
}

/**
 * Validates and decodes an image file. EXIF orientation is applied via
 * `createImageBitmap(blob, { imageOrientation: 'from-image' })`. Images above
 * `limits.maxMegapixels` are downscaled (aspect preserved, `resizeQuality: 'high'`) and
 * flagged rather than rejected. HEIC is decoded natively when possible, otherwise converted
 * with `deps.convertHeic` or a lazily imported `heic-to`.
 * @throws DecodeError with code 'too-large' (file bytes), 'too-small' (shorter side below
 * `minSide`), 'unsupported' (unknown signature, TIFF) or 'corrupt' (decoder failure).
 */
export async function decodeImage(
  file: Blob,
  limits: DecodeLimits,
  deps: Partial<DecodeDeps> = {},
): Promise<DecodedImage> {
  const format = await sniffAndValidate(file, limits);
  const create = resolveCreateImageBitmap(deps);
  const decoded =
    format === 'heic' ? await decodeHeic(create, file, deps) : await decodeBitmap(create, file);

  const { width: originalWidth, height: originalHeight } = decoded;
  if (originalWidth <= 0 || originalHeight <= 0) {
    closeQuietly(decoded);
    throw new DecodeError(CORRUPT_MESSAGE, 'corrupt');
  }

  const target = computeDownscaleSize(
    originalWidth,
    originalHeight,
    limits.maxMegapixels * 1_000_000,
  );
  if (Math.min(target.width, target.height) < limits.minSide) {
    closeQuietly(decoded);
    const what =
      Math.min(originalWidth, originalHeight) < limits.minSide
        ? 'too small'
        : 'too long and narrow';
    const message = `This image is ${what}. Both sides must be at least ${limits.minSide} pixels.`;
    throw new DecodeError(message, 'too-small');
  }

  const downscaled = target.width !== originalWidth || target.height !== originalHeight;
  const bitmap = downscaled ? await resizeBitmap(create, decoded, target) : decoded;
  return {
    bitmap,
    format,
    width: target.width,
    height: target.height,
    originalWidth,
    originalHeight,
    downscaled,
  };
}
