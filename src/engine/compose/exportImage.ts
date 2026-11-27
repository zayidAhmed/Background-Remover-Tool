/**
 * Export helpers: MIME types, safe download names and canvas encoding.
 */
import { clamp } from '../types';

/** Output formats offered for download. */
export type ExportFormat = 'png' | 'webp' | 'jpeg';

/** Thrown when the browser cannot encode the requested format, or encoding fails. */
export class ImageExportError extends Error {
  override readonly name = 'ImageExportError';
}

const FORMATS: Readonly<Record<ExportFormat, { mime: string; extension: string }>> = {
  png: { mime: 'image/png', extension: 'png' },
  webp: { mime: 'image/webp', extension: 'webp' },
  jpeg: { mime: 'image/jpeg', extension: 'jpg' },
};

const DEFAULT_SUFFIX = 'no-bg';
const FALLBACK_STEM = 'image';
const MAX_STEM_LENGTH = 100;
/** A trailing ".ext" of 1–5 alphanumerics counts as a file extension. */
const EXTENSION_PATTERN = /\.[A-Za-z0-9]{1,5}$/;
/** Combining marks left behind by NFKD (accents), removed to fold "é" into "e". */
const COMBINING_MARKS = /\p{M}/gu;
const UNSAFE_RUN = /[^A-Za-z0-9 _.-]+/g;
const EDGE_SEPARATORS = /^[ .-]+|[ .-]+$/g;

/** MIME type for an export format, e.g. 'image/png'. */
export function mimeFor(format: ExportFormat): string {
  return FORMATS[format].mime;
}

/** File extension without the dot, e.g. 'jpg' for jpeg. */
export function extensionFor(format: ExportFormat): string {
  return FORMATS[format].extension;
}

/**
 * Safe download name: strips directories and the extension from `originalName`, folds accents,
 * replaces characters outside [A-Za-z0-9 _.-] with '-', collapses repeated separators, trims
 * spaces/dots/dashes from the ends (so dotfiles never become hidden files), caps the stem at 100
 * characters and falls back to 'image'. Appends '-' + suffix (default 'no-bg'; omitted when empty)
 * and the format's extension.
 */
export function buildFileName(
  originalName: string,
  format: ExportFormat,
  suffix: string = DEFAULT_SUFFIX,
): string {
  const base = originalName.split(/[\\/]/).pop() ?? '';
  const match = EXTENSION_PATTERN.exec(base);
  const withoutExtension = match && match.index > 0 ? base.slice(0, match.index) : base;
  const stem = sanitize(withoutExtension).slice(0, MAX_STEM_LENGTH).replace(EDGE_SEPARATORS, '');
  const safeSuffix = sanitize(suffix);
  const tail = safeSuffix ? `-${safeSuffix}` : '';
  return `${stem || FALLBACK_STEM}${tail}.${extensionFor(format)}`;
}

function sanitize(text: string): string {
  return text
    .normalize('NFKD')
    .replace(COMBINING_MARKS, '')
    .replace(UNSAFE_RUN, '-')
    .replace(/-{2,}/g, '-')
    .replace(/ {2,}/g, ' ')
    .replace(/\.{2,}/g, '.')
    .replace(EDGE_SEPARATORS, '');
}

/**
 * Encodes via canvas.convertToBlob({ type, quality }). Quality applies to jpeg/webp only and is
 * clamped to [0, 1] (non-finite values are omitted). For jpeg, callers must have painted an
 * opaque background. Throws {@link ImageExportError} if encoding fails or the browser returns a
 * blob of a different type (e.g. webp unsupported, which silently falls back to PNG).
 */
export async function encodeCanvas(
  canvas: { convertToBlob(options?: ImageEncodeOptions): Promise<Blob> },
  format: ExportFormat,
  quality?: number,
): Promise<Blob> {
  const type = mimeFor(format);
  const options: ImageEncodeOptions = { type };
  if (format !== 'png' && quality !== undefined && Number.isFinite(quality)) {
    options.quality = clamp(quality, 0, 1);
  }

  let blob: Blob;
  try {
    blob = await canvas.convertToBlob(options);
  } catch (error: unknown) {
    const reason = error instanceof Error ? error.message : String(error);
    throw new ImageExportError(`Could not encode the image as ${format.toUpperCase()}: ${reason}`, {
      cause: error,
    });
  }
  if (blob.type !== type) {
    throw new ImageExportError(
      `This browser cannot encode ${format.toUpperCase()} images (it produced ${blob.type || 'an unknown type'}). ` +
        'Choose PNG or JPEG instead.',
    );
  }
  return blob;
}
