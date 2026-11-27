import { describe, expect, it, vi } from 'vitest';
import type { Mock } from 'vitest';
import {
  buildFileName,
  encodeCanvas,
  extensionFor,
  ImageExportError,
  mimeFor,
} from './exportImage';
import type { ExportFormat } from './exportImage';

type ConvertToBlob = (options?: ImageEncodeOptions) => Promise<Blob>;

function fakeCanvas(blobType: string): { convertToBlob: Mock<ConvertToBlob> } {
  return {
    convertToBlob: vi.fn<ConvertToBlob>(
      async () => new Blob([new Uint8Array([1, 2, 3])], { type: blobType }),
    ),
  };
}

describe('mimeFor / extensionFor', () => {
  it.each<[ExportFormat, string, string]>([
    ['png', 'image/png', 'png'],
    ['webp', 'image/webp', 'webp'],
    ['jpeg', 'image/jpeg', 'jpg'],
  ])('%s → %s, .%s', (format, mime, ext) => {
    expect(mimeFor(format)).toBe(mime);
    expect(extensionFor(format)).toBe(ext);
  });
});

describe('buildFileName', () => {
  it.each<[string, ExportFormat, string]>([
    ['photo.jpg', 'png', 'photo-no-bg.png'],
    ['holiday.JPG', 'webp', 'holiday-no-bg.webp'],
    ['cat.heic', 'jpeg', 'cat-no-bg.jpg'],
    ['README', 'png', 'README-no-bg.png'],
    ['archive.tar.gz', 'png', 'archive.tar-no-bg.png'],
    ['Mr. Smith portrait', 'png', 'Mr. Smith portrait-no-bg.png'],
  ])('%s as %s → %s', (name, format, expected) => {
    expect(buildFileName(name, format)).toBe(expected);
  });

  it('strips POSIX and Windows directories', () => {
    expect(buildFileName('/home/me/pics/cat.png', 'png')).toBe('cat-no-bg.png');
    expect(buildFileName('C:\\Users\\me\\Pictures\\dog.jpeg', 'png')).toBe('dog-no-bg.png');
    expect(buildFileName('../../etc/passwd', 'png')).toBe('passwd-no-bg.png');
    expect(buildFileName('mixed/dir\\name.webp', 'png')).toBe('name-no-bg.png');
  });

  it('replaces unsafe characters with single dashes and trims the ends', () => {
    expect(buildFileName('my photo (1).png', 'png')).toBe('my photo -1-no-bg.png');
    expect(buildFileName('a&b<c>d|e?.png', 'png')).toBe('a-b-c-d-e-no-bg.png');
    expect(buildFileName('a!!!b.png', 'png')).toBe('a-b-no-bg.png');
    expect(buildFileName('a\nb\tc.png', 'png')).toBe('a-b-c-no-bg.png');
    expect(buildFileName('  spaced    out  .png', 'png')).toBe('spaced out-no-bg.png');
    expect(buildFileName('name...png', 'png')).toBe('name-no-bg.png');
  });

  it('folds accents and falls back for scripts outside the safe set', () => {
    expect(buildFileName('café.png', 'png')).toBe('cafe-no-bg.png');
    expect(buildFileName('Ünïcödé.png', 'png')).toBe('Unicode-no-bg.png');
    expect(buildFileName('照片.png', 'png')).toBe('image-no-bg.png');
    expect(buildFileName('🐱 cat.png', 'png')).toBe('cat-no-bg.png');
  });

  it('falls back to "image" for empty or meaningless names', () => {
    expect(buildFileName('', 'png')).toBe('image-no-bg.png');
    expect(buildFileName('   ', 'png')).toBe('image-no-bg.png');
    expect(buildFileName('...', 'png')).toBe('image-no-bg.png');
    expect(buildFileName('/some/dir/', 'png')).toBe('image-no-bg.png');
  });

  it('never produces hidden files from dotfiles', () => {
    expect(buildFileName('.bashrc', 'png')).toBe('bashrc-no-bg.png');
    expect(buildFileName('.hidden.jpg', 'webp')).toBe('hidden-no-bg.webp');
  });

  it('caps the stem at 100 characters', () => {
    const name = buildFileName(`${'a'.repeat(300)}.png`, 'png');
    expect(name).toBe(`${'a'.repeat(100)}-no-bg.png`);
  });

  it('does not end the capped stem with a separator', () => {
    const name = buildFileName(`${'a'.repeat(99)} bcd.png`, 'png');
    expect(name).toBe(`${'a'.repeat(99)}-no-bg.png`);
  });

  it('uses a custom suffix, sanitised, or none when empty', () => {
    expect(buildFileName('x.png', 'png', 'cutout')).toBe('x-cutout.png');
    expect(buildFileName('x.png', 'png', 'a/b c')).toBe('x-a-b c.png');
    expect(buildFileName('x.png', 'jpeg', '')).toBe('x.jpg');
  });
});

describe('encodeCanvas', () => {
  it('encodes PNG without a quality option', async () => {
    const canvas = fakeCanvas('image/png');
    const blob = await encodeCanvas(canvas, 'png', 0.5);
    expect(blob.type).toBe('image/png');
    expect(canvas.convertToBlob).toHaveBeenCalledWith({ type: 'image/png' });
  });

  it.each([
    [0.8, 0.8],
    [1.5, 1],
    [-0.2, 0],
  ])('passes jpeg quality %d as %d', async (quality, expected) => {
    const canvas = fakeCanvas('image/jpeg');
    await encodeCanvas(canvas, 'jpeg', quality);
    expect(canvas.convertToBlob).toHaveBeenCalledWith({ type: 'image/jpeg', quality: expected });
  });

  it('omits a missing or non-finite quality', async () => {
    const canvas = fakeCanvas('image/webp');
    await encodeCanvas(canvas, 'webp');
    await encodeCanvas(canvas, 'webp', Number.NaN);
    expect(canvas.convertToBlob).toHaveBeenNthCalledWith(1, { type: 'image/webp' });
    expect(canvas.convertToBlob).toHaveBeenNthCalledWith(2, { type: 'image/webp' });
  });

  it('throws a descriptive error when the browser returns another format', async () => {
    const canvas = fakeCanvas('image/png');
    const result = encodeCanvas(canvas, 'webp', 0.9);
    await expect(result).rejects.toBeInstanceOf(ImageExportError);
    await expect(encodeCanvas(canvas, 'webp', 0.9)).rejects.toThrow(/WEBP.*image\/png/);
  });

  it('wraps encoder failures with the original error as cause', async () => {
    const failure = new Error('out of memory');
    const canvas = { convertToBlob: vi.fn(async (): Promise<Blob> => Promise.reject(failure)) };
    const error: unknown = await encodeCanvas(canvas, 'png').catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ImageExportError);
    expect((error as ImageExportError).cause).toBe(failure);
    expect((error as ImageExportError).message).toMatch(/PNG/);
  });
});
