import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  DESKTOP_LIMITS,
  DecodeError,
  MOBILE_LIMITS,
  computeDownscaleSize,
  decodeImage,
  sniffFormat,
  type DecodeDeps,
  type DecodeLimits,
  type ImageFormat,
} from './decode';

const heicToMock = vi.hoisted(() => vi.fn<(args: { blob: Blob; type: string }) => Promise<Blob>>());
vi.mock('heic-to/next', () => ({ heicTo: heicToMock }));

function ascii(text: string): number[] {
  return Array.from(text, (c) => c.charCodeAt(0));
}

function be32(value: number): number[] {
  return [(value >>> 24) & 0xff, (value >>> 16) & 0xff, (value >>> 8) & 0xff, value & 0xff];
}

function ftyp(major: string, compatible: string[]): Uint8Array {
  const size = 16 + compatible.length * 4;
  return Uint8Array.from([
    ...be32(size),
    ...ascii('ftyp'),
    ...ascii(major),
    0,
    0,
    0,
    0,
    ...compatible.flatMap(ascii),
  ]);
}

const HEADERS: Record<string, Uint8Array> = {
  jpeg: Uint8Array.from([
    0xff,
    0xd8,
    0xff,
    0xe0,
    0x00,
    0x10,
    ...ascii('JFIF'),
    0x00,
    0x01,
    0x01,
    0x00,
  ]),
  jpegExif: Uint8Array.from([0xff, 0xd8, 0xff, 0xe1, 0x12, 0x34, ...ascii('Exif'), 0x00, 0x00]),
  png: Uint8Array.from([
    0x89,
    0x50,
    0x4e,
    0x47,
    0x0d,
    0x0a,
    0x1a,
    0x0a,
    0,
    0,
    0,
    0x0d,
    ...ascii('IHDR'),
    0,
    0,
    1,
    0,
  ]),
  gif87: Uint8Array.from([...ascii('GIF87a'), 0x10, 0x00, 0x10, 0x00]),
  gif89: Uint8Array.from([...ascii('GIF89a'), 0x10, 0x00, 0x10, 0x00]),
  webp: Uint8Array.from([
    ...ascii('RIFF'),
    0x24,
    0x00,
    0x00,
    0x00,
    ...ascii('WEBP'),
    ...ascii('VP8 '),
  ]),
  bmp: Uint8Array.from([
    0x42, 0x4d, 0x36, 0x00, 0x0c, 0x00, 0, 0, 0, 0, 0x36, 0, 0, 0, 0x28, 0, 0, 0, 0x00, 0x01,
  ]),
  tiffLe: Uint8Array.from([0x49, 0x49, 0x2a, 0x00, 0x08, 0x00, 0x00, 0x00]),
  tiffBe: Uint8Array.from([0x4d, 0x4d, 0x00, 0x2a, 0x00, 0x00, 0x00, 0x08]),
  avif: ftyp('avif', ['avif', 'mif1', 'miaf', 'MA1B']),
  avis: ftyp('avis', ['avis', 'msf1', 'miaf']),
  avifViaMif1: ftyp('mif1', ['mif1', 'avif', 'miaf']),
  heic: ftyp('heic', ['mif1', 'heic']),
  heix: ftyp('heix', ['mif1', 'heix']),
  hevc: ftyp('hevc', ['msf1', 'hevc']),
  heifMif1: ftyp('mif1', ['mif1', 'heic']),
  heifMsf1: ftyp('msf1', ['msf1']),
};

describe('sniffFormat', () => {
  const cases: ReadonlyArray<readonly [keyof typeof HEADERS, ImageFormat]> = [
    ['jpeg', 'jpeg'],
    ['jpegExif', 'jpeg'],
    ['png', 'png'],
    ['gif87', 'gif'],
    ['gif89', 'gif'],
    ['webp', 'webp'],
    ['bmp', 'bmp'],
    ['tiffLe', 'tiff'],
    ['tiffBe', 'tiff'],
    ['avif', 'avif'],
    ['avis', 'avif'],
    ['avifViaMif1', 'avif'],
    ['heic', 'heic'],
    ['heix', 'heic'],
    ['hevc', 'heic'],
    ['heifMif1', 'heic'],
    ['heifMsf1', 'heic'],
  ];

  it.each(cases)('detects %s as %s', (name, format) => {
    expect(sniffFormat(HEADERS[name] as Uint8Array)).toBe(format);
  });

  it('returns null for unknown or truncated signatures', () => {
    expect(sniffFormat(new Uint8Array(0))).toBeNull();
    expect(sniffFormat(Uint8Array.from([0xff, 0xd8]))).toBeNull();
    expect(sniffFormat(Uint8Array.from(ascii('hello world, not an image')))).toBeNull();
    expect(
      sniffFormat(Uint8Array.from([...ascii('RIFF'), 0, 0, 0, 0, ...ascii('WAVE')])),
    ).toBeNull();
    expect(sniffFormat(ftyp('isom', ['isom', 'mp41']))).toBeNull();
    expect(
      sniffFormat(Uint8Array.from(ascii('<svg xmlns="http://www.w3.org/2000/svg">'))),
    ).toBeNull();
  });

  it('rejects a BM prefix whose DIB header size is invalid', () => {
    const fake = Uint8Array.from([0x42, 0x4d, ...ascii('ad things happen here!')]);
    expect(sniffFormat(fake)).toBeNull();
  });
});

describe('limits', () => {
  it('matches the documented desktop and mobile limits', () => {
    expect(DESKTOP_LIMITS).toEqual({ maxMegapixels: 50, maxBytes: 150 * 1024 * 1024, minSide: 16 });
    expect(MOBILE_LIMITS).toEqual({ maxMegapixels: 16, maxBytes: 60 * 1024 * 1024, minSide: 16 });
  });
});

describe('computeDownscaleSize', () => {
  it('keeps images that fit', () => {
    expect(computeDownscaleSize(10000, 5000, 50_000_000)).toEqual({ width: 10000, height: 5000 });
  });

  it('shrinks to fit the pixel budget while preserving aspect ratio', () => {
    for (const [w, h, max] of [
      [10000, 8000, 50_000_000],
      [12345, 6789, 16_000_000],
      [9000, 9000, 50_000_000],
      [60000, 1000, 50_000_000],
      [7001, 13003, 16_000_000],
    ] as const) {
      const size = computeDownscaleSize(w, h, max);
      expect(size.width * size.height).toBeLessThanOrEqual(max);
      expect(size.width * size.height).toBeGreaterThan(max * 0.99);
      expect(Math.abs(size.width / size.height - w / h) / (w / h)).toBeLessThan(0.01);
    }
  });

  it('computes the exact target for a 10000×8000 image at 50 MP', () => {
    expect(computeDownscaleSize(10000, 8000, 50_000_000)).toEqual({ width: 7905, height: 6324 });
  });
});

interface FakeBitmap {
  readonly width: number;
  readonly height: number;
  readonly close: ReturnType<typeof vi.fn>;
}

function fakeBitmap(width: number, height: number): FakeBitmap {
  return { width, height, close: vi.fn() };
}

function asBitmap(bitmap: FakeBitmap): ImageBitmap {
  return bitmap as unknown as ImageBitmap;
}

/** Fake createImageBitmap: decodes blobs to `size`, resizes bitmaps to the requested size. */
function fakeCreateImageBitmap(size: { width: number; height: number }) {
  const created: FakeBitmap[] = [];
  const fn = vi.fn(async (source: unknown, options?: ImageBitmapOptions): Promise<ImageBitmap> => {
    const bitmap =
      source instanceof Blob
        ? fakeBitmap(size.width, size.height)
        : fakeBitmap(options?.resizeWidth ?? 0, options?.resizeHeight ?? 0);
    created.push(bitmap);
    return asBitmap(bitmap);
  });
  const deps: Partial<DecodeDeps> = {
    createImageBitmap: fn as unknown as typeof createImageBitmap,
  };
  return { fn, deps, created };
}

function file(header: Uint8Array, totalBytes = header.length + 64, type = ''): Blob {
  const padding = new Uint8Array(Math.max(0, totalBytes - header.length));
  return new Blob([header as BlobPart, padding as BlobPart], { type });
}

async function expectDecodeError(
  promise: Promise<unknown>,
  code: DecodeError['code'],
): Promise<DecodeError> {
  const error = await promise.then(
    () => {
      throw new Error('expected decodeImage to reject');
    },
    (e: unknown) => e,
  );
  expect(error).toBeInstanceOf(DecodeError);
  expect((error as DecodeError).code).toBe(code);
  expect((error as DecodeError).name).toBe('DecodeError');
  expect((error as DecodeError).message.length).toBeGreaterThan(0);
  return error as DecodeError;
}

describe('decodeImage', () => {
  afterEach(() => {
    heicToMock.mockReset();
  });

  it('decodes a JPEG with EXIF orientation applied', async () => {
    const { fn, deps } = fakeCreateImageBitmap({ width: 1200, height: 800 });
    const input = file(HEADERS.jpeg as Uint8Array);
    const result = await decodeImage(input, DESKTOP_LIMITS, deps);

    expect(fn).toHaveBeenCalledTimes(1);
    expect(fn).toHaveBeenCalledWith(input, { imageOrientation: 'from-image' });
    expect(result).toMatchObject({
      format: 'jpeg',
      width: 1200,
      height: 800,
      originalWidth: 1200,
      originalHeight: 800,
      downscaled: false,
    });
    expect(result.bitmap.width).toBe(1200);
  });

  it('downscales images above the megapixel limit and flags them', async () => {
    const { fn, deps, created } = fakeCreateImageBitmap({ width: 10000, height: 8000 });
    const result = await decodeImage(file(HEADERS.png as Uint8Array), DESKTOP_LIMITS, deps);

    expect(fn).toHaveBeenCalledTimes(2);
    expect(fn.mock.calls[1]?.[0]).toBe(created[0]);
    expect(fn.mock.calls[1]?.[1]).toEqual({
      resizeWidth: 7905,
      resizeHeight: 6324,
      resizeQuality: 'high',
    });
    expect(created[0]?.close).toHaveBeenCalledTimes(1);
    expect(result).toMatchObject({
      format: 'png',
      width: 7905,
      height: 6324,
      originalWidth: 10000,
      originalHeight: 8000,
      downscaled: true,
    });
    expect(result.bitmap).toBe(created[1]);
  });

  it('uses the mobile megapixel budget', async () => {
    const { deps } = fakeCreateImageBitmap({ width: 6000, height: 4000 });
    const result = await decodeImage(file(HEADERS.webp as Uint8Array), MOBILE_LIMITS, deps);
    expect(result.downscaled).toBe(true);
    expect(result.width * result.height).toBeLessThanOrEqual(16_000_000);
    expect(result.width / result.height).toBeCloseTo(1.5, 2);
  });

  it('rejects files above maxBytes as too-large without decoding', async () => {
    const { fn, deps } = fakeCreateImageBitmap({ width: 100, height: 100 });
    const limits: DecodeLimits = { maxMegapixels: 50, maxBytes: 1000, minSide: 16 };
    await expectDecodeError(
      decodeImage(file(HEADERS.jpeg as Uint8Array, 1001), limits, deps),
      'too-large',
    );
    expect(fn).not.toHaveBeenCalled();
  });

  it('rejects images with a side below minSide and releases the bitmap', async () => {
    const { deps, created } = fakeCreateImageBitmap({ width: 15, height: 400 });
    await expectDecodeError(
      decodeImage(file(HEADERS.png as Uint8Array), DESKTOP_LIMITS, deps),
      'too-small',
    );
    expect(created[0]?.close).toHaveBeenCalledTimes(1);
  });

  it('rejects panoramas that would fall below minSide after downscaling', async () => {
    const { fn, deps, created } = fakeCreateImageBitmap({ width: 4_000_000, height: 17 });
    await expectDecodeError(
      decodeImage(file(HEADERS.png as Uint8Array), DESKTOP_LIMITS, deps),
      'too-small',
    );
    expect(fn).toHaveBeenCalledTimes(1);
    expect(created[0]?.close).toHaveBeenCalledTimes(1);
  });

  it('reports TIFF as unsupported with a helpful message', async () => {
    const { fn, deps } = fakeCreateImageBitmap({ width: 100, height: 100 });
    const error = await expectDecodeError(
      decodeImage(file(HEADERS.tiffLe as Uint8Array), DESKTOP_LIMITS, deps),
      'unsupported',
    );
    expect(error.message).toMatch(/TIFF/);
    expect(error.message).toMatch(/PNG|JPEG/);
    expect(fn).not.toHaveBeenCalled();
  });

  it('reports unknown signatures as unsupported', async () => {
    const { deps } = fakeCreateImageBitmap({ width: 100, height: 100 });
    await expectDecodeError(
      decodeImage(file(Uint8Array.from(ascii('just some text in a file'))), DESKTOP_LIMITS, deps),
      'unsupported',
    );
  });

  it('reports empty files as corrupt', async () => {
    const { deps } = fakeCreateImageBitmap({ width: 100, height: 100 });
    await expectDecodeError(decodeImage(new Blob([]), DESKTOP_LIMITS, deps), 'corrupt');
  });

  it('reports decoder failures as corrupt and keeps the cause', async () => {
    const cause = new Error('The source image could not be decoded.');
    const createImageBitmapFake = vi.fn(async () => {
      throw cause;
    });
    const error = await expectDecodeError(
      decodeImage(file(HEADERS.jpeg as Uint8Array), DESKTOP_LIMITS, {
        createImageBitmap: createImageBitmapFake as unknown as typeof createImageBitmap,
      }),
      'corrupt',
    );
    expect(error.cause).toBe(cause);
  });

  it('reports zero-sized decodes as corrupt', async () => {
    const { deps, created } = fakeCreateImageBitmap({ width: 0, height: 0 });
    await expectDecodeError(
      decodeImage(file(HEADERS.gif89 as Uint8Array), DESKTOP_LIMITS, deps),
      'corrupt',
    );
    expect(created[0]?.close).toHaveBeenCalledTimes(1);
  });

  it('reports a failed downscale as too-large and releases the full-size bitmap', async () => {
    const full = fakeBitmap(10000, 8000);
    const createImageBitmapFake = vi.fn(async (source: unknown): Promise<ImageBitmap> => {
      if (source instanceof Blob) return asBitmap(full);
      throw new RangeError('Out of memory');
    });
    await expectDecodeError(
      decodeImage(file(HEADERS.png as Uint8Array), DESKTOP_LIMITS, {
        createImageBitmap: createImageBitmapFake as unknown as typeof createImageBitmap,
      }),
      'too-large',
    );
    expect(full.close).toHaveBeenCalledTimes(1);
  });

  it('reports a missing createImageBitmap as unsupported', async () => {
    const original = globalThis.createImageBitmap;
    try {
      Reflect.deleteProperty(globalThis, 'createImageBitmap');
      await expectDecodeError(
        decodeImage(file(HEADERS.png as Uint8Array), DESKTOP_LIMITS),
        'unsupported',
      );
    } finally {
      if (original) globalThis.createImageBitmap = original;
    }
  });

  describe('HEIC', () => {
    function heicFakes(options: { nativeFails: boolean }) {
      const converted = new Blob([HEADERS.png as BlobPart], { type: 'image/png' });
      const fn = vi.fn(async (source: unknown, opts?: ImageBitmapOptions): Promise<ImageBitmap> => {
        if (source instanceof Blob && source !== converted && options.nativeFails) {
          throw new Error('The source image could not be decoded.');
        }
        return asBitmap(fakeBitmap(opts?.resizeWidth ?? 3024, opts?.resizeHeight ?? 4032));
      });
      return { converted, fn, createImageBitmap: fn as unknown as typeof createImageBitmap };
    }

    it('converts with deps.convertHeic when the browser cannot decode HEIC', async () => {
      const { converted, fn, createImageBitmap } = heicFakes({ nativeFails: true });
      const convertHeic = vi.fn(async () => converted);
      const input = file(HEADERS.heic as Uint8Array, 500, 'image/heic');
      const result = await decodeImage(input, DESKTOP_LIMITS, { createImageBitmap, convertHeic });

      expect(convertHeic).toHaveBeenCalledWith(input);
      expect(fn).toHaveBeenLastCalledWith(converted, { imageOrientation: 'from-image' });
      expect(result).toMatchObject({
        format: 'heic',
        width: 3024,
        height: 4032,
        downscaled: false,
      });
    });

    it('uses native decoding when the browser supports HEIC', async () => {
      const { createImageBitmap } = heicFakes({ nativeFails: false });
      const convertHeic = vi.fn(async () => new Blob([]));
      const result = await decodeImage(file(HEADERS.heic as Uint8Array), DESKTOP_LIMITS, {
        createImageBitmap,
        convertHeic,
      });
      expect(convertHeic).not.toHaveBeenCalled();
      expect(result.format).toBe('heic');
    });

    it('lazily loads heic-to when no converter is injected', async () => {
      const { converted, createImageBitmap } = heicFakes({ nativeFails: true });
      heicToMock.mockResolvedValue(converted);
      const input = file(HEADERS.heifMif1 as Uint8Array);
      const result = await decodeImage(input, DESKTOP_LIMITS, { createImageBitmap });

      expect(heicToMock).toHaveBeenCalledWith({ blob: input, type: 'image/png' });
      expect(result.format).toBe('heic');
    });

    it('reports a failed conversion as corrupt', async () => {
      const { createImageBitmap } = heicFakes({ nativeFails: true });
      const convertHeic = vi.fn(async () => {
        throw new Error('HEIF image not found');
      });
      await expectDecodeError(
        decodeImage(file(HEADERS.heic as Uint8Array), DESKTOP_LIMITS, {
          createImageBitmap,
          convertHeic,
        }),
        'corrupt',
      );
    });

    it('applies the megapixel limit to converted images', async () => {
      const { createImageBitmap, converted } = heicFakes({ nativeFails: true });
      const limits: DecodeLimits = { ...MOBILE_LIMITS, maxMegapixels: 10 };
      const result = await decodeImage(file(HEADERS.heic as Uint8Array), limits, {
        createImageBitmap,
        convertHeic: async () => converted,
      });
      expect(result).toMatchObject({
        format: 'heic',
        downscaled: true,
        originalWidth: 3024,
        originalHeight: 4032,
      });
      expect(result.width * result.height).toBeLessThanOrEqual(10_000_000);
    });
  });
});

describe('DecodeError', () => {
  it('is an Error subclass carrying a code', () => {
    const cause = new Error('inner');
    const error = new DecodeError('nope', 'unsupported', { cause });
    expect(error).toBeInstanceOf(Error);
    expect(error.code).toBe('unsupported');
    expect(error.message).toBe('nope');
    expect(error.name).toBe('DecodeError');
    expect(error.cause).toBe(cause);
  });
});
