/**
 * Stateful request handlers behind the engine worker. Holds the model session, the current
 * image (full resolution + preview guide) and the segmentation matte. All heavy work lives
 * here; worker.ts only does message plumbing. Dependencies are injectable for tests.
 */
import {
  bitmapToRgba,
  fitWithin,
  matteToGrayRgba,
  matteToWhiteRgba,
  rgbaToBitmap,
} from './bitmaps';
import { detectCapabilities, selectTier, type Capabilities } from './capabilities';
import { effectsForRender, renderExport } from './exportRender';
import { DESKTOP_LIMITS, MOBILE_LIMITS, decodeImage, DecodeError } from './decode/decode';
import { outlineMatte } from './compose/effects';
import { subjectBounds } from './compose/layout';
import { classifyInferenceError, describeFailure } from './inference/errors';
import {
  EngineError,
  type EngineRequest,
  type EngineResponseMap,
  type ProgressEvent,
  type RequestType,
} from './inference/protocol';
import type { SessionHandle } from './inference/session';
import { loadModel } from './modelLoader';
import { resizeRgbaArea } from './matte/resample';
import { refineMatte } from './pipeline';
import { segmentImage } from './segment';
import type { Matte, RgbaImage } from './types';

export interface HostContext {
  readonly signal: AbortSignal;
  progress(event: Omit<ProgressEvent, 'type' | 'requestId'>): void;
}

export interface HostReply<T extends RequestType = RequestType> {
  readonly value: EngineResponseMap[T];
  readonly transfer: Transferable[];
}

export interface HostDeps {
  readonly detect: typeof detectCapabilities;
  readonly select: typeof selectTier;
  readonly load: typeof loadModel;
  readonly decode: typeof decodeImage;
  readonly segment: typeof segmentImage;
  readonly refine: typeof refineMatte;
  readonly toRgba: typeof bitmapToRgba;
  readonly toBitmap: typeof rgbaToBitmap;
  readonly exportImage: typeof renderExport;
  readonly now: () => number;
}

interface LoadedImage {
  readonly bitmap: ImageBitmap;
  readonly full: RgbaImage;
  readonly preview: RgbaImage;
}

const defaultDeps: HostDeps = {
  detect: detectCapabilities,
  select: selectTier,
  load: loadModel,
  decode: decodeImage,
  segment: segmentImage,
  refine: refineMatte,
  toRgba: bitmapToRgba,
  toBitmap: rgbaToBitmap,
  exportImage: renderExport,
  now: () => performance.now(),
};

function reply<T extends RequestType>(
  value: EngineResponseMap[T],
  transfer: Transferable[] = [],
): HostReply<T> {
  return { value, transfer };
}

export class EngineHost {
  private caps: Capabilities | null = null;
  private session: SessionHandle | null = null;
  private image: LoadedImage | null = null;
  private matte: Matte | null = null;
  private readonly deps: HostDeps;

  constructor(deps: Partial<HostDeps> = {}) {
    this.deps = { ...defaultDeps, ...deps };
  }

  /** Dispatches one request. Throws EngineError on failure. */
  async handle(request: EngineRequest, ctx: HostContext): Promise<HostReply> {
    switch (request.type) {
      case 'init':
        return reply<'init'>(await this.capabilities());
      case 'selectTier':
        return reply<'selectTier'>(
          this.deps.select(
            await this.capabilities(),
            request.preferred ? { preferred: request.preferred } : {},
          ),
        );
      case 'loadModel':
        return this.loadModel(request, ctx);
      case 'setImage':
        return this.setImage(request, ctx);
      case 'segment':
        return this.segment(request, ctx);
      case 'render':
        return this.render(request);
      case 'export':
        return this.exportImage(request, ctx);
      case 'releaseImage':
        this.releaseImage();
        return reply<'releaseImage'>({ released: true });
      case 'dispose':
        this.releaseImage();
        await this.session?.release();
        this.session = null;
        return reply<'dispose'>({ disposed: true });
      case 'cancel':
        return reply<'cancel'>({ cancelled: false });
    }
  }

  private async capabilities(): Promise<Capabilities> {
    this.caps ??= await this.deps.detect();
    return this.caps;
  }

  private async loadModel(
    request: Extract<EngineRequest, { type: 'loadModel' }>,
    ctx: HostContext,
  ): Promise<HostReply<'loadModel'>> {
    if (
      this.session &&
      this.session.tier === request.tier &&
      this.session.backend === request.backend
    ) {
      return reply<'loadModel'>({
        tier: request.tier,
        backend: request.backend,
        createMs: 0,
        fromCache: true,
      });
    }
    await this.session?.release();
    this.session = null;
    const loaded = await this.deps.load({
      tier: request.tier,
      backend: request.backend,
      ...(request.mirrorBase !== undefined ? { mirrorBase: request.mirrorBase } : {}),
      ...(request.preferMirror !== undefined ? { preferMirror: request.preferMirror } : {}),
      signal: ctx.signal,
      onDownload: (p) =>
        ctx.progress({
          stage: 'download',
          loaded: p.loaded,
          total: p.total,
          fraction: p.total ? p.loaded / p.total : 0,
          detail: p.phase,
        }),
      onWarmup: () => ctx.progress({ stage: 'warmup' }),
    });
    this.session = loaded.session;
    return reply<'loadModel'>({
      tier: request.tier,
      backend: request.backend,
      createMs: loaded.createMs,
      fromCache: loaded.fromCache,
    });
  }

  private async setImage(
    request: Extract<EngineRequest, { type: 'setImage' }>,
    ctx: HostContext,
  ): Promise<HostReply<'setImage'>> {
    ctx.progress({ stage: 'decode' });
    const caps = await this.capabilities();
    let decoded;
    try {
      decoded = await this.deps.decode(
        request.file,
        caps.isMobile ? MOBILE_LIMITS : DESKTOP_LIMITS,
      );
    } catch (error) {
      const message =
        error instanceof DecodeError || error instanceof Error ? error.message : String(error);
      throw new EngineError(
        'decode-failed',
        message,
        error instanceof DecodeError ? error.code : undefined,
      );
    }
    this.releaseImage();
    const full = this.deps.toRgba(decoded.bitmap);
    const size = fitWithin(full.width, full.height, request.previewMaxSide);
    const preview =
      size.width === full.width ? full : resizeRgbaArea(full, size.width, size.height);
    this.image = { bitmap: decoded.bitmap, full, preview };
    const previewBitmap = await this.deps.toBitmap(preview);
    return reply<'setImage'>(
      {
        width: decoded.width,
        height: decoded.height,
        originalWidth: decoded.originalWidth,
        originalHeight: decoded.originalHeight,
        format: decoded.format,
        downscaled: decoded.downscaled,
        preview: previewBitmap,
        previewWidth: preview.width,
        previewHeight: preview.height,
      },
      [previewBitmap],
    );
  }

  private async segment(
    request: Extract<EngineRequest, { type: 'segment' }>,
    ctx: HostContext,
  ): Promise<HostReply<'segment'>> {
    const session = this.requireSession();
    const image = this.requireImage();
    const started = this.deps.now();
    ctx.progress({ stage: 'inference', fraction: 0 });
    try {
      const result = await this.deps.segment(image.full, session, {
        hdEdges: request.hdEdges,
        ...(request.maxTiles !== undefined ? { maxTiles: request.maxTiles } : {}),
        signal: ctx.signal,
        onPass: (done, total) =>
          ctx.progress({ stage: 'inference', fraction: done / total, detail: `${done}/${total}` }),
      });
      this.matte = result.matte;
      return reply<'segment'>({ ms: Math.round(this.deps.now() - started), tiles: result.tiles });
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') {
        throw new EngineError('cancelled', 'Cancelled');
      }
      const failure = classifyInferenceError(error);
      throw new EngineError('inference-failed', describeFailure(failure), failure);
    }
  }

  private async render(
    request: Extract<EngineRequest, { type: 'render' }>,
  ): Promise<HostReply<'render'>> {
    const image = this.requireImage();
    const matte = this.requireMatte();
    const started = this.deps.now();
    const scale = image.preview.width / image.full.width;
    const out = this.deps.refine({
      guide: image.preview,
      baseMatte: matte,
      settings: request.settings,
      strokes: request.strokes,
      scale,
    });
    const foreground = await this.deps.toBitmap(out.foreground);
    const mask = await this.deps.toBitmap(matteToWhiteRgba(out.alpha));
    const outlinePx = (request.outlineWidthPx ?? 0) * scale;
    const outline =
      outlinePx > 0
        ? await this.deps.toBitmap(matteToWhiteRgba(outlineMatte(out.alpha, outlinePx)))
        : undefined;
    const transfer: Transferable[] = outline ? [foreground, mask, outline] : [foreground, mask];
    return reply<'render'>(
      {
        foreground,
        mask,
        ...(outline ? { outline } : {}),
        width: out.alpha.width,
        height: out.alpha.height,
        bounds: subjectBounds(out.alpha),
        ms: Math.round(this.deps.now() - started),
      },
      transfer,
    );
  }

  private async exportImage(
    request: Extract<EngineRequest, { type: 'export' }>,
    ctx: HostContext,
  ): Promise<HostReply<'export'>> {
    const image = this.requireImage();
    const matte = this.requireMatte();
    const { options } = request;
    ctx.progress({ stage: 'refine' });
    const out = this.deps.refine({
      guide: image.full,
      baseMatte: matte,
      settings: options.settings,
      strokes: options.strokes,
      scale: 1,
    });
    ctx.progress({ stage: 'encode' });
    try {
      if (options.maskOnly) {
        const blob = await this.deps.exportImage.mask(
          await this.deps.toBitmap(matteToGrayRgba(out.alpha)),
        );
        return reply<'export'>({ blob, width: out.alpha.width, height: out.alpha.height });
      }
      const effects = await effectsForRender(out.alpha, options.style, this.deps.toBitmap);
      const result = await this.deps.exportImage.composite({
        foreground: await this.deps.toBitmap(out.foreground),
        original: image.bitmap,
        alpha: out.alpha,
        outline: effects.outline,
        options,
      });
      return reply<'export'>(result);
    } catch (error) {
      if (error instanceof EngineError) throw error;
      throw new EngineError(
        'export-failed',
        error instanceof Error ? error.message : String(error),
      );
    }
  }

  private releaseImage(): void {
    this.image?.bitmap.close();
    this.image = null;
    this.matte = null;
  }

  private requireSession(): SessionHandle {
    if (!this.session) throw new EngineError('no-model', 'No model is loaded yet.');
    return this.session;
  }

  private requireImage(): LoadedImage {
    if (!this.image) throw new EngineError('no-image', 'No image is loaded.');
    return this.image;
  }

  private requireMatte(): Matte {
    if (!this.matte) throw new EngineError('no-matte', 'The image has not been processed yet.');
    return this.matte;
  }
}
