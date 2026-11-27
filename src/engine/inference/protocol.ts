/**
 * Typed message protocol between the UI thread (EngineClient) and the engine worker.
 * Every request carries an id; the worker answers with exactly one `result` or `error`
 * for that id, and may emit any number of `progress` events in between.
 */
import type { Capabilities, TierDecision } from '../capabilities';
import type { Composition } from '../compose/render';
import type { ExportFormat } from '../compose/exportImage';
import type { ImageFormat } from '../decode/decode';
import type { BrushStroke } from '../editing/brush';
import type { Backend, Rect, RefineSettings, TierId } from '../types';

export type ProgressStage = 'download' | 'warmup' | 'decode' | 'inference' | 'refine' | 'encode';

export interface ProgressEvent {
  readonly type: 'progress';
  readonly requestId: number;
  readonly stage: ProgressStage;
  /** 0..1 when known. */
  readonly fraction?: number;
  readonly loaded?: number;
  readonly total?: number;
  readonly detail?: string;
}

export interface ImageInfo {
  readonly width: number;
  readonly height: number;
  readonly originalWidth: number;
  readonly originalHeight: number;
  readonly format: ImageFormat;
  readonly downscaled: boolean;
}

export interface RenderOutput {
  /** Colour-decontaminated cut-out (RGBA, premultiplied by the browser on upload) at the render size. */
  readonly foreground: ImageBitmap;
  /** Alpha mask rendered as white-on-transparent, for the mask view and outline. */
  readonly mask: ImageBitmap;
  /** Sticker outline mask (white with alpha) when requested. */
  readonly outline?: ImageBitmap;
  readonly width: number;
  readonly height: number;
  /** Subject bounds in render-size pixels; null when nothing was kept. */
  readonly bounds: Rect | null;
  readonly ms: number;
}

/** Canvas layout intent; the worker computes bounds and the canvas plan at full resolution. */
export interface LayoutIntent {
  readonly presetId: string;
  readonly autoCrop: boolean;
  /** Share of the subject size added on each side, 0..0.5. */
  readonly padding: number;
}

/** Visual style; lengths in FULL-resolution pixels unless the type documents a share. */
export interface StyleIntent {
  readonly background: SerializableBackground;
  readonly dropShadow?: Composition['dropShadow'];
  readonly groundShadow?: Composition['groundShadow'];
  readonly outline?: { readonly widthPx: number; readonly color: string };
}

export interface ExportRequestOptions {
  readonly settings: RefineSettings;
  readonly strokes: readonly BrushStroke[];
  readonly layout: LayoutIntent;
  readonly style: StyleIntent;
  readonly format: ExportFormat;
  readonly quality: number;
  /** Export the bare alpha mask (white subject on black) instead of the composition. */
  readonly maskOnly?: boolean;
}

export type SerializableBackground =
  | { type: 'transparent' }
  | { type: 'color'; color: string }
  | { type: 'gradient'; angleDeg: number; stops: ReadonlyArray<{ offset: number; color: string }> }
  | { type: 'image'; blob: Blob; fit: 'cover' | 'contain' }
  | { type: 'blur'; amount: number; dim: number };

export type EngineRequest =
  | { type: 'init' }
  | { type: 'selectTier'; preferred?: TierId }
  | {
      type: 'loadModel';
      tier: TierId;
      backend: Backend;
      mirrorBase?: string;
      preferMirror?: boolean;
    }
  | { type: 'setImage'; file: Blob; previewMaxSide: number }
  | { type: 'segment'; hdEdges: boolean; maxTiles?: number }
  | {
      type: 'render';
      settings: RefineSettings;
      strokes: readonly BrushStroke[];
      /** Outline width in full-resolution pixels (0/undefined = no outline mask). */
      outlineWidthPx?: number;
    }
  | { type: 'export'; options: ExportRequestOptions }
  | { type: 'cancel'; targetId: number }
  | { type: 'releaseImage' }
  | { type: 'dispose' };

export interface EngineResponseMap {
  init: Capabilities;
  selectTier: TierDecision;
  loadModel: { tier: TierId; backend: Backend; createMs: number; fromCache: boolean };
  setImage: ImageInfo & {
    /** The original image at preview size (for compare/original views and blur backgrounds). */
    readonly preview: ImageBitmap;
    readonly previewWidth: number;
    readonly previewHeight: number;
  };
  segment: { ms: number; tiles: number };
  render: RenderOutput;
  export: { blob: Blob; width: number; height: number };
  cancel: { cancelled: boolean };
  releaseImage: { released: true };
  dispose: { disposed: true };
}

export type RequestType = EngineRequest['type'];

export interface RequestEnvelope {
  readonly id: number;
  readonly request: EngineRequest;
}

export interface ResultMessage<T extends RequestType = RequestType> {
  readonly type: 'result';
  readonly requestId: number;
  readonly value: EngineResponseMap[T];
}

export interface ErrorMessage {
  readonly type: 'error';
  readonly requestId: number;
  readonly code: EngineErrorCode;
  readonly message: string;
  /** Finer-grained cause, e.g. an InferenceFailure such as 'device-lost'. */
  readonly reason?: string;
}

export type EngineErrorCode =
  | 'no-model'
  | 'no-image'
  | 'no-matte'
  | 'cancelled'
  | 'download-failed'
  | 'inference-failed'
  | 'decode-failed'
  | 'export-failed'
  | 'internal';

export type WorkerMessage = ProgressEvent | ResultMessage | ErrorMessage;

/** Error raised by the engine with a machine-readable code; survives the worker boundary. */
export class EngineError extends Error {
  readonly code: EngineErrorCode;
  /** Optional finer-grained cause (e.g. inference failure class). */
  readonly reason?: string;

  constructor(code: EngineErrorCode, message: string, reason?: string) {
    super(message);
    this.name = 'EngineError';
    this.code = code;
    if (reason !== undefined) this.reason = reason;
  }
}
