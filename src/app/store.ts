/**
 * Application state (zustand). Holds pure state and synchronous actions only; everything
 * that talks to the engine worker lives in controller.ts. User preferences are persisted
 * to localStorage; images, bitmaps and jobs never are.
 */
import { create } from 'zustand';
import { createJSONStorage, persist, type StateStorage } from 'zustand/middleware';
import type { Capabilities, TierDecision } from '../engine/capabilities';
import type { DropShadowParams, GroundShadowParams } from '../engine/compose/effects';
import type { ExportFormat } from '../engine/compose/exportImage';
import type { BrushStroke } from '../engine/editing/brush';
import { createHistory, pushHistory, redo, undo, type History } from '../engine/editing/history';
import type { ImageInfo, ProgressStage, RenderOutput } from '../engine/inference/protocol';
import {
  DEFAULT_REFINE_SETTINGS,
  type Backend,
  type RefineSettings,
  type TierId,
} from '../engine/types';

export type ViewMode = 'result' | 'compare' | 'mask' | 'original';
export type Backdrop = 'checker' | 'light' | 'dark';
export type Tool = 'move' | 'restore' | 'erase';
export type InspectorTab = 'refine' | 'background' | 'effects' | 'canvas' | 'export';

export type EngineStatus =
  | 'idle'
  | 'starting'
  | 'downloading'
  | 'warming'
  | 'decoding'
  | 'segmenting'
  | 'rendering'
  | 'exporting'
  | 'ready'
  | 'error';

export interface BrushSettings {
  /** Normalised to the image's long side. */
  readonly radius: number;
  readonly hardness: number;
  readonly strength: number;
  readonly edgeAware: boolean;
}

export type UiBackground =
  | { readonly type: 'transparent' }
  | { readonly type: 'color'; readonly color: string }
  | {
      readonly type: 'gradient';
      readonly angleDeg: number;
      readonly stops: ReadonlyArray<{ readonly offset: number; readonly color: string }>;
    }
  | {
      readonly type: 'image';
      readonly blob: Blob;
      readonly bitmap: ImageBitmap;
      readonly fit: 'cover' | 'contain';
    }
  | { readonly type: 'blur'; readonly amount: number; readonly dim: number };

export interface StyleState {
  readonly background: UiBackground;
  readonly dropShadow: DropShadowParams & { readonly enabled: boolean };
  readonly groundShadow: GroundShadowParams & { readonly enabled: boolean };
  /** Outline width in full-resolution pixels. */
  readonly outline: { readonly enabled: boolean; readonly widthPx: number; readonly color: string };
}

export interface LayoutState {
  readonly presetId: string;
  readonly autoCrop: boolean;
  readonly padding: number;
}

export interface ExportPrefs {
  readonly format: ExportFormat;
  readonly quality: number;
}

export interface ViewState {
  readonly mode: ViewMode;
  /** Compare slider position 0..1 (share of the width showing the result). */
  readonly compare: number;
  /** 'fit' or a zoom factor relative to preview pixels. */
  readonly zoom: number | 'fit';
  readonly panX: number;
  readonly panY: number;
  readonly backdrop: Backdrop;
}

export type JobStatus = 'queued' | 'processing' | 'ready' | 'error';

export interface Job {
  readonly id: string;
  readonly file: File;
  readonly name: string;
  readonly status: JobStatus;
  readonly error?: string;
  readonly info?: ImageInfo;
  /** Object URL of a small thumbnail of the original. */
  readonly thumbUrl?: string;
}

export interface ProgressInfo {
  readonly stage: ProgressStage;
  readonly fraction?: number;
  readonly loaded?: number;
  readonly total?: number;
  readonly detail?: string;
}

export type ToastKind = 'info' | 'success' | 'warning' | 'error';

export interface Toast {
  readonly id: string;
  readonly kind: ToastKind;
  readonly title: string;
  readonly message?: string;
  readonly action?: { readonly label: string; readonly run: () => void };
}

export interface PreviewImage {
  readonly bitmap: ImageBitmap;
  readonly width: number;
  readonly height: number;
}

export interface AppState {
  // Engine
  readonly capabilities: Capabilities | null;
  readonly decision: TierDecision | null;
  readonly preferredTier: TierId | null;
  readonly activeModel: { readonly tier: TierId; readonly backend: Backend } | null;
  readonly status: EngineStatus;
  readonly progress: ProgressInfo | null;
  readonly lastError: string | null;

  // Jobs (batch queue)
  readonly jobs: readonly Job[];
  readonly activeJobId: string | null;

  // Studio
  readonly studioOpen: boolean;
  readonly original: PreviewImage | null;
  readonly render: RenderOutput | null;
  readonly settings: RefineSettings;
  readonly hdEdges: boolean;
  readonly history: History<readonly BrushStroke[]>;
  readonly tool: Tool;
  readonly brush: BrushSettings;
  readonly view: ViewState;
  readonly style: StyleState;
  readonly layout: LayoutState;
  readonly exportPrefs: ExportPrefs;
  readonly inspectorTab: InspectorTab;
  readonly toasts: readonly Toast[];

  // Actions
  setSettings(patch: Partial<RefineSettings>): void;
  resetSettings(): void;
  setHdEdges(enabled: boolean): void;
  commitStroke(stroke: BrushStroke): void;
  undoStroke(): void;
  redoStroke(): void;
  clearStrokes(): void;
  setTool(tool: Tool): void;
  setBrush(patch: Partial<BrushSettings>): void;
  setView(patch: Partial<ViewState>): void;
  setStyle(patch: Partial<StyleState>): void;
  setLayout(patch: Partial<LayoutState>): void;
  setExportPrefs(patch: Partial<ExportPrefs>): void;
  setInspectorTab(tab: InspectorTab): void;
  pushToast(toast: Omit<Toast, 'id'>): string;
  dismissToast(id: string): void;
}

export const DEFAULT_BRUSH: BrushSettings = {
  radius: 0.025,
  hardness: 0.6,
  strength: 1,
  edgeAware: true,
};

export const DEFAULT_VIEW: ViewState = {
  mode: 'result',
  compare: 0.5,
  zoom: 'fit',
  panX: 0,
  panY: 0,
  backdrop: 'checker',
};

export const DEFAULT_STYLE: StyleState = {
  background: { type: 'transparent' },
  dropShadow: {
    enabled: false,
    angleDeg: 90,
    distance: 0.02,
    blur: 0.04,
    opacity: 0.35,
    color: '#000000',
  },
  groundShadow: { enabled: false, width: 0.9, height: 0.12, blur: 0.04, opacity: 0.45, offsetY: 0 },
  outline: { enabled: false, widthPx: 24, color: '#ffffff' },
};

export const DEFAULT_LAYOUT: LayoutState = { presetId: 'original', autoCrop: false, padding: 0.06 };
export const DEFAULT_EXPORT: ExportPrefs = { format: 'png', quality: 0.92 };

let toastCounter = 0;

/**
 * localStorage that skips writes when the serialised preferences haven't changed. The persist
 * middleware serialises on every state change (pan, progress events), but prefs rarely change.
 */
function dedupedLocalStorage(): StateStorage {
  const last = new Map<string, string>();
  return {
    getItem: (name) => localStorage.getItem(name),
    setItem: (name, value) => {
      if (last.get(name) === value) return;
      last.set(name, value);
      localStorage.setItem(name, value);
    },
    removeItem: (name) => {
      last.delete(name);
      localStorage.removeItem(name);
    },
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** Merges saved preferences over the defaults, one level deep for nested objects. */
export function mergePrefs(persisted: Partial<AppState> | undefined, current: AppState): AppState {
  if (!isRecord(persisted)) return current;
  const saved = persisted as Record<string, unknown>;
  const pick = <T extends object>(key: keyof AppState, fallback: T): T =>
    isRecord(saved[key]) ? { ...fallback, ...(saved[key] as Partial<T>) } : fallback;
  const savedStyle = isRecord(saved.style) ? (saved.style as Partial<StyleState>) : {};
  const style: StyleState = {
    background: isRecord(savedStyle.background) ? savedStyle.background : current.style.background,
    dropShadow: {
      ...current.style.dropShadow,
      ...(isRecord(savedStyle.dropShadow) ? savedStyle.dropShadow : {}),
    },
    groundShadow: {
      ...current.style.groundShadow,
      ...(isRecord(savedStyle.groundShadow) ? savedStyle.groundShadow : {}),
    },
    outline: {
      ...current.style.outline,
      ...(isRecord(savedStyle.outline) ? savedStyle.outline : {}),
    },
  };
  return {
    ...current,
    preferredTier: (saved.preferredTier as AppState['preferredTier']) ?? current.preferredTier,
    hdEdges: typeof saved.hdEdges === 'boolean' ? saved.hdEdges : current.hdEdges,
    settings: pick('settings', current.settings),
    brush: pick('brush', current.brush),
    layout: pick('layout', current.layout),
    exportPrefs: pick('exportPrefs', current.exportPrefs),
    view: pick('view', current.view),
    style,
  };
}

/** Persisted preference subset (no blobs/bitmaps). */
function persistedStyle(style: StyleState): StyleState {
  return style.background.type === 'image'
    ? { ...style, background: { type: 'transparent' } }
    : style;
}

export const useAppStore = create<AppState>()(
  persist(
    (set) => ({
      capabilities: null,
      decision: null,
      preferredTier: null,
      activeModel: null,
      status: 'idle',
      progress: null,
      lastError: null,
      jobs: [],
      activeJobId: null,
      studioOpen: false,
      original: null,
      render: null,
      settings: DEFAULT_REFINE_SETTINGS,
      hdEdges: true,
      history: createHistory<readonly BrushStroke[]>([]),
      tool: 'move',
      brush: DEFAULT_BRUSH,
      view: DEFAULT_VIEW,
      style: DEFAULT_STYLE,
      layout: DEFAULT_LAYOUT,
      exportPrefs: DEFAULT_EXPORT,
      inspectorTab: 'refine',
      toasts: [],

      setSettings: (patch) => set((s) => ({ settings: { ...s.settings, ...patch } })),
      resetSettings: () => set({ settings: DEFAULT_REFINE_SETTINGS }),
      setHdEdges: (enabled) => set({ hdEdges: enabled }),
      commitStroke: (stroke) =>
        set((s) => ({ history: pushHistory(s.history, [...s.history.present, stroke]) })),
      undoStroke: () => set((s) => ({ history: undo(s.history) })),
      redoStroke: () => set((s) => ({ history: redo(s.history) })),
      clearStrokes: () =>
        set((s) => (s.history.present.length === 0 ? {} : { history: pushHistory(s.history, []) })),
      setTool: (tool) => set({ tool }),
      setBrush: (patch) => set((s) => ({ brush: { ...s.brush, ...patch } })),
      setView: (patch) => set((s) => ({ view: { ...s.view, ...patch } })),
      setStyle: (patch) => set((s) => ({ style: { ...s.style, ...patch } })),
      setLayout: (patch) => set((s) => ({ layout: { ...s.layout, ...patch } })),
      setExportPrefs: (patch) => set((s) => ({ exportPrefs: { ...s.exportPrefs, ...patch } })),
      setInspectorTab: (tab) => set({ inspectorTab: tab }),
      pushToast: (toast) => {
        const id = `t${++toastCounter}`;
        set((s) => ({ toasts: [...s.toasts.slice(-3), { ...toast, id }] }));
        return id;
      },
      dismissToast: (id) => set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),
    }),
    {
      name: 'imageforge:prefs',
      version: 1,
      storage: createJSONStorage(dedupedLocalStorage),
      // Deep-merge nested preference objects so older or partial saved data can't drop fields.
      merge: (persisted, current) =>
        mergePrefs(persisted as Partial<AppState> | undefined, current),
      partialize: (s) => ({
        preferredTier: s.preferredTier,
        settings: s.settings,
        hdEdges: s.hdEdges,
        brush: s.brush,
        style: persistedStyle(s.style),
        layout: s.layout,
        exportPrefs: s.exportPrefs,
        view: { ...DEFAULT_VIEW, backdrop: s.view.backdrop },
      }),
    },
  ),
);

/** The currently selected job, if any. */
export function selectActiveJob(state: AppState): Job | null {
  return state.jobs.find((job) => job.id === state.activeJobId) ?? null;
}
