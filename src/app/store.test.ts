// @vitest-environment jsdom
import { describe, expect, it } from 'vitest';
import { DEFAULT_STYLE, mergePrefs, useAppStore } from './store';

const current = useAppStore.getState();

describe('mergePrefs', () => {
  it('returns the current state when nothing was saved', () => {
    expect(mergePrefs(undefined, current)).toBe(current);
  });

  it('keeps default fields missing from older saved data', () => {
    const merged = mergePrefs({ style: { dropShadow: { enabled: true } } } as never, current);
    expect(merged.style.dropShadow).toEqual({ ...DEFAULT_STYLE.dropShadow, enabled: true });
    expect(merged.style.groundShadow).toEqual(DEFAULT_STYLE.groundShadow);
    expect(merged.style.outline).toEqual(DEFAULT_STYLE.outline);
  });

  it('applies saved scalar and nested preferences', () => {
    const merged = mergePrefs(
      { hdEdges: false, preferredTier: 'pro', layout: { presetId: 'square' } } as never,
      current,
    );
    expect(merged.hdEdges).toBe(false);
    expect(merged.preferredTier).toBe('pro');
    expect(merged.layout).toEqual({ ...current.layout, presetId: 'square' });
  });

  it('ignores malformed values', () => {
    const merged = mergePrefs({ settings: 'oops', hdEdges: 'yes', style: 3 } as never, current);
    expect(merged.settings).toEqual(current.settings);
    expect(merged.hdEdges).toBe(current.hdEdges);
    expect(merged.style).toEqual(current.style);
  });
});

describe('store actions', () => {
  it('pushes and dismisses toasts, keeping at most four', () => {
    const { pushToast, dismissToast } = useAppStore.getState();
    const ids = Array.from({ length: 6 }, (_, i) => pushToast({ kind: 'info', title: `t${i}` }));
    expect(useAppStore.getState().toasts).toHaveLength(4);
    dismissToast(ids[5]!);
    expect(useAppStore.getState().toasts.map((t) => t.title)).toEqual(['t2', 't3', 't4']);
  });

  it('records strokes in an undoable history', () => {
    const { commitStroke, undoStroke, redoStroke } = useAppStore.getState();
    const stroke = {
      id: 's1',
      mode: 'erase' as const,
      points: [{ x: 0.5, y: 0.5 }],
      radius: 0.02,
      hardness: 0.5,
      strength: 1,
      edgeAware: false,
    };
    commitStroke(stroke);
    expect(useAppStore.getState().history.present).toEqual([stroke]);
    undoStroke();
    expect(useAppStore.getState().history.present).toEqual([]);
    redoStroke();
    expect(useAppStore.getState().history.present).toEqual([stroke]);
  });
});
