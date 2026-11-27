import { describe, expect, it } from 'vitest';
import {
  canRedo,
  canUndo,
  createHistory,
  DEFAULT_HISTORY_LIMIT,
  pushHistory,
  redo,
  undo,
} from './history';

describe('createHistory', () => {
  it('starts with only a present state', () => {
    const h = createHistory('a');
    expect(h.present).toBe('a');
    expect(h.past).toEqual([]);
    expect(h.future).toEqual([]);
    expect(canUndo(h)).toBe(false);
    expect(canRedo(h)).toBe(false);
  });

  it('defaults the limit to 100 past states', () => {
    expect(DEFAULT_HISTORY_LIMIT).toBe(100);
    let h = createHistory(0);
    for (let i = 1; i <= 150; i++) h = pushHistory(h, i);
    expect(h.past).toHaveLength(100);
    expect(h.past[0]).toBe(50);
    expect(h.present).toBe(150);
  });

  it('rejects invalid limits', () => {
    expect(() => createHistory('a', -1)).toThrow(RangeError);
    expect(() => createHistory('a', 1.5)).toThrow(RangeError);
    expect(() => createHistory('a', Number.NaN)).toThrow(RangeError);
  });

  it('accepts an unbounded limit', () => {
    let h = createHistory(0, Number.POSITIVE_INFINITY);
    for (let i = 1; i <= 300; i++) h = pushHistory(h, i);
    expect(h.past).toHaveLength(300);
  });
});

describe('pushHistory', () => {
  it('moves the present into the past and clears the future', () => {
    let h = createHistory('a');
    h = pushHistory(h, 'b');
    h = pushHistory(h, 'c');
    h = undo(h);
    expect(canRedo(h)).toBe(true);
    h = pushHistory(h, 'd');
    expect(h.past).toEqual(['a', 'b']);
    expect(h.present).toBe('d');
    expect(h.future).toEqual([]);
  });

  it('trims the oldest past states beyond the limit', () => {
    let h = createHistory('a', 2);
    h = pushHistory(h, 'b');
    h = pushHistory(h, 'c');
    h = pushHistory(h, 'd');
    expect(h.past).toEqual(['b', 'c']);
    expect(h.present).toBe('d');
  });

  it('keeps no past with a limit of 0', () => {
    let h = createHistory('a', 0);
    h = pushHistory(h, 'b');
    expect(h.past).toEqual([]);
    expect(canUndo(h)).toBe(false);
  });

  it('keeps the limit across undo/redo/push cycles', () => {
    let h = createHistory(0, 3);
    for (let i = 1; i <= 5; i++) h = pushHistory(h, i);
    h = undo(undo(h));
    h = pushHistory(h, 99);
    for (let i = 0; i < 5; i++) h = pushHistory(h, 100 + i);
    expect(h.past).toHaveLength(3);
  });
});

describe('undo / redo', () => {
  it('walks back and forward through the states', () => {
    let h = createHistory(1);
    h = pushHistory(h, 2);
    h = pushHistory(h, 3);

    h = undo(h);
    expect(h.present).toBe(2);
    expect(h.past).toEqual([1]);
    expect(h.future).toEqual([3]);

    h = undo(h);
    expect(h.present).toBe(1);
    expect(h.future).toEqual([2, 3]);
    expect(canUndo(h)).toBe(false);

    h = redo(h);
    expect(h.present).toBe(2);
    h = redo(h);
    expect(h.present).toBe(3);
    expect(h.past).toEqual([1, 2]);
    expect(h.future).toEqual([]);
    expect(canRedo(h)).toBe(false);
  });

  it('returns the same history when there is nothing to undo or redo', () => {
    const h = createHistory('only');
    expect(undo(h)).toBe(h);
    expect(redo(h)).toBe(h);
  });

  it('preserves the limit through undo and redo', () => {
    let h = createHistory(0, 2);
    h = pushHistory(h, 1);
    h = pushHistory(h, 2);
    h = redo(undo(h));
    h = pushHistory(h, 3);
    expect(h.past).toEqual([1, 2]);
  });
});

describe('immutability', () => {
  it('never mutates the input history or its arrays', () => {
    const base = pushHistory(pushHistory(createHistory('a'), 'b'), 'c');
    const snapshot = JSON.stringify(base);
    const pastRef = base.past;

    const afterUndo = undo(base);
    const afterPush = pushHistory(base, 'd');
    const afterRedo = redo(afterUndo);

    expect(JSON.stringify(base)).toBe(snapshot);
    expect(base.past).toBe(pastRef);
    expect(afterUndo).not.toBe(base);
    expect(afterUndo.past).not.toBe(base.past);
    expect(afterPush.past).not.toBe(base.past);
    expect(afterRedo).not.toBe(afterUndo);
    expect(afterRedo.future).not.toBe(afterUndo.future);
  });

  it('does not copy or clone the stored values', () => {
    const value = { id: 1 };
    const h = pushHistory(createHistory(value), { id: 2 });
    expect(undo(h).present).toBe(value);
  });
});
