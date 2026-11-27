/**
 * Generic, immutable undo/redo history. Every operation returns a new object and never
 * mutates its input; stored values are kept by reference (never cloned).
 */

/** Default number of past states kept by `createHistory`. */
export const DEFAULT_HISTORY_LIMIT = 100;

/** Undo/redo stack: `past` is oldest-first, `future` is next-redo-first. */
export interface History<T> {
  readonly past: readonly T[];
  readonly present: T;
  readonly future: readonly T[];
  /** Maximum number of past states kept (defaults to `DEFAULT_HISTORY_LIMIT` when absent). */
  readonly limit?: number;
}

/**
 * Creates a history holding only `initial`.
 *
 * @param limit Maximum past states kept: a non-negative integer or `Infinity` (default 100).
 * @throws RangeError when `limit` is invalid.
 */
export function createHistory<T>(initial: T, limit: number = DEFAULT_HISTORY_LIMIT): History<T> {
  assertLimit(limit);
  return { past: [], present: initial, future: [], limit };
}

/**
 * Records `next` as the new present: the old present moves to the past (oldest states are
 * dropped beyond the limit) and the redo stack is cleared.
 */
export function pushHistory<T>(h: History<T>, next: T): History<T> {
  const limit = limitOf(h);
  const past = [...h.past, h.present];
  const trimmed = past.length > limit ? past.slice(past.length - limit) : past;
  return { past: trimmed, present: next, future: [], limit };
}

/** Steps back one state. Returns `h` itself when there is nothing to undo. */
export function undo<T>(h: History<T>): History<T> {
  if (h.past.length === 0) return h;
  const previous = h.past[h.past.length - 1] as T;
  return {
    past: h.past.slice(0, -1),
    present: previous,
    future: [h.present, ...h.future],
    limit: limitOf(h),
  };
}

/** Steps forward one state. Returns `h` itself when there is nothing to redo. */
export function redo<T>(h: History<T>): History<T> {
  if (h.future.length === 0) return h;
  const next = h.future[0] as T;
  return {
    past: [...h.past, h.present],
    present: next,
    future: h.future.slice(1),
    limit: limitOf(h),
  };
}

/** True when `undo` would change the history. */
export function canUndo<T>(h: History<T>): boolean {
  return h.past.length > 0;
}

/** True when `redo` would change the history. */
export function canRedo<T>(h: History<T>): boolean {
  return h.future.length > 0;
}

function limitOf<T>(h: History<T>): number {
  return h.limit ?? DEFAULT_HISTORY_LIMIT;
}

function assertLimit(limit: number): void {
  const valid = limit === Number.POSITIVE_INFINITY || (Number.isInteger(limit) && limit >= 0);
  if (!valid) throw new RangeError(`History limit must be a non-negative integer, got ${limit}`);
}
