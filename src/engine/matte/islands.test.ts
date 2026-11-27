import { describe, expect, it } from 'vitest';
import type { Matte } from '../types';
import { removeSpecks } from './islands';

interface Box {
  readonly x0: number;
  readonly y0: number;
  readonly x1: number;
  readonly y1: number;
}

function blank(width: number, height: number): Float32Array {
  return new Float32Array(width * height);
}

/** Fills the inclusive box [x0..x1] x [y0..y1]. */
function fillBox(data: Float32Array, width: number, box: Box, value: number): void {
  for (let y = box.y0; y <= box.y1; y++) {
    for (let x = box.x0; x <= box.x1; x++) data[y * width + x] = value;
  }
}

function at(matte: Matte, x: number, y: number): number {
  return matte.data[y * matte.width + x] as number;
}

const BLOB: Box = { x0: 2, y0: 2, x1: 7, y1: 7 };

/** Deterministic PRNG (mulberry32). */
function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Brute-force BFS labelling used as an oracle. */
function bfsLabels(
  w: number,
  h: number,
  member: (i: number) => boolean,
  connectivity: 4 | 8,
): { labels: Int32Array; count: number } {
  const labels = new Int32Array(w * h);
  const steps =
    connectivity === 8
      ? [-1, 0, 1].flatMap((dy) => [-1, 0, 1].map((dx) => [dx, dy] as const))
      : ([
          [1, 0],
          [-1, 0],
          [0, 1],
          [0, -1],
        ] as const);
  let count = 0;
  for (let start = 0; start < w * h; start++) {
    if (labels[start] !== 0 || !member(start)) continue;
    count++;
    labels[start] = count;
    const queue = [start];
    while (queue.length > 0) {
      const p = queue.pop() as number;
      const px = p % w;
      const py = (p - px) / w;
      for (const [dx, dy] of steps) {
        const x = px + dx;
        const y = py + dy;
        const q = y * w + x;
        if (x < 0 || y < 0 || x >= w || y >= h || labels[q] !== 0 || !member(q)) continue;
        labels[q] = count;
        queue.push(q);
      }
    }
  }
  return { labels, count };
}

function referenceRemoveSpecks(matte: Matte, minArea: number, fillHoles: boolean): Float32Array {
  const { width: w, height: h, data } = matte;
  const out = new Float32Array(data);
  const fg = bfsLabels(w, h, (i) => (data[i] as number) > 0.02, 8);
  const solid = new Array<number>(fg.count + 1).fill(0);
  fg.labels.forEach((l, i) => {
    if (l > 0 && (data[i] as number) > 0.5) solid[l] = (solid[l] as number) + 1;
  });
  const largest = Math.max(0, ...solid);
  fg.labels.forEach((l, i) => {
    const s = solid[l] as number;
    if (l > 0 && s > 0 && s < minArea && s < largest) out[i] = 0;
  });
  if (!fillHoles) return out;
  const bg = bfsLabels(w, h, (i) => (out[i] as number) <= 0.5, 4);
  const area = new Array<number>(bg.count + 1).fill(0);
  const border = new Array<boolean>(bg.count + 1).fill(false);
  bg.labels.forEach((l, i) => {
    area[l] = (area[l] as number) + 1;
    const x = i % w;
    const y = (i - x) / w;
    if (x === 0 || y === 0 || x === w - 1 || y === h - 1) border[l] = true;
  });
  bg.labels.forEach((l, i) => {
    if (l > 0 && !border[l] && (area[l] as number) < minArea) out[i] = 1;
  });
  return out;
}

describe('removeSpecks', () => {
  it('removes a 3-pixel speck but keeps a large blob', () => {
    const w = 20;
    const data = blank(w, 20);
    fillBox(data, w, BLOB, 1);
    data[15 * w + 15] = 1;
    data[15 * w + 16] = 0.9;
    data[16 * w + 15] = 0.8;
    const out = removeSpecks({ width: w, height: 20, data }, { minArea: 10 });
    expect(at(out, 15, 15)).toBe(0);
    expect(at(out, 16, 15)).toBe(0);
    expect(at(out, 15, 16)).toBe(0);
    for (let y = BLOB.y0; y <= BLOB.y1; y++) {
      for (let x = BLOB.x0; x <= BLOB.x1; x++) expect(at(out, x, y)).toBe(1);
    }
  });

  it('keeps the largest component even if it is below minArea', () => {
    const w = 12;
    const data = blank(w, 12);
    fillBox(data, w, { x0: 1, y0: 1, x1: 3, y1: 3 }, 1);
    fillBox(data, w, { x0: 9, y0: 9, x1: 10, y1: 9 }, 1);
    const out = removeSpecks({ width: w, height: 12, data }, { minArea: 100 });
    expect(at(out, 2, 2)).toBe(1);
    expect(at(out, 9, 9)).toBe(0);
    expect(at(out, 10, 9)).toBe(0);
  });

  it('keeps every component tied for largest', () => {
    const w = 12;
    const data = blank(w, 12);
    fillBox(data, w, { x0: 1, y0: 1, x1: 2, y1: 2 }, 1);
    fillBox(data, w, { x0: 8, y0: 8, x1: 9, y1: 9 }, 1);
    const out = removeSpecks({ width: w, height: 12, data }, { minArea: 50 });
    expect(Array.from(out.data)).toEqual(Array.from(data));
  });

  it('removes the faint fringe of a removed speck but not of the kept subject', () => {
    const w = 24;
    const data = blank(w, 24);
    fillBox(data, w, { x0: 1, y0: 1, x1: 10, y1: 10 }, 0.1);
    fillBox(data, w, { x0: 2, y0: 2, x1: 9, y1: 9 }, 1);
    fillBox(data, w, { x0: 16, y0: 16, x1: 20, y1: 20 }, 0.05);
    fillBox(data, w, { x0: 17, y0: 17, x1: 19, y1: 19 }, 0.3);
    data[18 * w + 18] = 1;
    const out = removeSpecks({ width: w, height: 24, data }, { minArea: 10 });
    for (let y = 16; y <= 20; y++) {
      for (let x = 16; x <= 20; x++) expect(at(out, x, y)).toBe(0);
    }
    expect(at(out, 1, 1)).toBeCloseTo(0.1, 6);
    expect(at(out, 5, 5)).toBe(1);
  });

  it('uses 8-connectivity for foreground components', () => {
    const w = 20;
    const data = blank(w, 20);
    fillBox(data, w, BLOB, 1);
    data[14 * w + 14] = 1;
    data[15 * w + 15] = 1;
    const out = removeSpecks({ width: w, height: 20, data }, { minArea: 2 });
    expect(at(out, 14, 14)).toBe(1);
    expect(at(out, 15, 15)).toBe(1);
    const stricter = removeSpecks({ width: w, height: 20, data }, { minArea: 3 });
    expect(at(stricter, 14, 14)).toBe(0);
    expect(at(stricter, 15, 15)).toBe(0);
  });

  it('keeps small solid regions joined to the subject through a faint footprint (hair strands)', () => {
    const w = 20;
    const data = blank(w, 20);
    fillBox(data, w, BLOB, 1);
    fillBox(data, w, { x0: 8, y0: 5, x1: 14, y1: 5 }, 0.2);
    data[5 * w + 15] = 1;
    const out = removeSpecks({ width: w, height: 20, data }, { minArea: 10 });
    expect(at(out, 15, 5)).toBe(1);
    expect(at(out, 11, 5)).toBeCloseTo(0.2, 6);
  });

  it('honours custom threshold and footprintThreshold', () => {
    const w = 20;
    const data = blank(w, 20);
    fillBox(data, w, BLOB, 1);
    data[15 * w + 15] = 0.4;
    data[15 * w + 16] = 0.15;
    const defaults = removeSpecks({ width: w, height: 20, data }, { minArea: 5 });
    expect(at(defaults, 15, 15)).toBeCloseTo(0.4, 6);
    const custom = removeSpecks(
      { width: w, height: 20, data },
      { minArea: 5, threshold: 0.3, footprintThreshold: 0.2 },
    );
    expect(at(custom, 15, 15)).toBe(0);
    expect(at(custom, 16, 15)).toBeCloseTo(0.15, 6);
  });

  it('leaves faint-only regions that never reach the threshold untouched', () => {
    const w = 20;
    const data = blank(w, 20);
    fillBox(data, w, BLOB, 1);
    fillBox(data, w, { x0: 14, y0: 14, x1: 15, y1: 15 }, 0.3);
    const out = removeSpecks({ width: w, height: 20, data }, { minArea: 10 });
    expect(Array.from(out.data)).toEqual(Array.from(data));
  });

  it('fills a small enclosed hole only when fillHoles is true', () => {
    const w = 20;
    const data = blank(w, 20);
    fillBox(data, w, { x0: 5, y0: 5, x1: 14, y1: 14 }, 1);
    fillBox(data, w, { x0: 9, y0: 9, x1: 10, y1: 10 }, 0);
    data[8 * w + 9] = 0.3;
    const matte: Matte = { width: w, height: 20, data };
    const kept = removeSpecks(matte, { minArea: 10 });
    expect(at(kept, 9, 9)).toBe(0);
    expect(at(kept, 9, 8)).toBeCloseTo(0.3, 6);
    const filled = removeSpecks(matte, { minArea: 10, fillHoles: true });
    expect(at(filled, 9, 9)).toBe(1);
    expect(at(filled, 10, 10)).toBe(1);
    expect(at(filled, 9, 8)).toBe(1);
    expect(at(filled, 0, 0)).toBe(0);
  });

  it('does not fill enclosed holes at or above minArea', () => {
    const w = 20;
    const data = blank(w, 20);
    fillBox(data, w, { x0: 3, y0: 3, x1: 16, y1: 16 }, 1);
    fillBox(data, w, { x0: 8, y0: 8, x1: 11, y1: 11 }, 0);
    const out = removeSpecks({ width: w, height: 20, data }, { minArea: 16, fillHoles: true });
    expect(at(out, 9, 9)).toBe(0);
  });

  it('never fills a hole touching the border', () => {
    const w = 10;
    const data = new Float32Array(w * 10).fill(1);
    fillBox(data, w, { x0: 0, y0: 4, x1: 1, y1: 5 }, 0);
    const out = removeSpecks({ width: w, height: 10, data }, { minArea: 50, fillHoles: true });
    expect(at(out, 0, 4)).toBe(0);
    expect(at(out, 1, 5)).toBe(0);
  });

  it('fills a hole that contained a removed speck', () => {
    const w = 21;
    const data = blank(w, 21);
    fillBox(data, w, { x0: 3, y0: 3, x1: 17, y1: 17 }, 1);
    fillBox(data, w, { x0: 7, y0: 7, x1: 13, y1: 13 }, 0);
    data[10 * w + 10] = 1;
    const matte: Matte = { width: w, height: 21, data };
    expect(at(removeSpecks(matte, { minArea: 60 }), 10, 10)).toBe(0);
    const filled = removeSpecks(matte, { minArea: 60, fillHoles: true });
    for (let y = 7; y <= 13; y++) {
      for (let x = 7; x <= 13; x++) expect(at(filled, x, y)).toBe(1);
    }
  });

  it('returns a copy when minArea is 0 or there is no foreground', () => {
    const w = 6;
    const data = blank(w, 6);
    data[0] = 1;
    data[35] = 0.7;
    const zero = removeSpecks({ width: w, height: 6, data }, { minArea: 0, fillHoles: true });
    expect(zero.data).not.toBe(data);
    expect(Array.from(zero.data)).toEqual(Array.from(data));
    const empty = blank(w, 6);
    expect(
      Array.from(removeSpecks({ width: w, height: 6, data: empty }, { minArea: 5 }).data),
    ).toEqual(Array.from(empty));
  });

  it('leaves the input unmodified and returns a new matte', () => {
    const w = 20;
    const data = blank(w, 20);
    fillBox(data, w, BLOB, 1);
    data[15 * w + 15] = 1;
    data[0] = 0;
    const matte: Matte = { width: w, height: 20, data };
    const before = Array.from(data);
    const out = removeSpecks(matte, { minArea: 10, fillHoles: true });
    expect(out).not.toBe(matte);
    expect(out.data).not.toBe(data);
    expect(out.width).toBe(w);
    expect(out.height).toBe(20);
    expect(Array.from(data)).toEqual(before);
  });

  it('rejects invalid options and malformed mattes', () => {
    const matte: Matte = { width: 2, height: 2, data: new Float32Array(4) };
    expect(() => removeSpecks(matte, { minArea: Number.NaN })).toThrow(RangeError);
    expect(() => removeSpecks(matte, { minArea: -1 })).toThrow(RangeError);
    expect(() => removeSpecks(matte, { minArea: 5, threshold: 1.5 })).toThrow(RangeError);
    expect(() => removeSpecks(matte, { minArea: 5, footprintThreshold: -0.1 })).toThrow(RangeError);
    const malformed: Matte = { width: 2, height: 2, data: new Float32Array(5) };
    expect(() => removeSpecks(malformed, { minArea: 5 })).toThrow(RangeError);
  });

  it('matches a brute-force BFS reference on random mattes with thousands of labels', () => {
    const w = 160;
    const h = 120;
    let mostComponents = 0;
    for (const [seed, density] of [
      [4, 0.1],
      [1, 0.25],
      [2, 0.45],
      [3, 0.6],
    ] as const) {
      const next = rng(seed);
      const data = Float32Array.from({ length: w * h }, () => {
        const u = next();
        if (u < density) return 0.9;
        return u < density + 0.1 ? 0.1 : 0;
      });
      const matte: Matte = { width: w, height: h, data };
      const footprintComponents = bfsLabels(w, h, (i) => (data[i] as number) > 0.02, 8).count;
      mostComponents = Math.max(mostComponents, footprintComponents);
      for (const minArea of [3, 12]) {
        for (const fillHoles of [false, true]) {
          const actual = removeSpecks(matte, { minArea, fillHoles });
          expect(Array.from(actual.data)).toEqual(
            Array.from(referenceRemoveSpecks(matte, minArea, fillHoles)),
          );
        }
      }
    }
    // Exceeds the union-find's initial capacity, so label-table growth is exercised.
    expect(mostComponents).toBeGreaterThan(1024);
  });

  it('labels a long serpentine component iteratively (no recursion limits)', () => {
    const w = 400;
    const h = 300;
    const data = blank(w, h);
    // A long serpentine stroke is a single component that would overflow a recursive fill.
    for (let y = 0; y < h; y += 2) {
      for (let x = 0; x < w; x++) data[y * w + x] = 1;
      const link = (y / 2) % 2 === 0 ? w - 1 : 0;
      if (y + 1 < h) data[(y + 1) * w + link] = 1;
    }
    data[(h - 1) * w + 200] = 1;
    const out = removeSpecks({ width: w, height: h, data }, { minArea: 10 });
    expect(at(out, 0, 0)).toBe(1);
    expect(at(out, 200, h - 2)).toBe(1);
  });
});
