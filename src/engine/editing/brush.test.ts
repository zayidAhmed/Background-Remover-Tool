import { describe, expect, it } from 'vitest';
import { applyEdits, rasterizeStrokeInto, rasterizeStrokes, strokeBounds } from './brush';
import type { BrushStroke, EditLayer } from './brush';
import { createMatte, createRgba } from '../types';
import type { Matte, Rect, RgbaImage } from '../types';

function makeStroke(overrides: Partial<BrushStroke> = {}): BrushStroke {
  return {
    id: 's',
    mode: 'restore',
    points: [{ x: 0.5, y: 0.5 }],
    radius: 0.1,
    hardness: 0.5,
    strength: 1,
    edgeAware: false,
    ...overrides,
  };
}

function at(m: Matte, x: number, y: number): number {
  return m.data[y * m.width + x] as number;
}

/** Reference brush profile: 1 inside hardness·r, smoothstep down to 0 at r. */
function falloff(d: number, r: number, hardness: number): number {
  const inner = hardness * r;
  if (d <= inner) return 1;
  if (d >= r) return 0;
  const t = (d - inner) / (r - inner);
  return 1 - t * t * (3 - 2 * t);
}

/** Tight bounding box of the pixels that differ between `before` and `after`. */
function changedBounds(before: Float32Array, after: Matte): Rect | null {
  let x0 = Infinity;
  let y0 = Infinity;
  let x1 = -Infinity;
  let y1 = -Infinity;
  for (let y = 0; y < after.height; y++) {
    for (let x = 0; x < after.width; x++) {
      const i = y * after.width + x;
      if (before[i] === after.data[i]) continue;
      x0 = Math.min(x0, x);
      y0 = Math.min(y0, y);
      x1 = Math.max(x1, x);
      y1 = Math.max(y1, y);
    }
  }
  return x1 < 0 ? null : { x: x0, y: y0, width: x1 - x0 + 1, height: y1 - y0 + 1 };
}

function sum(m: Matte): number {
  let total = 0;
  for (const v of m.data) total += v;
  return total;
}

/** Distance from (px, py) to the segment a→b, plus whether the projection is interior. */
function segmentDistance(
  px: number,
  py: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
): number {
  const dx = bx - ax;
  const dy = by - ay;
  const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)));
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
}

describe('rasterizeStrokes: stamp shape', () => {
  it('stamps a single click as a disc with a full-strength centre and smoothstep falloff', () => {
    // Point at the centre of pixel (50, 50); radius 0.1 * 100 = 10 px.
    const layer = rasterizeStrokes([makeStroke({ points: [{ x: 0.505, y: 0.505 }] })], 100, 100);
    expect(at(layer, 50, 50)).toBe(1);
    expect(at(layer, 53, 50)).toBe(1);
    expect(at(layer, 57, 50)).toBeCloseTo(0.648, 5);
    expect(at(layer, 60, 50)).toBe(0);
    for (let y = 0; y < 100; y++) {
      for (let x = 0; x < 100; x++) {
        expect(at(layer, x, y)).toBeCloseTo(falloff(Math.hypot(x - 50, y - 50), 10, 0.5), 6);
      }
    }
  });

  it('draws a hard disc when hardness is 1', () => {
    const layer = rasterizeStrokes(
      [makeStroke({ points: [{ x: 0.505, y: 0.505 }], hardness: 1 })],
      100,
      100,
    );
    for (let y = 0; y < 100; y++) {
      for (let x = 0; x < 100; x++) {
        expect(at(layer, x, y)).toBe(Math.hypot(x - 50, y - 50) <= 10 ? 1 : 0);
      }
    }
  });

  it('scales the radius by pen pressure', () => {
    const point = { x: 0.505, y: 0.505, pressure: 0.5 };
    const layer = rasterizeStrokes([makeStroke({ points: [point], hardness: 1 })], 100, 100);
    for (let y = 40; y <= 60; y++) {
      for (let x = 40; x <= 60; x++) {
        expect(at(layer, x, y)).toBe(Math.hypot(x - 50, y - 50) <= 5 ? 1 : 0);
      }
    }
  });

  it('keeps a minimum radius of half a pixel', () => {
    const layer = rasterizeStrokes(
      [makeStroke({ points: [{ x: 0.505, y: 0.505 }], radius: 0 })],
      100,
      100,
    );
    expect(at(layer, 50, 50)).toBe(1);
    expect(sum(layer)).toBe(1);
  });

  it('uses the long side for the radius on non-square images', () => {
    // 256x128, radius 20/256 => 20 px in both axes; centre of pixel (128, 64), exact in binary.
    const point = { x: 128.5 / 256, y: 64.5 / 128 };
    const layer = rasterizeStrokes(
      [makeStroke({ points: [point], radius: 20 / 256, hardness: 1 })],
      256,
      128,
    );
    expect(at(layer, 128 + 20, 64)).toBe(1);
    expect(at(layer, 128 + 21, 64)).toBe(0);
    expect(at(layer, 128, 64 + 20)).toBe(1);
    expect(at(layer, 128, 64 + 21)).toBe(0);
  });
});

describe('rasterizeStrokes: strokes', () => {
  it('leaves no gaps along a long, fast horizontal stroke', () => {
    // 4 px radius, only two input points 190 px apart.
    const stroke = makeStroke({
      points: [
        { x: 0.025, y: 0.505 },
        { x: 0.975, y: 0.505 },
      ],
      radius: 0.02,
    });
    const layer = rasterizeStrokes([stroke], 200, 100);
    for (let x = 5; x < 195; x++) {
      expect(at(layer, x, 50)).toBe(1);
      expect(at(layer, x, 49)).toBe(1);
      expect(at(layer, x, 51)).toBe(1);
    }
  });

  it('follows the analytic capsule profile along a diagonal stroke spanning several tiles', () => {
    const size = 700;
    const r = 7; // 0.01 * 700
    const hardness = 0.3;
    const [ax, ay, bx, by] = [70, 70, 630, 630];
    const stroke = makeStroke({
      points: [
        { x: ax / size, y: ay / size },
        { x: bx / size, y: by / size },
      ],
      radius: r / size,
      hardness,
    });
    const layer = rasterizeStrokes([stroke], size, size);
    const halfSpacing = (0.25 * r) / 2;
    let violations = 0;
    let covered = 0;
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const d = segmentDistance(x + 0.5, y + 0.5, ax, ay, bx, by);
        const v = at(layer, x, y);
        // Stamps are at most `spacing` apart, so coverage lies between these bounds.
        const upper = falloff(d, r, hardness) + 1e-6;
        const lower = falloff(Math.hypot(d, halfSpacing), r, hardness) - 1e-6;
        if (v > upper || v < lower) violations++;
        if (v > 0) covered++;
      }
    }
    expect(violations).toBe(0);
    expect(covered).toBeGreaterThan(2 * r * 560 * Math.SQRT2 * 0.9);
  });

  it('does not accumulate overlapping stamps within one stroke', () => {
    const points = Array.from({ length: 11 }, (_, i) => ({ x: i % 2 === 0 ? 0.3 : 0.7, y: 0.5 }));
    const layer = rasterizeStrokes([makeStroke({ points, strength: 0.5 })], 100, 100);
    let max = -Infinity;
    for (const v of layer.data) max = Math.max(max, v);
    expect(max).toBeCloseTo(0.5, 6);
    expect(at(layer, 50, 50)).toBeCloseTo(0.5, 6);
  });

  it('accumulates signed values across restore and erase strokes', () => {
    const disc = { points: [{ x: 0.505, y: 0.505 }], hardness: 1 };
    const sequence: BrushStroke[] = [
      makeStroke({ ...disc, id: 'a', mode: 'restore', strength: 0.5 }),
      makeStroke({ ...disc, id: 'b', mode: 'erase', strength: 0.5 }),
      makeStroke({ ...disc, id: 'c', mode: 'restore', strength: 1 }),
      makeStroke({ ...disc, id: 'd', mode: 'erase', strength: 1 }),
    ];
    const expected = [0.5, -0.25, 1, -1];
    expected.forEach((value, i) => {
      const layer = rasterizeStrokes(sequence.slice(0, i + 1), 100, 100);
      expect(at(layer, 50, 50)).toBeCloseTo(value, 6);
    });
  });

  it('scales the edit by the stroke strength', () => {
    const full = rasterizeStrokes([makeStroke()], 100, 100);
    const restore = rasterizeStrokes([makeStroke({ strength: 0.3 })], 100, 100);
    const erase = rasterizeStrokes([makeStroke({ strength: 0.3, mode: 'erase' })], 100, 100);
    for (let i = 0; i < full.data.length; i++) {
      expect(restore.data[i]).toBeCloseTo(0.3 * (full.data[i] as number), 6);
      expect(erase.data[i]).toBeCloseTo(-0.3 * (full.data[i] as number), 6);
    }
  });

  it('covers proportionally the same area at different resolutions', () => {
    const stroke = makeStroke({
      points: [
        { x: 0.2, y: 0.3 },
        { x: 0.5, y: 0.45 },
        { x: 0.8, y: 0.7 },
      ],
      radius: 0.05,
    });
    const small = rasterizeStrokes([stroke], 100, 50);
    const large = rasterizeStrokes([stroke], 400, 200);
    const smallShare = sum(small) / (100 * 50);
    const largeShare = sum(large) / (400 * 200);
    expect(smallShare).toBeGreaterThan(0);
    expect(Math.abs(smallShare - largeShare) / largeShare).toBeLessThan(0.05);
  });

  it('only touches pixels inside the stroke bounds', () => {
    const stroke = makeStroke({
      points: [
        { x: 0.1, y: 0.8 },
        { x: 0.4, y: 0.6 },
        { x: 0.45, y: 0.9 },
      ],
      radius: 0.04,
    });
    const layer = rasterizeStrokes([stroke], 160, 120);
    const bounds = strokeBounds(stroke, 160, 120) as Rect;
    for (let y = 0; y < 120; y++) {
      for (let x = 0; x < 160; x++) {
        if (at(layer, x, y) === 0) continue;
        expect(x >= bounds.x && x < bounds.x + bounds.width).toBe(true);
        expect(y >= bounds.y && y < bounds.y + bounds.height).toBe(true);
      }
    }
  });

  it('ignores strokes without points or entirely outside the image', () => {
    const layer = rasterizeStrokes(
      [
        makeStroke({ points: [] }),
        makeStroke({
          points: [
            { x: -3, y: -3 },
            { x: -2, y: 4 },
          ],
        }),
      ],
      50,
      50,
    );
    expect(sum(layer)).toBe(0);
  });

  it('paints the in-image part of a stroke that starts far outside the image', () => {
    const stroke = makeStroke({
      points: [
        { x: -500, y: 0.505 },
        { x: 0.505, y: 0.505 },
      ],
      radius: 0.05,
      hardness: 1,
    });
    const layer = rasterizeStrokes([stroke], 100, 100);
    for (let x = 0; x <= 55; x++) expect(at(layer, x, 50)).toBe(1);
    expect(at(layer, 56, 50)).toBe(0);
  });

  it('validates its inputs', () => {
    expect(() => rasterizeStrokes([], 0, 10)).toThrow(RangeError);
    expect(() => rasterizeStrokes([], 10, 10, createRgba(5, 5))).toThrow(RangeError);
    expect(() => rasterizeStrokes([makeStroke({ radius: Number.NaN })], 10, 10)).toThrow(
      RangeError,
    );
    expect(() => rasterizeStrokes([makeStroke({ radius: -0.1 })], 10, 10)).toThrow(RangeError);
    expect(() =>
      rasterizeStrokes([makeStroke({ points: [{ x: Number.NaN, y: 0 }] })], 10, 10),
    ).toThrow(RangeError);
    expect(() =>
      rasterizeStrokes([makeStroke({ strength: Number.POSITIVE_INFINITY })], 10, 10),
    ).toThrow(RangeError);
  });
});

describe('rasterizeStrokeInto', () => {
  const W = 120;
  const H = 80;
  const strokes: BrushStroke[] = [
    makeStroke({
      id: 'a',
      points: [
        { x: 0.1, y: 0.2 },
        { x: 0.6, y: 0.7 },
      ],
      radius: 0.05,
    }),
    makeStroke({
      id: 'b',
      mode: 'erase',
      strength: 0.6,
      points: [
        { x: 0.5, y: 0.1 },
        { x: 0.45, y: 0.5 },
        { x: 0.7, y: 0.9 },
      ],
      radius: 0.03,
      hardness: 0.2,
    }),
    makeStroke({
      id: 'c',
      points: [
        { x: 0.8, y: 0.3, pressure: 0.2 },
        { x: 0.95, y: 0.5, pressure: 1 },
      ],
      radius: 0.08,
      strength: 0.8,
    }),
  ];

  it('matches rasterizeStrokes and reports tight dirty rects', () => {
    const layer: EditLayer = createMatte(W, H);
    for (const stroke of strokes) {
      const before = new Float32Array(layer.data);
      const rect = rasterizeStrokeInto(layer, stroke);
      expect(rect).not.toBeNull();
      expect(rect).toEqual(changedBounds(before, layer));
    }
    expect(Array.from(layer.data)).toEqual(Array.from(rasterizeStrokes(strokes, W, H).data));
  });

  it('returns null and leaves the layer untouched when nothing changes', () => {
    const layer = createMatte(W, H);
    const offImage = makeStroke({ points: [{ x: 2, y: 2 }] });
    expect(rasterizeStrokeInto(layer, offImage)).toBeNull();
    expect(rasterizeStrokeInto(layer, makeStroke({ strength: 0 }))).toBeNull();
    expect(sum(layer)).toBe(0);

    const hard = makeStroke({ hardness: 1 });
    expect(rasterizeStrokeInto(layer, hard)).not.toBeNull();
    const before = new Float32Array(layer.data);
    expect(rasterizeStrokeInto(layer, hard)).toBeNull();
    expect(Array.from(layer.data)).toEqual(Array.from(before));
  });

  it('rejects a layer whose buffer does not match its dimensions', () => {
    const broken: EditLayer = { width: 10, height: 10, data: new Float32Array(50) };
    expect(() => rasterizeStrokeInto(broken, makeStroke())).toThrow(RangeError);
  });
});

describe('applyEdits', () => {
  it('applies alpha + e(1 - alpha) for e > 0 and alpha(1 + e) otherwise', () => {
    const alpha: Matte = {
      width: 5,
      height: 1,
      data: Float32Array.from([0.4, 0.4, 0.4, 0.4, 0.4]),
    };
    const layer: EditLayer = {
      width: 5,
      height: 1,
      data: Float32Array.from([-1, -0.5, 0, 0.5, 1]),
    };
    const out = applyEdits(alpha, layer);
    const expected = [0, 0.2, 0.4, 0.7, 1];
    expected.forEach((v, i) => expect(out.data[i]).toBeCloseTo(v, 6));
  });

  it('handles fully transparent and fully opaque alpha', () => {
    const alpha: Matte = { width: 4, height: 1, data: Float32Array.from([0, 0, 1, 1]) };
    const layer: EditLayer = {
      width: 4,
      height: 1,
      data: Float32Array.from([0.5, -0.5, 0.5, -0.5]),
    };
    expect(Array.from(applyEdits(alpha, layer).data)).toEqual([0.5, 0, 1, 0.5]);
  });

  it('returns a new matte without mutating its inputs', () => {
    const alpha: Matte = { width: 2, height: 1, data: Float32Array.from([0.3, 0.6]) };
    const layer: EditLayer = { width: 2, height: 1, data: Float32Array.from([1, -1]) };
    const out = applyEdits(alpha, layer);
    expect(out).not.toBe(alpha);
    expect(out.data).not.toBe(alpha.data);
    expect(Array.from(alpha.data)).toEqual([Math.fround(0.3), Math.fround(0.6)]);
    expect(Array.from(layer.data)).toEqual([1, -1]);
    expect(out.width).toBe(2);
    expect(out.height).toBe(1);
  });

  it('throws when the layer size differs from the matte', () => {
    expect(() => applyEdits(createMatte(4, 4), createMatte(4, 3))).toThrow(RangeError);
  });
});

describe('strokeBounds', () => {
  it('includes the radius around a centred point', () => {
    expect(strokeBounds(makeStroke(), 100, 100)).toEqual({ x: 40, y: 40, width: 20, height: 20 });
  });

  it('clamps to the image', () => {
    expect(strokeBounds(makeStroke({ points: [{ x: 0, y: 0 }] }), 100, 100)).toEqual({
      x: 0,
      y: 0,
      width: 10,
      height: 10,
    });
    expect(strokeBounds(makeStroke({ points: [{ x: 1, y: 1 }] }), 100, 100)).toEqual({
      x: 90,
      y: 90,
      width: 10,
      height: 10,
    });
  });

  it('measures the radius against the long side', () => {
    expect(strokeBounds(makeStroke(), 200, 100)).toEqual({ x: 80, y: 30, width: 40, height: 40 });
  });

  it('spans every point of a multi-point stroke', () => {
    const stroke = makeStroke({
      points: [
        { x: 0.2, y: 0.5 },
        { x: 0.8, y: 0.3, pressure: 0.5 },
      ],
    });
    // Point 1: centre (20, 50), r 10. Point 2: centre (80, 30), r 5.
    expect(strokeBounds(stroke, 100, 100)).toEqual({ x: 10, y: 25, width: 75, height: 35 });
  });

  it('returns null for empty or off-image strokes', () => {
    expect(strokeBounds(makeStroke({ points: [] }), 100, 100)).toBeNull();
    expect(strokeBounds(makeStroke({ points: [{ x: 3, y: 3 }] }), 100, 100)).toBeNull();
  });
});

describe('edge-aware strokes (depend on ../matte/guidedFilter)', () => {
  /** Black left half, white right half: a sharp vertical edge at x = edgeX. */
  function verticalEdgeGuide(width: number, height: number, edgeX: number): RgbaImage {
    const guide = createRgba(width, height);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const o = (y * width + x) * 4;
        const v = x >= edgeX ? 255 : 0;
        guide.data[o] = v;
        guide.data[o + 1] = v;
        guide.data[o + 2] = v;
        guide.data[o + 3] = 255;
      }
    }
    return guide;
  }

  // 64x32 image, edge at x = 32, a 16 px brush running down x = 20 whose soft falloff
  // (8..16 px from the centre) straddles the edge.
  const W = 64;
  const H = 32;
  const guide = verticalEdgeGuide(W, H, 32);
  const base = makeStroke({
    points: [
      { x: 20 / W, y: 0 },
      { x: 20 / W, y: 1 },
    ],
    radius: 16 / W,
    hardness: 0.5,
  });
  const smart: BrushStroke = { ...base, edgeAware: true };

  it('leaks less across a sharp image edge than the plain stroke', () => {
    const plain = rasterizeStrokes([base], W, H, guide);
    const aware = rasterizeStrokes([smart], W, H, guide);
    let plainLeak = 0;
    let awareLeak = 0;
    let plainInside = 0;
    let awareInside = 0;
    for (let x = 0; x < W; x++) {
      if (x >= 32) {
        plainLeak += at(plain, x, 16);
        awareLeak += at(aware, x, 16);
      } else {
        plainInside += at(plain, x, 16);
        awareInside += at(aware, x, 16);
      }
    }
    expect(plainLeak).toBeGreaterThan(0.3);
    // Less total coverage beyond the edge, and a much lower peak right across it.
    expect(awareLeak).toBeLessThan(0.8 * plainLeak);
    expect(at(aware, 32, 16)).toBeLessThan(0.6 * at(plain, 32, 16));
    // The transition becomes a step at the image edge instead of a ramp across it.
    expect(at(aware, 31, 16) - at(aware, 32, 16)).toBeGreaterThan(0.5);
    // The painted side keeps (almost) all of its coverage.
    expect(awareInside).toBeGreaterThan(0.95 * plainInside);
    for (const v of aware.data) {
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThanOrEqual(1);
    }
  });

  it('behaves like a plain stroke when no guide is given', () => {
    const plain = rasterizeStrokes([base], W, H);
    const aware = rasterizeStrokes([smart], W, H);
    expect(Array.from(aware.data)).toEqual(Array.from(plain.data));
  });

  it('matches between rasterizeStrokeInto and rasterizeStrokes and stays inside the stroke bounds', () => {
    const other = makeStroke({
      mode: 'erase',
      edgeAware: true,
      points: [
        { x: 0.6, y: 0.2 },
        { x: 0.4, y: 0.8 },
      ],
      radius: 0.1,
    });
    const layer = createMatte(W, H);
    for (const stroke of [smart, other]) {
      const before = new Float32Array(layer.data);
      const rect = rasterizeStrokeInto(layer, stroke, guide);
      expect(rect).toEqual(changedBounds(before, layer));
      const bounds = strokeBounds(stroke, W, H) as Rect;
      const r = rect as Rect;
      expect(r.x).toBeGreaterThanOrEqual(bounds.x);
      expect(r.y).toBeGreaterThanOrEqual(bounds.y);
      expect(r.x + r.width).toBeLessThanOrEqual(bounds.x + bounds.width);
      expect(r.y + r.height).toBeLessThanOrEqual(bounds.y + bounds.height);
    }
    expect(Array.from(layer.data)).toEqual(
      Array.from(rasterizeStrokes([smart, other], W, H, guide).data),
    );
  });

  it('has no seams between processing tiles', () => {
    // Tall image so the stroke spans several tiles vertically. Stamps repeat every 4 rows
    // (spacing 0.25 * 16 px), so rows 4k apart must match regardless of tile boundaries.
    const tallH = 600;
    const tallGuide = verticalEdgeGuide(W, tallH, 32);
    const stroke = makeStroke({
      edgeAware: true,
      points: [
        { x: 20 / W, y: 0 },
        { x: 20 / W, y: 1 },
      ],
      radius: 16 / tallH,
    });
    const layer = rasterizeStrokes([stroke], W, tallH, tallGuide);
    for (let row = 248; row <= 264; row++) {
      for (const shifted of [row - 200, row + 256]) {
        for (let x = 0; x < W; x++) {
          expect(at(layer, x, shifted)).toBeCloseTo(at(layer, x, row), 4);
        }
      }
    }
  });
});
