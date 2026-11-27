import { describe, expect, it } from 'vitest';
import type { Matte } from '../types';
import { resizeFloatBilinear } from './resample';
import { blendTiles, planEdgeTiles, type EdgeTile, type TileResult } from './detailBoost';

function matteFrom(width: number, height: number, value: (x: number, y: number) => number): Matte {
  const data = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) data[y * width + x] = value(x, y);
  }
  return { width, height, data };
}

/** Opaque disc with a soft (uncertain, alpha 0.5) ring of the given thickness at radius r. */
function ringMatte(
  width: number,
  height: number,
  cx: number,
  cy: number,
  r: number,
  thickness: number,
): Matte {
  return matteFrom(width, height, (x, y) => {
    const d = Math.hypot(x + 0.5 - cx, y + 0.5 - cy);
    if (Math.abs(d - r) < thickness / 2) return 0.5;
    return d < r ? 1 : 0;
  });
}

function contains(tile: EdgeTile, px: number, py: number, slack = 0): boolean {
  return (
    px >= tile.x - slack &&
    px < tile.x + tile.size + slack &&
    py >= tile.y - slack &&
    py < tile.y + tile.size + slack
  );
}

function constantResult(tile: EdgeTile, value: number, matteSize = tile.size): TileResult {
  return { tile, matte: matteFrom(matteSize, matteSize, () => value) };
}

function cropMatte(base: Matte, tile: EdgeTile): Matte {
  return matteFrom(
    tile.size,
    tile.size,
    (x, y) => base.data[(tile.y + y) * base.width + tile.x + x] as number,
  );
}

function at(matte: Matte, x: number, y: number): number {
  return matte.data[y * matte.width + x] as number;
}

describe('planEdgeTiles', () => {
  const allUncertain = matteFrom(1000, 750, () => 0.5);

  it('returns [] when the long side is below 1.5x the model resolution', () => {
    expect(planEdgeTiles(allUncertain, 1500, 1000, { modelResolution: 1024, maxTiles: 8 })).toEqual(
      [],
    );
  });

  it('returns [] for a fully confident matte', () => {
    const confident = matteFrom(1000, 750, (x) => (x < 500 ? 0 : 1));
    expect(planEdgeTiles(confident, 4000, 3000, { modelResolution: 1024, maxTiles: 8 })).toEqual(
      [],
    );
  });

  it('returns [] when maxTiles is 0', () => {
    expect(planEdgeTiles(allUncertain, 4000, 3000, { modelResolution: 1024, maxTiles: 0 })).toEqual(
      [],
    );
  });

  it('returns square integer tiles inside the image, capped at maxTiles and at least modelResolution', () => {
    const tiles = planEdgeTiles(allUncertain, 4000, 3000, { modelResolution: 1024, maxTiles: 3 });
    expect(tiles).toHaveLength(3);
    for (const t of tiles) {
      expect(Number.isInteger(t.x) && Number.isInteger(t.y) && Number.isInteger(t.size)).toBe(true);
      expect(t.x).toBeGreaterThanOrEqual(0);
      expect(t.y).toBeGreaterThanOrEqual(0);
      expect(t.x + t.size).toBeLessThanOrEqual(4000);
      expect(t.y + t.size).toBeLessThanOrEqual(3000);
      expect(t.size).toBeGreaterThanOrEqual(1024);
    }
  });

  it('sizes tiles as max(modelResolution, longSide / zoom)', () => {
    const zoom2 = planEdgeTiles(allUncertain, 4000, 3000, { modelResolution: 1024, maxTiles: 1 });
    expect(zoom2[0]?.size).toBe(2000);
    const zoom4 = planEdgeTiles(allUncertain, 4000, 3000, {
      modelResolution: 1024,
      maxTiles: 1,
      zoom: 4,
    });
    expect(zoom4[0]?.size).toBe(1024);
  });

  it('clamps the tile size to the short side of an elongated image', () => {
    const strip = matteFrom(600, 80, () => 0.5);
    const tiles = planEdgeTiles(strip, 6000, 800, { modelResolution: 1024, maxTiles: 8 });
    expect(tiles.length).toBeGreaterThan(0);
    expect(tiles.length).toBeLessThanOrEqual(8);
    for (const t of tiles) {
      expect(t.size).toBe(800);
      expect(t.y).toBe(0);
      expect(t.x + t.size).toBeLessThanOrEqual(6000);
    }
  });

  it('concentrates tiles on an uncertain ring in one quadrant of a full-resolution matte', () => {
    const base = ringMatte(4000, 3000, 3000, 2250, 400, 16);
    const tiles = planEdgeTiles(base, 4000, 3000, {
      modelResolution: 512,
      maxTiles: 8,
      zoom: 4,
      minUncertainShare: 1e-6,
    });
    expect(tiles.length).toBeGreaterThan(0);
    expect(tiles.length).toBeLessThanOrEqual(8);
    for (const t of tiles) {
      expect(t.size).toBe(1000);
      expect(t.x + t.size).toBeGreaterThan(2000);
      expect(t.y + t.size).toBeGreaterThan(1500);
    }
    // Every point of the ring is covered (to within one analysis cell).
    for (let a = 0; a < 360; a += 3) {
      const px = 3000 + 400 * Math.cos((a * Math.PI) / 180);
      const py = 2250 + 400 * Math.sin((a * Math.PI) / 180);
      expect(tiles.some((t) => contains(t, px, py, 8))).toBe(true);
    }
  });

  it('maps a lower-resolution base matte onto the image coordinate space', () => {
    // 1000x750 base for a 4000x3000 image: ring centre (3000, 2250), radius 400 in image px.
    const base = ringMatte(1000, 750, 750, 562.5, 100, 4);
    const tiles = planEdgeTiles(base, 4000, 3000, {
      modelResolution: 512,
      maxTiles: 8,
      zoom: 4,
      minUncertainShare: 1e-6,
    });
    expect(tiles.length).toBeGreaterThan(0);
    for (const t of tiles) {
      expect(t.x + t.size).toBeGreaterThan(2000);
      expect(t.y + t.size).toBeGreaterThan(1500);
      expect(t.x + t.size).toBeLessThanOrEqual(4000);
      expect(t.y + t.size).toBeLessThanOrEqual(3000);
    }
    for (let a = 0; a < 360; a += 3) {
      const px = 3000 + 400 * Math.cos((a * Math.PI) / 180);
      const py = 2250 + 400 * Math.sin((a * Math.PI) / 180);
      expect(tiles.some((t) => contains(t, px, py, 8))).toBe(true);
    }
  });

  it('handles a square model-resolution base for a landscape image', () => {
    // Uncertain blob at the right-hand side of a 1024x1024 base stretched over 4000x3000.
    const base = matteFrom(1024, 1024, (x, y) =>
      x >= 900 && x < 950 && y >= 500 && y < 550 ? 0.5 : 0,
    );
    const tiles = planEdgeTiles(base, 4000, 3000, { modelResolution: 512, maxTiles: 8, zoom: 4 });
    expect(tiles.length).toBeGreaterThan(0);
    // Blob in image coordinates: x in [3516, 3711), y in [1465, 1611).
    for (const t of tiles) {
      expect(t.x + t.size).toBeGreaterThan(3516);
      expect(t.y + t.size).toBeGreaterThan(1465);
      expect(t.y).toBeLessThan(1611);
    }
    expect(tiles.some((t) => contains(t, 3600, 1530))).toBe(true);
  });

  it('does not pick two nearly identical tiles for one small uncertain region', () => {
    // Blob at image x in [800, 948), y in [100, 200): inside both grid tiles x=0 and x=750.
    const base = matteFrom(1000, 750, (x, y) =>
      x >= 200 && x < 237 && y >= 25 && y < 50 ? 0.5 : 0,
    );
    const tiles = planEdgeTiles(base, 4000, 3000, { modelResolution: 512, maxTiles: 8, zoom: 4 });
    expect(tiles).toHaveLength(1);
    const [tile] = tiles as [EdgeTile];
    expect(contains(tile, 800, 100) && contains(tile, 947, 199)).toBe(true);
  });

  it('returns tiles in raster order', () => {
    const tiles = planEdgeTiles(allUncertain, 4000, 3000, {
      modelResolution: 512,
      maxTiles: 8,
      zoom: 4,
    });
    expect(tiles.length).toBe(8);
    for (let i = 1; i < tiles.length; i++) {
      const prev = tiles[i - 1] as EdgeTile;
      const cur = tiles[i] as EdgeTile;
      expect(prev.y < cur.y || (prev.y === cur.y && prev.x < cur.x)).toBe(true);
    }
  });

  it('skips regions whose uncertain share is below minUncertainShare', () => {
    // 10 uncertain base pixels = 160 image px in a 1000x1000 tile: share 1.6e-4.
    const base = matteFrom(1000, 750, (x, y) => (y === 300 && x >= 100 && x < 110 ? 0.5 : 0));
    const options = { modelResolution: 512, maxTiles: 8, zoom: 4 };
    expect(planEdgeTiles(base, 4000, 3000, options)).toEqual([]);
    expect(planEdgeTiles(base, 4000, 3000, { ...options, minUncertainShare: 1e-4 })).toHaveLength(
      1,
    );
  });

  it('does not mutate the base matte', () => {
    const base = ringMatte(400, 300, 300, 225, 40, 3);
    const before = new Float32Array(base.data);
    planEdgeTiles(base, 4000, 3000, { modelResolution: 512, maxTiles: 4, zoom: 4 });
    expect(base.data).toEqual(before);
  });

  it('rejects invalid options and dimensions', () => {
    const plan = (
      opts: Partial<Parameters<typeof planEdgeTiles>[3]>,
      w = 4000,
      h = 3000,
    ): unknown =>
      planEdgeTiles(allUncertain, w, h, { modelResolution: 1024, maxTiles: 4, ...opts });
    expect(() => plan({ modelResolution: 0 })).toThrow(RangeError);
    expect(() => plan({ maxTiles: -1 })).toThrow(RangeError);
    expect(() => plan({ zoom: 0 })).toThrow(RangeError);
    expect(() => plan({ overlap: 1 })).toThrow(RangeError);
    expect(() => plan({ uncertainLow: 0.9, uncertainHigh: 0.1 })).toThrow(RangeError);
    expect(() => plan({ minUncertainShare: 2 })).toThrow(RangeError);
    expect(() => plan({}, 0, 3000)).toThrow(RangeError);
    expect(() =>
      planEdgeTiles({ width: 10, height: 10, data: new Float32Array(5) }, 4000, 3000, {
        modelResolution: 1024,
        maxTiles: 4,
      }),
    ).toThrow(RangeError);
  });
});

describe('blendTiles', () => {
  /** 300x300: transparent left, opaque right, soft uncertain ramp over columns 145..154. */
  const edgeBase = matteFrom(300, 300, (x) => (x < 145 ? 0 : x >= 155 ? 1 : (x - 144) / 11));
  const centreTile: EdgeTile = { x: 50, y: 50, size: 200 };

  it('returns a copy of the base when there are no results', () => {
    const out = blendTiles(edgeBase, []);
    expect(out.data).not.toBe(edgeBase.data);
    expect(out.data).toEqual(edgeBase.data);
    expect(out.width).toBe(300);
    expect(out.height).toBe(300);
  });

  it('leaves the base unchanged where the tile result agrees with it', () => {
    const out = blendTiles(edgeBase, [
      { tile: centreTile, matte: cropMatte(edgeBase, centreTile) },
    ]);
    for (let i = 0; i < out.data.length; i++) {
      expect(out.data[i]).toBeCloseTo(edgeBase.data[i] as number, 5);
    }
  });

  it('never overwrites confident base pixels far from the uncertain band', () => {
    const out = blendTiles(edgeBase, [constantResult(centreTile, 0.3)]);
    // Default band: round(0.02 * 200) = 4 px full weight, fading to 0 at 8 px.
    for (let y = 0; y < 300; y++) {
      for (let x = 0; x < 300; x++) {
        if (x < 135 || x > 164) expect(at(out, x, y)).toBe(at(edgeBase, x, y));
      }
    }
  });

  it('moves uncertain band pixels toward the tile value', () => {
    const out = blendTiles(edgeBase, [constantResult(centreTile, 0.3)]);
    // Tile centre: full window and band weight, so the tile value wins outright.
    expect(at(out, 150, 150)).toBeCloseTo(0.3, 5);
    // Near the tile's top edge the window is small but the pixel still moves toward the tile.
    const base = at(edgeBase, 152, 56);
    const blended = at(out, 152, 56);
    expect(Math.abs(blended - 0.3)).toBeLessThan(Math.abs(base - 0.3));
    expect(Math.abs(blended - base)).toBeGreaterThan(0);
  });

  it('extends the full-weight zone with a larger bandPixels', () => {
    const narrow = blendTiles(edgeBase, [constantResult(centreTile, 0.3)]);
    const wide = blendTiles(edgeBase, [constantResult(centreTile, 0.3)], { bandPixels: 20 });
    // Column 125 is 20 px from the band: untouched by default, fully replaced with bandPixels 20.
    expect(at(narrow, 125, 150)).toBe(0);
    expect(at(wide, 125, 150)).toBeCloseTo(0.3, 5);
  });

  it('leaves no visible seam along tile borders for smooth inputs', () => {
    const base = matteFrom(400, 400, (x) => 0.3 + (0.4 * x) / 399);
    const out = blendTiles(base, [constantResult({ x: 100, y: 100, size: 200 }, 1)]);
    expect(at(out, 200, 200)).toBeCloseTo(1, 5);
    let maxStep = 0;
    for (let y = 0; y < 400; y++) {
      for (let x = 0; x < 400; x++) {
        if (x + 1 < 400) maxStep = Math.max(maxStep, Math.abs(at(out, x + 1, y) - at(out, x, y)));
        if (y + 1 < 400) maxStep = Math.max(maxStep, Math.abs(at(out, x, y + 1) - at(out, x, y)));
      }
    }
    expect(maxStep).toBeLessThan(0.05);
  });

  it('does not fade tile edges that lie on the image border', () => {
    const base = matteFrom(300, 300, () => 0.5);
    const out = blendTiles(base, [constantResult({ x: 0, y: 0, size: 200 }, 0.9)]);
    expect(at(out, 0, 0)).toBeCloseTo(0.9, 5);
    expect(at(out, 0, 100)).toBeCloseTo(0.9, 5);
    expect(Math.abs(at(out, 199, 100) - 0.5)).toBeLessThan(0.01);
  });

  it('averages overlapping tiles by weight', () => {
    const base = matteFrom(300, 300, () => 0.5);
    const out = blendTiles(base, [
      constantResult(centreTile, 0.2),
      constantResult(centreTile, 0.6),
    ]);
    expect(at(out, 150, 150)).toBeCloseTo(0.4, 5);
  });

  it('is independent of the order of overlapping tiles', () => {
    const base = matteFrom(300, 300, (x, y) => 0.3 + (0.4 * (x + y)) / 598);
    const a = constantResult({ x: 0, y: 0, size: 200 }, 0.1);
    const b = constantResult({ x: 100, y: 100, size: 200 }, 0.7);
    const ab = blendTiles(base, [a, b]);
    const ba = blendTiles(base, [b, a]);
    for (let i = 0; i < ab.data.length; i++)
      expect(ab.data[i]).toBeCloseTo(ba.data[i] as number, 6);
    // Both windows are 1 at (150, 150), so it gets the plain mean of the two tiles.
    expect(at(ab, 150, 150)).toBeCloseTo(0.4, 5);
  });

  it('still counts a tile that lies entirely inside the union of earlier tiles', () => {
    const base = matteFrom(300, 300, () => 0.5);
    const left = constantResult({ x: 0, y: 0, size: 200 }, 0.1);
    const right = constantResult({ x: 100, y: 0, size: 200 }, 0.3);
    const middle = constantResult({ x: 50, y: 0, size: 200 }, 0.9);
    const nestedLast = blendTiles(base, [left, right, middle]);
    const nestedFirst = blendTiles(base, [middle, left, right]);
    for (let i = 0; i < nestedLast.data.length; i++) {
      expect(nestedLast.data[i]).toBeCloseTo(nestedFirst.data[i] as number, 6);
    }
    // All three windows are 1 at (150, 100): plain mean of 0.1, 0.3 and 0.9.
    expect(at(nestedLast, 150, 100)).toBeCloseTo(0.4333333, 5);
  });

  it('resizes tile mattes of any size bilinearly to the tile size', () => {
    const base = matteFrom(300, 300, () => 0.5);
    const small = matteFrom(2, 3, (x, y) => (y === 0 ? 0.1 : y === 1 ? 0.4 : 0.9) + x * 0.05);
    const out = blendTiles(base, [{ tile: centreTile, matte: small }]);
    const expected = resizeFloatBilinear(small.data, 2, 3, 200, 200);
    for (const [lx, ly] of [
      [40, 40],
      [100, 70],
      [160, 120],
      [75, 159],
    ] as const) {
      expect(at(out, 50 + lx, 50 + ly)).toBeCloseTo(expected[ly * 200 + lx] as number, 5);
    }
    const lowRes = blendTiles(base, [constantResult(centreTile, 0.8, 50)]);
    expect(at(lowRes, 150, 150)).toBeCloseTo(0.8, 5);
  });

  it('does not mutate its inputs', () => {
    const base = matteFrom(300, 300, (x, y) => ((x * 7 + y * 3) % 100) / 100);
    const results = [
      constantResult(centreTile, 0.3),
      constantResult({ x: 100, y: 0, size: 200 }, 0.8, 64),
    ];
    const baseBefore = new Float32Array(base.data);
    const mattesBefore = results.map((r) => new Float32Array(r.matte.data));
    const out = blendTiles(base, results);
    expect(out.data).not.toBe(base.data);
    expect(base.data).toEqual(baseBefore);
    results.forEach((r, i) => expect(r.matte.data).toEqual(mattesBefore[i]));
  });

  it('rejects tiles outside the base, malformed mattes and invalid options', () => {
    const ok = constantResult(centreTile, 0.5);
    expect(() => blendTiles(edgeBase, [constantResult({ x: 200, y: 0, size: 200 }, 0.5)])).toThrow(
      RangeError,
    );
    expect(() => blendTiles(edgeBase, [constantResult({ x: -1, y: 0, size: 100 }, 0.5)])).toThrow(
      RangeError,
    );
    expect(() =>
      blendTiles(edgeBase, [constantResult({ x: 0.5, y: 0, size: 100 }, 0.5, 100)]),
    ).toThrow(RangeError);
    expect(() =>
      blendTiles(edgeBase, [
        { tile: centreTile, matte: { width: 10, height: 10, data: new Float32Array(3) } },
      ]),
    ).toThrow(RangeError);
    expect(() => blendTiles(edgeBase, [ok], { featherShare: 0.8 })).toThrow(RangeError);
    expect(() => blendTiles(edgeBase, [ok], { bandPixels: -1 })).toThrow(RangeError);
    expect(() => blendTiles(edgeBase, [ok], { uncertainLow: 0.7, uncertainHigh: 0.2 })).toThrow(
      RangeError,
    );
  });
});
