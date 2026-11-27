import { describe, expect, it } from 'vitest';
import {
  brushScreenRadius,
  clampZoom,
  fitScale,
  identityPlan,
  MAX_ZOOM,
  MIN_ZOOM,
  screenToStage,
  stageToImage,
  stageTransform,
  zoomAbout,
} from './viewportMath';

const viewport = { width: 1000, height: 800 };

describe('fitScale', () => {
  it('shrinks large stages to fit inside the margins', () => {
    expect(fitScale({ width: 2000, height: 1000 }, viewport, 0)).toBe(0.5);
  });

  it('never enlarges small stages beyond 1:1', () => {
    expect(fitScale({ width: 100, height: 100 }, viewport)).toBe(1);
  });

  it('is limited by the tighter dimension', () => {
    expect(fitScale({ width: 500, height: 1600 }, viewport, 0)).toBe(0.5);
  });

  it('handles empty stages', () => {
    expect(fitScale({ width: 0, height: 10 }, viewport)).toBe(1);
  });
});

describe('clampZoom', () => {
  it('clamps to the supported range and repairs NaN', () => {
    expect(clampZoom(100)).toBe(MAX_ZOOM);
    expect(clampZoom(0)).toBe(MIN_ZOOM);
    expect(clampZoom(Number.NaN)).toBe(1);
  });
});

describe('stageTransform', () => {
  it('centres a fitted stage and ignores pan', () => {
    const t = stageTransform({ width: 2000, height: 1000 }, viewport, 'fit', 50, 50);
    expect(t.scale).toBeCloseTo((1000 - 64) / 2000);
    expect(t.x + (2000 * t.scale) / 2).toBeCloseTo(500);
    expect(t.y + (1000 * t.scale) / 2).toBeCloseTo(400);
  });

  it('applies pan when zoomed', () => {
    const t = stageTransform({ width: 400, height: 400 }, viewport, 2, 10, -20);
    expect(t).toEqual({ x: 100 + 10, y: 0 - 20, scale: 2 });
  });
});

describe('zoomAbout', () => {
  it('keeps the anchored stage point fixed on screen', () => {
    const stage = { width: 800, height: 600 };
    const current = stageTransform(stage, viewport, 1, 0, 0);
    const anchor = { x: 300, y: 250 };
    const before = screenToStage(anchor, current);
    const next = zoomAbout(stage, viewport, current, 3, anchor);
    const after = stageTransform(stage, viewport, next.zoom, next.panX, next.panY);
    const mapped = screenToStage(anchor, after);
    expect(mapped.x).toBeCloseTo(before.x);
    expect(mapped.y).toBeCloseTo(before.y);
    expect(next.zoom).toBe(3);
  });
});

describe('stageToImage', () => {
  it('maps through the canvas plan into normalised coordinates', () => {
    const plan = { width: 1000, height: 1000, drawX: 100, drawY: 200, scale: 0.5 };
    const p = stageToImage({ x: 100 + 0.5 * 400, y: 200 + 0.5 * 300 }, plan, {
      width: 800,
      height: 600,
    });
    expect(p.x).toBeCloseTo(0.5);
    expect(p.y).toBeCloseTo(0.5);
  });

  it('is the identity for an identity plan', () => {
    const size = { width: 200, height: 100 };
    expect(stageToImage({ x: 50, y: 25 }, identityPlan(size), size)).toEqual({ x: 0.25, y: 0.25 });
  });
});

describe('brushScreenRadius', () => {
  it('scales the normalised radius by image, plan and view', () => {
    const size = { width: 1000, height: 500 };
    expect(
      brushScreenRadius(
        0.02,
        size,
        { ...identityPlan(size), scale: 0.5 },
        { x: 0, y: 0, scale: 2 },
      ),
    ).toBeCloseTo(20);
  });
});
