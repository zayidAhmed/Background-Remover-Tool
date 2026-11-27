import { describe, expect, it } from 'vitest';
import { gradientLine, renderComposition } from './render';
import type { Background, Composition, Context2D, RenderSources } from './render';
import type { CanvasPlan } from './layout';

interface DrawState {
  globalCompositeOperation: GlobalCompositeOperation;
  globalAlpha: number;
  fillStyle: string | CanvasGradient | CanvasPattern;
  filter: string;
  shadowColor: string;
  shadowBlur: number;
  shadowOffsetX: number;
  shadowOffsetY: number;
  imageSmoothingEnabled: boolean;
  imageSmoothingQuality: ImageSmoothingQuality;
}

interface Call {
  readonly op: string;
  readonly args: readonly unknown[];
  readonly state: DrawState;
}

const DEFAULT_STATE: DrawState = {
  globalCompositeOperation: 'source-over',
  globalAlpha: 1,
  fillStyle: '#000000',
  filter: 'none',
  shadowColor: 'rgba(0, 0, 0, 0)',
  shadowBlur: 0,
  shadowOffsetX: 0,
  shadowOffsetY: 0,
  imageSmoothingEnabled: true,
  imageSmoothingQuality: 'low',
};

class FakeGradient {
  readonly stops: Array<{ offset: number; color: string }> = [];
  constructor(readonly line: readonly number[]) {}
  addColorStop(offset: number, color: string): void {
    this.stops.push({ offset, color });
  }
}

/** Canvas 2D fake that records every call together with the drawing state at that moment. */
class RecordingContext implements Context2D {
  globalCompositeOperation: GlobalCompositeOperation = DEFAULT_STATE.globalCompositeOperation;
  globalAlpha = DEFAULT_STATE.globalAlpha;
  fillStyle: string | CanvasGradient | CanvasPattern = DEFAULT_STATE.fillStyle;
  filter = DEFAULT_STATE.filter;
  shadowColor = DEFAULT_STATE.shadowColor;
  shadowBlur = DEFAULT_STATE.shadowBlur;
  shadowOffsetX = DEFAULT_STATE.shadowOffsetX;
  shadowOffsetY = DEFAULT_STATE.shadowOffsetY;
  imageSmoothingEnabled = DEFAULT_STATE.imageSmoothingEnabled;
  imageSmoothingQuality: ImageSmoothingQuality = DEFAULT_STATE.imageSmoothingQuality;

  readonly calls: Call[] = [];
  readonly gradients: FakeGradient[] = [];
  private readonly stack: DrawState[] = [];
  maxDepth = 0;
  minDepth = 0;

  private snapshot(): DrawState {
    return {
      globalCompositeOperation: this.globalCompositeOperation,
      globalAlpha: this.globalAlpha,
      fillStyle: this.fillStyle,
      filter: this.filter,
      shadowColor: this.shadowColor,
      shadowBlur: this.shadowBlur,
      shadowOffsetX: this.shadowOffsetX,
      shadowOffsetY: this.shadowOffsetY,
      imageSmoothingEnabled: this.imageSmoothingEnabled,
      imageSmoothingQuality: this.imageSmoothingQuality,
    };
  }

  private record(op: string, args: readonly unknown[]): void {
    this.calls.push({ op, args, state: this.snapshot() });
  }

  save(): void {
    this.record('save', []);
    this.stack.push(this.snapshot());
    this.maxDepth = Math.max(this.maxDepth, this.stack.length);
  }

  restore(): void {
    this.record('restore', []);
    const state = this.stack.pop();
    if (!state) {
      this.minDepth = -1;
      return;
    }
    Object.assign(this, state);
  }

  clearRect(...args: number[]): void {
    this.record('clearRect', args);
  }
  fillRect(...args: number[]): void {
    this.record('fillRect', args);
  }
  drawImage(...args: unknown[]): void {
    this.record('drawImage', args);
  }
  createLinearGradient(x0: number, y0: number, x1: number, y1: number): CanvasGradient {
    this.record('createLinearGradient', [x0, y0, x1, y1]);
    const gradient = new FakeGradient([x0, y0, x1, y1]);
    this.gradients.push(gradient);
    return gradient;
  }
  beginPath(): void {
    this.record('beginPath', []);
  }
  ellipse(...args: unknown[]): void {
    this.record('ellipse', args);
  }
  fill(...args: unknown[]): void {
    this.record('fill', args);
  }
  translate(...args: number[]): void {
    this.record('translate', args);
  }
  scale(...args: number[]): void {
    this.record('scale', args);
  }
  setTransform(...args: unknown[]): void {
    this.record('setTransform', args);
  }

  ops(): string[] {
    return this.calls.map((c) => c.op);
  }

  draws(image: unknown): Call[] {
    return this.calls.filter((c) => c.op === 'drawImage' && c.args[0] === image);
  }

  indexOfDraw(image: unknown): number {
    return this.calls.findIndex((c) => c.op === 'drawImage' && c.args[0] === image);
  }

  balanced(): boolean {
    const saves = this.calls.filter((c) => c.op === 'save').length;
    const restores = this.calls.filter((c) => c.op === 'restore').length;
    return saves === restores && this.minDepth === 0 && this.stack.length === 0;
  }
}

function fakeImage(name: string): CanvasImageSource {
  return { name } as unknown as CanvasImageSource;
}

const FOREGROUND = fakeImage('foreground');
const ORIGINAL = fakeImage('original');
const OUTLINE = fakeImage('outline');

const IDENTITY: CanvasPlan = { width: 400, height: 300, drawX: 0, drawY: 0, scale: 1 };

function sources(withOutline = false): RenderSources {
  return {
    foreground: FOREGROUND,
    original: ORIGINAL,
    sourceWidth: 400,
    sourceHeight: 300,
    ...(withOutline ? { outline: OUTLINE } : {}),
  };
}

function composition(overrides: Partial<Composition> = {}): Composition {
  return {
    plan: IDENTITY,
    background: { type: 'transparent' },
    subjectBounds: { x: 100, y: 100, width: 50, height: 50 },
    ...overrides,
  };
}

function render(comp: Composition, src: RenderSources = sources()): RecordingContext {
  const ctx = new RecordingContext();
  renderComposition(ctx, src, comp);
  return ctx;
}

const EPS = 1e-6;

/** Asserts that a destination rectangle covers the canvas plus `margin` on every side. */
function expectCovers(
  r: { x: number; y: number; w: number; h: number },
  width: number,
  height: number,
  margin: number,
): void {
  expect(r.x).toBeLessThanOrEqual(-margin + EPS);
  expect(r.y).toBeLessThanOrEqual(-margin + EPS);
  expect(r.x + r.w).toBeGreaterThanOrEqual(width + margin - EPS);
  expect(r.y + r.h).toBeGreaterThanOrEqual(height + margin - EPS);
}

function fullCanvasFill(ctx: RecordingContext, plan: CanvasPlan): Call | undefined {
  return ctx.calls.find(
    (c) =>
      c.op === 'fillRect' &&
      c.args[0] === 0 &&
      c.args[1] === 0 &&
      c.args[2] === plan.width &&
      c.args[3] === plan.height,
  );
}

describe('gradientLine', () => {
  it('runs bottom to top at 0°', () => {
    expect(gradientLine(0, 200, 100)).toEqual({ x0: 100, y0: 100, x1: 100, y1: 0 });
  });

  it('runs left to right at 90°', () => {
    const g = gradientLine(90, 200, 100);
    expect(g.x0).toBeCloseTo(0, 9);
    expect(g.y0).toBeCloseTo(50, 9);
    expect(g.x1).toBeCloseTo(200, 9);
    expect(g.y1).toBeCloseTo(50, 9);
  });

  it('runs top to bottom at 180°', () => {
    const g = gradientLine(180, 200, 100);
    expect(g.x0).toBeCloseTo(100, 9);
    expect(g.y0).toBeCloseTo(0, 9);
    expect(g.x1).toBeCloseTo(100, 9);
    expect(g.y1).toBeCloseTo(100, 9);
  });

  it('reaches the corners at 45° on a non-square canvas (CSS gradient length)', () => {
    const g = gradientLine(45, 200, 100);
    expect(g.x0).toBeCloseTo(25, 9);
    expect(g.y0).toBeCloseTo(125, 9);
    expect(g.x1).toBeCloseTo(175, 9);
    expect(g.y1).toBeCloseTo(-25, 9);
  });
});

describe('renderComposition: frame', () => {
  it('accepts worker and main-thread 2D contexts at the type level', () => {
    const fromWorker = (c: OffscreenCanvasRenderingContext2D): Context2D => c;
    const fromWindow = (c: CanvasRenderingContext2D): Context2D => c;
    expect([typeof fromWorker, typeof fromWindow]).toEqual(['function', 'function']);
  });

  it('resets the transform, clears the canvas and keeps save/restore balanced', () => {
    const ctx = render(composition());
    expect(ctx.ops()).toContain('setTransform');
    expect(ctx.calls.find((c) => c.op === 'clearRect')?.args).toEqual([0, 0, 400, 300]);
    expect(ctx.balanced()).toBe(true);
  });

  it('draws the foreground at the plan placement with high-quality smoothing', () => {
    const plan: CanvasPlan = { width: 500, height: 500, drawX: -20, drawY: 30, scale: 0.5 };
    const ctx = render(composition({ plan }));
    const [draw] = ctx.draws(FOREGROUND);
    expect(draw?.args.slice(1)).toEqual([-20, 30, 200, 150]);
    expect(draw?.state.imageSmoothingEnabled).toBe(true);
    expect(draw?.state.imageSmoothingQuality).toBe('high');
    expect(draw?.state.globalAlpha).toBe(1);
    expect(draw?.state.shadowColor).toBe(DEFAULT_STATE.shadowColor);
  });

  it('restores the context state afterwards', () => {
    const ctx = render(
      composition({
        background: { type: 'blur', amount: 0.05, dim: 0.2 },
        dropShadow: { angleDeg: 90, distance: 0.1, blur: 0.1, opacity: 0.5, color: '#123' },
        groundShadow: { width: 1, height: 0.2, blur: 0.1, opacity: 0.3, offsetY: 0 },
      }),
    );
    expect(ctx.filter).toBe('none');
    expect(ctx.shadowColor).toBe(DEFAULT_STATE.shadowColor);
    expect(ctx.globalAlpha).toBe(1);
    expect(ctx.balanced()).toBe(true);
  });
});

describe('renderComposition: backgrounds', () => {
  it('transparent background draws no fill', () => {
    const ctx = render(composition({ background: { type: 'transparent' } }));
    expect(ctx.ops()).not.toContain('fillRect');
    expect(ctx.draws(FOREGROUND)).toHaveLength(1);
    expect(ctx.draws(ORIGINAL)).toHaveLength(0);
  });

  it('colour background fills the full canvas before the foreground', () => {
    const ctx = render(composition({ background: { type: 'color', color: '#ff0000' } }));
    const fill = fullCanvasFill(ctx, IDENTITY);
    expect(fill?.state.fillStyle).toBe('#ff0000');
    expect(ctx.calls.indexOf(fill as Call)).toBeLessThan(ctx.indexOfDraw(FOREGROUND));
  });

  it('gradient background uses the CSS gradient line and clamped stops', () => {
    const background: Background = {
      type: 'gradient',
      angleDeg: 90,
      stops: [
        { offset: -0.5, color: 'white' },
        { offset: 0.5, color: 'gray' },
        { offset: 2, color: 'black' },
      ],
    };
    const ctx = render(composition({ background }));
    const [gradient] = ctx.gradients;
    expect(gradient?.line[0]).toBeCloseTo(0, 9);
    expect(gradient?.line[2]).toBeCloseTo(400, 9);
    expect(gradient?.stops).toEqual([
      { offset: 0, color: 'white' },
      { offset: 0.5, color: 'gray' },
      { offset: 1, color: 'black' },
    ]);
    const fill = fullCanvasFill(ctx, IDENTITY);
    expect(fill?.state.fillStyle).toBe(gradient);
    expect(ctx.calls.indexOf(fill as Call)).toBeLessThan(ctx.indexOfDraw(FOREGROUND));
  });

  it('image background with cover fills the canvas, centred', () => {
    const image = fakeImage('bg');
    const ctx = render(
      composition({
        background: { type: 'image', image, imageWidth: 100, imageHeight: 100, fit: 'cover' },
      }),
    );
    const [draw] = ctx.draws(image);
    expect(draw?.args.slice(1)).toEqual([0, -50, 400, 400]);
    expect(ctx.indexOfDraw(image)).toBeLessThan(ctx.indexOfDraw(FOREGROUND));
  });

  it('image background with contain fits inside the canvas, centred', () => {
    const image = fakeImage('bg');
    const ctx = render(
      composition({
        background: { type: 'image', image, imageWidth: 100, imageHeight: 100, fit: 'contain' },
      }),
    );
    expect(ctx.draws(image)[0]?.args.slice(1)).toEqual([50, 0, 300, 300]);
  });

  it('rejects an image background with invalid dimensions', () => {
    const image = fakeImage('bg');
    expect(() =>
      render(
        composition({
          background: { type: 'image', image, imageWidth: 0, imageHeight: 10, fit: 'cover' },
        }),
      ),
    ).toThrow(RangeError);
  });

  it('rejects an unknown background type and still restores the context', () => {
    const ctx = new RecordingContext();
    const background = { type: 'video' } as unknown as Background;
    expect(() => renderComposition(ctx, sources(), composition({ background }))).toThrow(TypeError);
    expect(ctx.balanced()).toBe(true);
  });

  it('blur background draws the original with a blur filter, overscanned, then dims', () => {
    const ctx = render(composition({ background: { type: 'blur', amount: 0.05, dim: 0.3 } }));
    const [draw] = ctx.draws(ORIGINAL);
    expect(draw?.state.filter).toBe('blur(20px)');
    const [, x, y, w, h] = draw?.args as [unknown, number, number, number, number];
    // Overscan by twice the blur radius so the soft edge falls outside the canvas.
    expectCovers({ x, y, w, h }, 400, 300, 40);
    expect(x + w / 2).toBeCloseTo(200, 6);
    expect(y + h / 2).toBeCloseTo(150, 6);
    const dim = fullCanvasFill(ctx, IDENTITY);
    expect(dim?.state.fillStyle).toBe('rgba(0, 0, 0, 0.3)');
    expect(dim?.state.filter).toBe('none');
    expect(ctx.calls.indexOf(dim as Call)).toBeGreaterThan(ctx.indexOfDraw(ORIGINAL));
    expect(ctx.calls.indexOf(dim as Call)).toBeLessThan(ctx.indexOfDraw(FOREGROUND));
  });

  it('blur background covers the canvas even when the plan placement does not', () => {
    const plan: CanvasPlan = { width: 400, height: 400, drawX: 100, drawY: 150, scale: 0.5 };
    const ctx = render(composition({ plan, background: { type: 'blur', amount: 0.01, dim: 0 } }));
    const [, x, y, w, h] = ctx.draws(ORIGINAL)[0]?.args as [
      unknown,
      number,
      number,
      number,
      number,
    ];
    expectCovers({ x, y, w, h }, 400, 400, 8);
    expect(ctx.ops()).not.toContain('fillRect');
  });

  it('blur amount 0 draws the original sharp at the plan placement', () => {
    const ctx = render(composition({ background: { type: 'blur', amount: 0, dim: 0 } }));
    const [draw] = ctx.draws(ORIGINAL);
    expect(draw?.state.filter).toBe('none');
    expect(draw?.args.slice(1)).toEqual([0, 0, 400, 300]);
  });
});

describe('renderComposition: shadows', () => {
  it('ground shadow fills a blurred ellipse under the subject before the foreground', () => {
    const ctx = render(
      composition({
        background: { type: 'color', color: 'white' },
        groundShadow: { width: 1, height: 0.2, blur: 0.1, opacity: 0.4, offsetY: 0 },
      }),
    );
    const ellipse = ctx.calls.find((c) => c.op === 'ellipse');
    expect(ellipse?.args.slice(0, 4)).toEqual([125, 150, 25, 5]);
    const fill = ctx.calls.find((c) => c.op === 'fill');
    expect(fill?.state.filter).toBe('blur(5px)');
    expect(fill?.state.globalAlpha).toBeCloseTo(0.4, 9);
    const bgIndex = ctx.calls.indexOf(fullCanvasFill(ctx, IDENTITY) as Call);
    expect(bgIndex).toBeLessThan(ctx.calls.indexOf(fill as Call));
    expect(ctx.calls.indexOf(fill as Call)).toBeLessThan(ctx.indexOfDraw(FOREGROUND));
  });

  it('skips the ground shadow when it would be invisible', () => {
    const ctx = render(
      composition({ groundShadow: { width: 1, height: 0.2, blur: 0.1, opacity: 0, offsetY: 0 } }),
    );
    expect(ctx.ops()).not.toContain('ellipse');
  });

  it('drop shadow paints only the shadow, offset by the expected geometry', () => {
    const ctx = render(
      composition({
        dropShadow: { angleDeg: 90, distance: 0.1, blur: 0.2, opacity: 0.5, color: '#112233' },
      }),
    );
    const draws = ctx.draws(FOREGROUND);
    expect(draws).toHaveLength(2);
    const shadow = draws[0] as Call;
    const [, x, y, w] = shadow.args as [unknown, number, number, number];
    expect(shadow.state.shadowColor).toBe('#112233');
    expect(shadow.state.shadowBlur).toBeCloseTo(10, 9);
    expect(shadow.state.globalAlpha).toBeCloseTo(0.5, 9);
    // The caster itself is drawn fully off-canvas; only its shadow lands on the canvas.
    expect(x + w).toBeLessThanOrEqual(0);
    expect(x + shadow.state.shadowOffsetX).toBeCloseTo(0, 9);
    expect(y + shadow.state.shadowOffsetY).toBeCloseTo(5, 9);
    expect(draws[1]?.state.shadowColor).toBe(DEFAULT_STATE.shadowColor);
  });

  it('falls back to the whole source when subject bounds are null', () => {
    const ctx = render(
      composition({
        subjectBounds: null,
        dropShadow: { angleDeg: 0, distance: 0.1, blur: 0, opacity: 1, color: 'black' },
      }),
    );
    const shadow = ctx.draws(FOREGROUND)[0] as Call;
    const x = shadow.args[1] as number;
    expect(x + shadow.state.shadowOffsetX).toBeCloseTo(40, 9);
  });

  it('casts the drop shadow from the outline when the outline is enabled', () => {
    const ctx = render(
      composition({
        dropShadow: { angleDeg: 90, distance: 0.1, blur: 0.1, opacity: 0.5, color: 'black' },
        outline: { widthPx: 4, color: 'white' },
      }),
      sources(true),
    );
    const casters = ctx.calls.filter(
      (c) => c.op === 'drawImage' && c.state.shadowColor === 'black',
    );
    expect(casters).toHaveLength(1);
    expect(casters[0]?.args[0]).toBe(OUTLINE);
    expect(ctx.draws(FOREGROUND)).toHaveLength(1);
  });
});

describe('renderComposition: outline', () => {
  it('tints the outline on a scratch canvas with source-in and draws it under the foreground', () => {
    const scratches: Array<{
      w: number;
      h: number;
      ctx: RecordingContext;
      canvas: CanvasImageSource;
    }> = [];
    const createScratch = (w: number, h: number): { canvas: CanvasImageSource; ctx: Context2D } => {
      const scratch = { w, h, ctx: new RecordingContext(), canvas: fakeImage(`scratch-${w}x${h}`) };
      scratches.push(scratch);
      return scratch;
    };
    const ctx = new RecordingContext();
    renderComposition(
      ctx,
      sources(true),
      composition({ outline: { widthPx: 5, color: '#ffffff' } }),
      createScratch,
    );

    // Region = subject bounds (100..150) grown by widthPx + 2 = 7 px.
    expect(scratches).toHaveLength(1);
    const scratch = scratches[0] as (typeof scratches)[number];
    expect([scratch.w, scratch.h]).toEqual([64, 64]);
    const sDraw = scratch.ctx.draws(OUTLINE)[0];
    expect(sDraw?.args.slice(1)).toEqual([-93, -93, 400, 300]);
    const tint = scratch.ctx.calls.find((c) => c.op === 'fillRect');
    expect(tint?.state.globalCompositeOperation).toBe('source-in');
    expect(tint?.state.fillStyle).toBe('#ffffff');
    expect(tint?.args).toEqual([0, 0, 64, 64]);
    expect(scratch.ctx.calls.indexOf(sDraw as Call)).toBeLessThan(
      scratch.ctx.calls.indexOf(tint as Call),
    );
    expect(scratch.ctx.balanced()).toBe(true);

    const outlineDraw = ctx.draws(scratch.canvas)[0];
    expect(outlineDraw?.args.slice(1)).toEqual([93, 93]);
    expect(ctx.indexOfDraw(scratch.canvas)).toBeLessThan(ctx.indexOfDraw(FOREGROUND));
    expect(ctx.balanced()).toBe(true);
  });

  it('tints via a shadow-only draw when no scratch factory is given', () => {
    const ctx = render(composition({ outline: { widthPx: 5, color: '#00ff00' } }), sources(true));
    const [draw] = ctx.draws(OUTLINE);
    const [, x, y, w] = draw?.args as [unknown, number, number, number];
    expect(draw?.state.shadowColor).toBe('#00ff00');
    expect(draw?.state.shadowBlur).toBe(0);
    expect(x + w).toBeLessThanOrEqual(0);
    expect(x + (draw?.state.shadowOffsetX ?? 0)).toBe(0);
    expect(y + (draw?.state.shadowOffsetY ?? 0)).toBe(0);
    expect(ctx.indexOfDraw(OUTLINE)).toBeLessThan(ctx.indexOfDraw(FOREGROUND));
  });

  it('skips the outline when the mask source is missing or the width is not positive', () => {
    expect(
      render(composition({ outline: { widthPx: 5, color: 'white' } })).draws(OUTLINE),
    ).toHaveLength(0);
    expect(
      render(composition({ outline: { widthPx: 0, color: 'white' } }), sources(true)).draws(
        OUTLINE,
      ),
    ).toHaveLength(0);
  });
});

describe('renderComposition: layer order', () => {
  it('paints background, ground shadow, drop shadow, outline, foreground', () => {
    const ctx = render(
      composition({
        background: { type: 'color', color: 'white' },
        groundShadow: { width: 1, height: 0.2, blur: 0.1, opacity: 0.4, offsetY: 0 },
        dropShadow: { angleDeg: 90, distance: 0.1, blur: 0.1, opacity: 0.5, color: 'black' },
        outline: { widthPx: 3, color: 'red' },
      }),
      sources(true),
    );
    const background = ctx.calls.indexOf(fullCanvasFill(ctx, IDENTITY) as Call);
    const ground = ctx.calls.findIndex((c) => c.op === 'fill');
    const drop = ctx.calls.findIndex(
      (c) => c.op === 'drawImage' && c.state.shadowColor === 'black',
    );
    const outline = ctx.calls.findIndex(
      (c) => c.op === 'drawImage' && c.state.shadowColor === 'red',
    );
    const foreground = ctx.indexOfDraw(FOREGROUND);
    expect(background).toBeGreaterThanOrEqual(0);
    expect([background, ground, drop, outline, foreground]).toEqual(
      [background, ground, drop, outline, foreground].slice().sort((a, b) => a - b),
    );
    expect(new Set([background, ground, drop, outline, foreground]).size).toBe(5);
    expect(ctx.balanced()).toBe(true);
  });
});
