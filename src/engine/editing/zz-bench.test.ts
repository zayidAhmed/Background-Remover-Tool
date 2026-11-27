import { it } from 'vitest';
import { rasterizeStrokeInto } from './brush';
import type { BrushStroke } from './brush';
import { createMatte, createRgba } from '../types';
it('bench', () => {
  const points = Array.from({ length: 5000 }, (_, i) => ({
    x: 0.05 + (0.9 * i) / 4999,
    y: 0.1 + (0.8 * i) / 4999 + 0.05 * Math.sin(i / 200),
  }));
  const gw = 4000,
    gh = 3000;
  const guide = createRgba(gw, gh);
  for (let i = 0; i < gw * gh; i++) {
    const v = i % gw > gw / 2 ? 255 : 30;
    guide.data.set([v, v, v, 255], i * 4);
  }
  for (const radius of [0.005, 0.02, 0.06]) {
    const stroke: BrushStroke = {
      id: 'b',
      mode: 'restore',
      points,
      radius,
      hardness: 0.5,
      strength: 1,
      edgeAware: true,
    };
    const l2 = createMatte(gw, gh);
    const t = performance.now();
    rasterizeStrokeInto(l2, stroke, guide);
    process.stderr.write(
      `edge-aware 4000x3000 r=${radius * 4000}px: ${(performance.now() - t).toFixed(0)} ms\n`,
    );
  }
}, 300000);
