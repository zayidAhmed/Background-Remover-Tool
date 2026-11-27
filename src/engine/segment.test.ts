import { describe, expect, it, vi } from 'vitest';
import { cropRgba, segmentImage, type MatteModel } from './segment';
import { createRgba } from './types';

function fakeModel(resolution: number, logit = 0): MatteModel & { run: ReturnType<typeof vi.fn> } {
  return {
    resolution,
    run: vi.fn(async (input: Float32Array) => {
      expect(input.length).toBe(3 * resolution * resolution);
      return new Float32Array(resolution * resolution).fill(logit);
    }),
  };
}

function gradientImage(width: number, height: number) {
  const image = createRgba(width, height);
  for (let i = 0; i < width * height; i++) {
    image.data[i * 4] = i % 256;
    image.data[i * 4 + 1] = (i * 3) % 256;
    image.data[i * 4 + 2] = (i * 7) % 256;
    image.data[i * 4 + 3] = 255;
  }
  return image;
}

describe('cropRgba', () => {
  it('copies the requested square region', () => {
    const image = gradientImage(6, 5);
    const crop = cropRgba(image, { x: 2, y: 1, size: 3 });
    expect(crop.width).toBe(3);
    for (let y = 0; y < 3; y++) {
      for (let x = 0; x < 3; x++) {
        const src = ((1 + y) * 6 + 2 + x) * 4;
        const dst = (y * 3 + x) * 4;
        expect(Array.from(crop.data.slice(dst, dst + 4))).toEqual(
          Array.from(image.data.slice(src, src + 4)),
        );
      }
    }
  });
});

describe('segmentImage', () => {
  it('returns the model-resolution matte when HD edges are off', async () => {
    const model = fakeModel(8, 20);
    const onPass = vi.fn();
    const result = await segmentImage(gradientImage(40, 30), model, { hdEdges: false, onPass });
    expect(result.tiles).toBe(0);
    expect(result.matte.width).toBe(8);
    expect(result.matte.data[0]).toBeCloseTo(1, 5);
    expect(model.run).toHaveBeenCalledTimes(1);
    expect(onPass).toHaveBeenCalledWith(1, 1);
  });

  it('skips tiles for small images even when HD edges are on', async () => {
    const model = fakeModel(8, 0);
    const result = await segmentImage(gradientImage(10, 9), model, { hdEdges: true });
    expect(result.tiles).toBe(0);
    expect(model.run).toHaveBeenCalledTimes(1);
  });

  it('runs extra passes on uncertain tiles and returns a full-resolution matte', async () => {
    const model = fakeModel(8, 0); // sigmoid(0) = 0.5 everywhere: fully uncertain
    const onPass = vi.fn();
    const result = await segmentImage(gradientImage(64, 48), model, {
      hdEdges: true,
      maxTiles: 3,
      onPass,
    });
    expect(result.tiles).toBeGreaterThan(0);
    expect(result.tiles).toBeLessThanOrEqual(3);
    expect(result.matte.width).toBe(64);
    expect(result.matte.height).toBe(48);
    expect(model.run).toHaveBeenCalledTimes(result.tiles + 1);
    expect(onPass).toHaveBeenLastCalledWith(result.tiles + 1, result.tiles + 1);
  });

  it('stops with an AbortError when cancelled', async () => {
    const controller = new AbortController();
    const model = fakeModel(8, 0);
    model.run.mockImplementationOnce(async () => {
      controller.abort();
      return new Float32Array(64);
    });
    await expect(
      segmentImage(gradientImage(64, 48), model, { hdEdges: true, signal: controller.signal }),
    ).rejects.toMatchObject({ name: 'AbortError' });
  });
});
