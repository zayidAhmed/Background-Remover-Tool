import { describe, expect, it } from 'vitest';
import rawManifest from './manifest.json';
import type { TierId } from '../types';
import {
  DEFAULT_MIRROR_BASE,
  MODELS,
  ManifestError,
  getModel,
  modelSources,
  parseManifest,
  validateModelSpec,
} from './manifest';

type RawManifest = typeof rawManifest;
type RawModel = RawManifest['models'][number];

function cloneManifest(): RawManifest {
  return structuredClone(rawManifest);
}

function validEntry(): RawModel {
  return structuredClone(rawManifest.models[0] as RawModel);
}

function withField(field: string, value: unknown): Record<string, unknown> {
  return { ...validEntry(), [field]: value };
}

describe('MODELS', () => {
  it('contains the four tiers in manifest order', () => {
    expect(MODELS.map((m) => m.id)).toEqual(['fast', 'pro', 'compatible', 'compatible-fp32']);
  });

  it('exposes the pinned metadata from manifest.json', () => {
    const pro = MODELS[1];
    expect(pro).toMatchObject({
      id: 'pro',
      repo: 'wonfy/BiRefNet-ONNX-webgpu',
      revision: '041c6b25157431ac09634955246726ea2614fd0f',
      file: 'onnx/model_fp16.onnx',
      size: 520175713,
      resolution: 1024,
      backends: ['webgpu'],
    });
  });

  it('is deeply frozen so shared metadata cannot be mutated', () => {
    expect(Object.isFrozen(MODELS)).toBe(true);
    for (const model of MODELS) {
      expect(Object.isFrozen(model)).toBe(true);
      expect(Object.isFrozen(model.backends)).toBe(true);
    }
  });

  it('defaults the mirror base to the manifest value', () => {
    expect(DEFAULT_MIRROR_BASE).toBe('/models/');
  });
});

describe('getModel', () => {
  it.each(['fast', 'pro', 'compatible', 'compatible-fp32'] as const)(
    'returns the %s spec',
    (id) => {
      expect(getModel(id).id).toBe(id);
    },
  );

  it('throws on an unknown id', () => {
    expect(() => getModel('turbo' as TierId)).toThrow(/unknown model/i);
  });
});

describe('modelSources', () => {
  const fast = getModel('fast');
  const hfUrl =
    'https://huggingface.co/jiabins0303/birefnet-lite-1024-webgpu/resolve/' +
    '1ad01cef0f4101a285c5a3e0bd7f15597d93403f/onnx/model_fp16.onnx';

  it('lists the pinned Hugging Face URL first, then the default mirror', () => {
    expect(modelSources(fast)).toEqual([hfUrl, '/models/birefnet-lite-1024-fp16-40598960.onnx']);
  });

  it('puts the mirror first when preferMirror is set', () => {
    expect(modelSources(fast, { preferMirror: true })).toEqual([
      '/models/birefnet-lite-1024-fp16-40598960.onnx',
      hfUrl,
    ]);
  });

  it('uses a custom mirror base', () => {
    const sources = modelSources(fast, { mirrorBase: 'https://cdn.example.com/m/' });
    expect(sources[1]).toBe('https://cdn.example.com/m/birefnet-lite-1024-fp16-40598960.onnx');
  });

  it('rejects a mirror base without a trailing slash', () => {
    expect(() => modelSources(fast, { mirrorBase: '/models' })).toThrow(/must end with "\/"/);
  });

  it('returns a fresh array on every call', () => {
    const first = modelSources(fast);
    first.pop();
    expect(modelSources(fast)).toHaveLength(2);
  });
});

describe('validateModelSpec', () => {
  it('accepts a well-formed entry and returns a frozen copy', () => {
    const entry = validEntry();
    const spec = validateModelSpec(entry);
    expect(spec).toEqual(entry);
    expect(spec).not.toBe(entry);
    expect(Object.isFrozen(spec)).toBe(true);
  });

  it('ignores unknown extra fields', () => {
    const spec = validateModelSpec({ ...validEntry(), notes: 'extra' });
    expect(spec).not.toHaveProperty('notes');
  });

  it.each([null, 42, 'model', []])('rejects a non-object entry (%j)', (entry) => {
    expect(() => validateModelSpec(entry)).toThrow(ManifestError);
  });

  it.each([
    ['id', 'turbo'],
    ['id', undefined],
    ['label', ''],
    ['label', 7],
    ['description', null],
    ['repo', 'no-slash'],
    ['repo', '../escape/repo'],
    ['revision', ''],
    ['revision', 'main/../x'],
    ['file', '../secret.onnx'],
    ['file', '/absolute.onnx'],
    ['file', 'onnx//double.onnx'],
    ['mirrorFile', 'nested/file.onnx'],
    ['mirrorFile', '..'],
    ['size', -1],
    ['size', 1.5],
    ['size', '100'],
    ['sha256', 'abc123'],
    ['sha256', 'Z'.repeat(64)],
    ['resolution', 0],
    ['resolution', 512.5],
    ['backends', []],
    ['backends', ['cuda']],
    ['backends', 'webgpu'],
    ['backends', ['wasm', 'wasm']],
  ])('rejects an invalid %s (%j)', (field, value) => {
    expect(() => validateModelSpec(withField(field, value), 3)).toThrow(ManifestError);
    expect(() => validateModelSpec(withField(field, value), 3)).toThrow(/models\[3\]/);
  });

  it('accepts an upper-case sha256 by normalising it to lower case', () => {
    const entry = validEntry();
    const spec = validateModelSpec({ ...entry, sha256: entry.sha256.toUpperCase() });
    expect(spec.sha256).toBe(entry.sha256);
  });
});

describe('parseManifest', () => {
  it('parses the bundled manifest', () => {
    const manifest = parseManifest(cloneManifest());
    expect(manifest.mirrorBase).toBe('/models/');
    expect(manifest.models).toHaveLength(4);
  });

  it.each([null, 'manifest', []])('rejects a non-object manifest (%j)', (raw) => {
    expect(() => parseManifest(raw)).toThrow(ManifestError);
  });

  it('rejects an unsupported schema version', () => {
    expect(() => parseManifest({ ...cloneManifest(), schemaVersion: 2 })).toThrow(/schemaVersion/);
  });

  it('rejects a mirror base without a trailing slash', () => {
    expect(() => parseManifest({ ...cloneManifest(), mirrorBase: '/models' })).toThrow(
      /mirrorBase/,
    );
  });

  it('rejects a missing models array', () => {
    expect(() => parseManifest({ ...cloneManifest(), models: {} })).toThrow(/models/);
  });

  it('rejects duplicate ids', () => {
    const manifest = cloneManifest();
    const models = [...manifest.models, manifest.models[0]];
    expect(() => parseManifest({ ...manifest, models })).toThrow(/duplicate/i);
  });

  it('rejects a manifest that omits a tier', () => {
    const manifest = cloneManifest();
    const models = manifest.models.filter((m) => m.id !== 'pro');
    expect(() => parseManifest({ ...manifest, models })).toThrow(/pro/);
  });

  it('reports the index of the malformed entry', () => {
    const manifest = cloneManifest();
    const models = manifest.models.map((m, i) => (i === 2 ? { ...m, size: 0 } : m));
    expect(() => parseManifest({ ...manifest, models })).toThrow(/models\[2\]\.size/);
  });
});
