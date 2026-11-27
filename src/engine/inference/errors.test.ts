import { describe, expect, it } from 'vitest';
import { classifyInferenceError, describeFailure, type InferenceFailure } from './errors';

describe('classifyInferenceError', () => {
  const cases: ReadonlyArray<readonly [string, InferenceFailure]> = [
    ['no available backend found. ERR: [webgpu] backend not found.', 'backend-unavailable'],
    ['No available backend found', 'backend-unavailable'],
    ['std::bad_alloc', 'out-of-memory'],
    ['Out of memory', 'out-of-memory'],
    ['RuntimeError: memory access out of bounds', 'out-of-memory'],
    ['Array buffer allocation failed', 'out-of-memory'],
    ['RangeError: WebAssembly.Memory.grow(): Maximum memory size exceeded', 'out-of-memory'],
    ['Device lost', 'device-lost'],
    ['GPUDevice was lost: unknown', 'device-lost'],
    ['The device is lost.', 'device-lost'],
    ['Load model from blob failed:Protobuf parsing failed.', 'model-corrupt'],
    ['protobuf parsing failed', 'model-corrupt'],
    ['Failed to load model because protobuf parsing failed.', 'model-corrupt'],
    ['Could not find an implementation for GatherND(13) node with name ...', 'unsupported-op'],
    ['Conv: not implemented for float16', 'unsupported-op'],
    ['Unsupported data type: 16', 'unsupported-op'],
    ['Something odd happened', 'unknown'],
    ['', 'unknown'],
  ];

  it.each(cases)('classifies %j as %s', (message, expected) => {
    expect(classifyInferenceError(new Error(message))).toBe(expected);
  });

  it('accepts plain strings', () => {
    expect(classifyInferenceError('std::bad_alloc')).toBe('out-of-memory');
  });

  it('accepts error-like objects with a message', () => {
    expect(classifyInferenceError({ message: 'Device lost' })).toBe('device-lost');
  });

  it('uses the error name so RangeErrors about memory count as out-of-memory', () => {
    const error = new RangeError('could not allocate memory for the tensor');
    expect(classifyInferenceError(error)).toBe('out-of-memory');
  });

  it('does not treat unrelated RangeErrors as out-of-memory', () => {
    expect(classifyInferenceError(new RangeError('Invalid image dimensions 0×0'))).toBe('unknown');
  });

  it('follows the cause chain', () => {
    const inner = new Error('GPUDevice was lost');
    const outer = new Error('Session run failed', { cause: inner });
    expect(classifyInferenceError(outer)).toBe('device-lost');
  });

  it('survives cyclic causes', () => {
    const error = new Error('first') as Error & { cause?: unknown };
    error.cause = error;
    expect(classifyInferenceError(error)).toBe('unknown');
  });

  it('prefers backend-unavailable when a backend error wraps other messages', () => {
    const message = 'no available backend found. ERR: [wasm] RangeError: Out of memory';
    expect(classifyInferenceError(new Error(message))).toBe('backend-unavailable');
  });

  it('returns unknown for values without a message', () => {
    expect(classifyInferenceError(undefined)).toBe('unknown');
    expect(classifyInferenceError(null)).toBe('unknown');
    expect(classifyInferenceError(12345)).toBe('unknown');
    expect(classifyInferenceError({ code: 3 })).toBe('unknown');
  });

  it('does not throw when stringification throws', () => {
    const hostile = {
      get message(): string {
        throw new Error('boom');
      },
    };
    expect(classifyInferenceError(hostile)).toBe('unknown');
  });
});

describe('describeFailure', () => {
  const failures: InferenceFailure[] = [
    'device-lost',
    'out-of-memory',
    'backend-unavailable',
    'model-corrupt',
    'unsupported-op',
    'unknown',
  ];

  it.each(failures)('returns a short sentence for %s', (failure) => {
    const message = describeFailure(failure);
    expect(message.length).toBeGreaterThan(10);
    expect(message.length).toBeLessThan(160);
    expect(message.endsWith('.')).toBe(true);
  });

  it('returns distinct messages for every failure', () => {
    const messages = new Set(failures.map(describeFailure));
    expect(messages.size).toBe(failures.length);
  });
});
