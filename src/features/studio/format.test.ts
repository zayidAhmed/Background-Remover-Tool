import { describe, expect, it } from 'vitest';
import { formatBytes, formatDimensions, formatPercent, formatSeconds, statusLabel } from './format';

describe('formatBytes', () => {
  it('picks a readable unit', () => {
    expect(formatBytes(0)).toBe('0 MB');
    expect(formatBytes(2048)).toBe('2 KB');
    expect(formatBytes(114_834_127)).toBe('110 MB');
    expect(formatBytes(3 * 1024 ** 3)).toBe('3.0 GB');
  });
});

describe('formatSeconds', () => {
  it('rounds and handles unknown values', () => {
    expect(formatSeconds(3.64)).toBe('~3.6 s');
    expect(formatSeconds(21.2)).toBe('~21 s');
    expect(formatSeconds(undefined)).toBe('—');
  });
});

describe('misc formatters', () => {
  it('formats percents and dimensions', () => {
    expect(formatPercent(0.456)).toBe('46%');
    expect(formatDimensions(4032, 3024)).toMatch(/4.?032 × 3.?024/);
  });
});

describe('statusLabel', () => {
  it('describes download progress with sizes', () => {
    expect(
      statusLabel(
        'downloading',
        { stage: 'download', loaded: 50 * 1024 ** 2, total: 100 * 1024 ** 2 },
        'Fast',
      ),
    ).toBe('Downloading the Fast model · 50 MB of 100 MB');
  });

  it('falls back when sizes are unknown', () => {
    expect(statusLabel('downloading', null)).toBe('Downloading the AI model…');
  });

  it('includes segment detail and returns null when idle', () => {
    expect(statusLabel('segmenting', { stage: 'inference', detail: 'HD edges 2 of 6' })).toBe(
      'Finding the subject · HD edges 2 of 6',
    );
    expect(statusLabel('ready', null)).toBeNull();
    expect(statusLabel('idle', null)).toBeNull();
  });
});
