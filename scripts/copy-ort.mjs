#!/usr/bin/env node
/**
 * Copies the ONNX Runtime Web WASM/MJS runtime files into public/ort/ so the
 * app self-hosts them (no CDN dependency, works with COEP require-corp).
 */
import { copyFileSync, existsSync, mkdirSync, readdirSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const SRC = join(ROOT, 'node_modules', 'onnxruntime-web', 'dist');
const OUT = join(ROOT, 'public', 'ort');

if (!existsSync(SRC)) {
  console.error('onnxruntime-web is not installed. Run `npm install` first.');
  process.exit(1);
}

mkdirSync(OUT, { recursive: true });
const files = readdirSync(SRC).filter((f) => /^ort-wasm.*\.(wasm|mjs)$/.test(f));
for (const file of files) copyFileSync(join(SRC, file), join(OUT, file));
console.log(`Copied ${files.length} ONNX Runtime files to public/ort/`);
