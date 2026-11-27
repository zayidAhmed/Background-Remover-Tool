#!/usr/bin/env node
/**
 * Downloads the pinned BiRefNet ONNX models listed in src/engine/models/manifest.json
 * into deploy/models/, verifying size and SHA-256. Upload that folder to
 * public_html/models/ on your host to act as the backup mirror.
 *
 * Usage: npm run models:fetch            (all models)
 *        npm run models:fetch -- fast pro (only the listed ids)
 */
import { createHash } from 'node:crypto';
import { createWriteStream, existsSync, mkdirSync, statSync, createReadStream, renameSync, rmSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const MANIFEST_PATH = join(ROOT, 'src', 'engine', 'models', 'manifest.json');
const OUT_DIR = join(ROOT, 'deploy', 'models');

const manifest = JSON.parse(await readFile(MANIFEST_PATH, 'utf8'));
const wanted = process.argv.slice(2);
const models = manifest.models.filter((m) => wanted.length === 0 || wanted.includes(m.id));

if (models.length === 0) {
  console.error(`No models match: ${wanted.join(', ')}`);
  process.exit(1);
}

mkdirSync(OUT_DIR, { recursive: true });

function hfUrl(model) {
  return `https://huggingface.co/${model.repo}/resolve/${model.revision}/${model.file}`;
}

async function sha256OfFile(path) {
  const hash = createHash('sha256');
  await pipeline(createReadStream(path), hash);
  return hash.digest('hex');
}

function formatMB(bytes) {
  return `${(bytes / 1e6).toFixed(1)} MB`;
}

async function download(model) {
  const target = join(OUT_DIR, model.mirrorFile);
  if (existsSync(target) && statSync(target).size === model.size) {
    const digest = await sha256OfFile(target);
    if (digest === model.sha256) {
      console.log(`✓ ${model.id}: already present and verified (${model.mirrorFile})`);
      return;
    }
    console.warn(`! ${model.id}: existing file failed verification, re-downloading`);
  }

  const partial = `${target}.part`;
  const startAt = existsSync(partial) ? statSync(partial).size : 0;
  const headers = startAt > 0 ? { Range: `bytes=${startAt}-` } : {};
  const response = await fetch(hfUrl(model), { headers, redirect: 'follow' });

  if (!response.ok && response.status !== 206) {
    throw new Error(`${model.id}: HTTP ${response.status} from ${hfUrl(model)}`);
  }
  const resuming = response.status === 206 && startAt > 0;
  if (startAt > 0 && !resuming) rmSync(partial, { force: true });

  let received = resuming ? startAt : 0;
  let lastLog = 0;
  const progress = new TransformStream({
    transform(chunk, controller) {
      received += chunk.byteLength;
      const now = performance.now();
      if (now - lastLog > 1000) {
        lastLog = now;
        process.stdout.write(`\r  ${model.id}: ${formatMB(received)} / ${formatMB(model.size)}   `);
      }
      controller.enqueue(chunk);
    },
  });

  console.log(`↓ ${model.id}: ${resuming ? `resuming at ${formatMB(startAt)}` : 'downloading'} ${model.repo}@${model.revision.slice(0, 7)}`);
  await pipeline(
    Readable.fromWeb(response.body.pipeThrough(progress)),
    createWriteStream(partial, { flags: resuming ? 'a' : 'w' }),
  );
  process.stdout.write('\n');

  const size = statSync(partial).size;
  if (size !== model.size) throw new Error(`${model.id}: size ${size} != expected ${model.size}`);
  const digest = await sha256OfFile(partial);
  if (digest !== model.sha256) {
    rmSync(partial, { force: true });
    throw new Error(`${model.id}: SHA-256 mismatch (got ${digest})`);
  }
  renameSync(partial, target);
  console.log(`✓ ${model.id}: verified → deploy/models/${model.mirrorFile}`);
}

let failed = 0;
for (const model of models) {
  try {
    await download(model);
  } catch (error) {
    failed += 1;
    console.error(`✗ ${error.message}`);
  }
}
process.exit(failed > 0 ? 1 : 0);
