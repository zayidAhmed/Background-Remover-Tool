/// <reference types="vitest/config" />
import { defineConfig, type Connect, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';
import { createReadStream, existsSync, mkdirSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = dirname(fileURLToPath(import.meta.url));
const MODELS_DIR = resolve(ROOT, 'deploy', 'models');

/** Cross-origin isolation enables SharedArrayBuffer, which multithreaded WASM needs. */
const ISOLATION_HEADERS = {
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
} as const;

const MODEL_NAME_PATTERN = /^[\w.-]+\.onnx$/;
const RANGE_PATTERN = /^bytes=(\d*)-(\d*)$/;

/**
 * Serves deploy/models/*.onnx at /models/ during dev and preview, with HTTP Range
 * support, so the local mirror behaves like the production cPanel mirror.
 */
function serveLocalModels(): Plugin {
  const middleware: Connect.NextHandleFunction = (req, res, next) => {
    if (!req.url?.startsWith('/models/')) return next();
    const name = decodeURIComponent(req.url.slice('/models/'.length).split('?')[0] ?? '');
    const file = join(MODELS_DIR, name);
    if (!MODEL_NAME_PATTERN.test(name) || !existsSync(file)) {
      res.statusCode = 404;
      res.end('Model not found. Run `npm run models:fetch`.');
      return;
    }

    const size = statSync(file).size;
    res.setHeader('Content-Type', 'application/octet-stream');
    res.setHeader('Accept-Ranges', 'bytes');
    res.setHeader('Cross-Origin-Resource-Policy', 'same-origin');
    res.setHeader('Cache-Control', 'no-cache');

    const match = RANGE_PATTERN.exec(req.headers.range ?? '');
    if (!match) {
      res.setHeader('Content-Length', String(size));
      if (req.method === 'HEAD') return void res.end();
      createReadStream(file).pipe(res);
      return;
    }

    const start = match[1] ? Number(match[1]) : Math.max(0, size - Number(match[2]));
    const end = match[1] && match[2] ? Math.min(Number(match[2]), size - 1) : size - 1;
    if (start >= size || start > end) {
      res.statusCode = 416;
      res.setHeader('Content-Range', `bytes */${size}`);
      res.end();
      return;
    }
    res.statusCode = 206;
    res.setHeader('Content-Range', `bytes ${start}-${end}/${size}`);
    res.setHeader('Content-Length', String(end - start + 1));
    if (req.method === 'HEAD') return void res.end();
    createReadStream(file, { start, end }).pipe(res);
  };

  return {
    name: 'imageforge:serve-local-models',
    configureServer: (server) => void server.middlewares.use(middleware),
    configurePreviewServer: (server) => void server.middlewares.use(middleware),
  };
}

const SAMPLE_NAME_PATTERN = /^[a-z0-9-]+\.(webp|png|jpg)$/;
const SAMPLES_DIR = resolve(ROOT, 'public', 'samples');
const MAX_SAMPLE_BYTES = 20 * 1024 * 1024;

/**
 * Dev-server-only endpoint used by dev/make-samples.html to save generated landing-page
 * samples into public/samples/. Not present in preview or production builds.
 */
function devSampleWriter(): Plugin {
  return {
    name: 'imageforge:dev-sample-writer',
    apply: 'serve',
    configureServer(server) {
      server.middlewares.use('/__dev/save-sample', (req, res) => {
        const name = new URL(req.url ?? '', 'http://localhost').searchParams.get('name') ?? '';
        if (req.method !== 'POST' || !SAMPLE_NAME_PATTERN.test(name)) {
          res.statusCode = 400;
          res.end('Bad request');
          return;
        }
        const chunks: Buffer[] = [];
        let size = 0;
        req.on('data', (chunk: Buffer) => {
          size += chunk.length;
          if (size > MAX_SAMPLE_BYTES) req.destroy();
          else chunks.push(chunk);
        });
        req.on('end', () => {
          mkdirSync(SAMPLES_DIR, { recursive: true });
          writeFileSync(join(SAMPLES_DIR, name), Buffer.concat(chunks));
          res.end('saved');
        });
      });
    },
  };
}

const PAGES = ['index', 'privacy', 'terms', 'credits', '404'];

function buildInputs(): Record<string, string> {
  return Object.fromEntries(
    PAGES.map((page) => [page, resolve(ROOT, `${page}.html`)]).filter(([, path]) =>
      existsSync(path as string),
    ),
  );
}

export default defineConfig({
  plugins: [react(), serveLocalModels(), devSampleWriter()],
  server: { headers: ISOLATION_HEADERS },
  preview: { headers: ISOLATION_HEADERS },
  worker: { format: 'es' },
  optimizeDeps: { exclude: ['onnxruntime-web'] },
  build: {
    target: 'es2022',
    sourcemap: true,
    rollupOptions: { input: buildInputs() },
  },
  test: {
    environment: 'node',
    include: ['src/**/*.test.{ts,tsx}'],
    setupFiles: ['src/test/setup.ts'],
    coverage: {
      provider: 'v8',
      include: ['src/engine/**/*.ts'],
      exclude: ['src/engine/**/*.test.ts', 'src/engine/**/worker.ts', 'src/engine/**/types.ts'],
      thresholds: { lines: 80, functions: 80, branches: 75, statements: 80 },
    },
  },
});
