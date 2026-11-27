/**
 * Model metadata: the pinned BiRefNet ONNX files, validated at load time from
 * manifest.json so a malformed entry fails loudly instead of at download time.
 */
import type { Backend, TierId } from '../types';
import rawManifest from './manifest.json';

/** One downloadable model tier, pinned to an exact file revision and digest. */
export interface ModelSpec {
  readonly id: TierId;
  readonly label: string;
  readonly description: string;
  /** Hugging Face repository, "owner/name". */
  readonly repo: string;
  /** Pinned Hugging Face revision (commit hash). */
  readonly revision: string;
  /** Path of the ONNX file inside the repository. */
  readonly file: string;
  /** File name on the self-hosted mirror. */
  readonly mirrorFile: string;
  /** Exact byte size of the file. */
  readonly size: number;
  /** Lower-case hex SHA-256 of the file. */
  readonly sha256: string;
  /** Square input resolution the model expects. */
  readonly resolution: number;
  /** Execution providers this model may run on. */
  readonly backends: readonly Backend[];
}

/** Parsed and validated manifest.json. */
export interface ModelManifest {
  readonly schemaVersion: number;
  /** Base URL of the self-hosted mirror; always ends with "/". */
  readonly mirrorBase: string;
  readonly models: readonly ModelSpec[];
}

/** Options for {@link modelSources}. */
export interface ModelSourceOptions {
  /** Mirror base URL (absolute or root-relative); must end with "/". */
  readonly mirrorBase?: string;
  /** List the mirror before Hugging Face. */
  readonly preferMirror?: boolean;
}

/** Thrown when manifest data is malformed. */
export class ManifestError extends Error {
  override readonly name = 'ManifestError';
}

/** Manifest schema version this code understands. */
export const MANIFEST_SCHEMA_VERSION = 1;

const TIER_IDS: readonly TierId[] = ['fast', 'pro', 'compatible', 'compatible-fp32'];
const BACKENDS: readonly Backend[] = ['webgpu', 'wasm'];
const HF_BASE = 'https://huggingface.co';

const NAME_SEGMENT = /^[A-Za-z0-9][\w.-]*$/;
const SHA256_HEX = /^[0-9a-f]{64}$/i;

type RawRecord = Readonly<Record<string, unknown>>;

function isRecord(value: unknown): value is RawRecord {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function fail(path: string, problem: string): never {
  throw new ManifestError(`Invalid manifest: ${path} ${problem}`);
}

function readString(entry: RawRecord, key: string, path: string): string {
  const value = entry[key];
  if (typeof value !== 'string' || value.trim() === '')
    fail(`${path}.${key}`, 'must be a non-empty string');
  return value;
}

function readPositiveInt(entry: RawRecord, key: string, path: string): number {
  const value = entry[key];
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value <= 0) {
    fail(`${path}.${key}`, 'must be a positive integer');
  }
  return value;
}

/** A URL path made of safe segments: no empty, "." or ".." parts, no leading slash. */
function readPath(entry: RawRecord, key: string, path: string, maxSegments: number): string {
  const value = readString(entry, key, path);
  const segments = value.split('/');
  if (segments.length > maxSegments || !segments.every((s) => NAME_SEGMENT.test(s))) {
    fail(`${path}.${key}`, `has an unsafe or malformed path "${value}"`);
  }
  return value;
}

function readRepo(entry: RawRecord, path: string): string {
  const value = readPath(entry, 'repo', path, 2);
  if (!value.includes('/')) fail(`${path}.repo`, 'must be "owner/name"');
  return value;
}

function readTierId(entry: RawRecord, path: string): TierId {
  const value = entry.id;
  const id = TIER_IDS.find((tier) => tier === value);
  if (id === undefined) fail(`${path}.id`, `must be one of ${TIER_IDS.join(', ')}`);
  return id;
}

function readBackends(entry: RawRecord, path: string): readonly Backend[] {
  const value = entry.backends;
  if (!Array.isArray(value) || value.length === 0)
    fail(`${path}.backends`, 'must be a non-empty array');
  const backends = value.map((item: unknown) => {
    const backend = BACKENDS.find((b) => b === item);
    if (backend === undefined)
      fail(`${path}.backends`, `contains unknown backend ${JSON.stringify(item)}`);
    return backend;
  });
  if (new Set(backends).size !== backends.length) fail(`${path}.backends`, 'contains duplicates');
  return Object.freeze(backends);
}

function readSha256(entry: RawRecord, path: string): string {
  const value = readString(entry, 'sha256', path);
  if (!SHA256_HEX.test(value)) fail(`${path}.sha256`, 'must be 64 hex characters');
  return value.toLowerCase();
}

/**
 * Validates one raw manifest entry and returns a new, frozen {@link ModelSpec}.
 * Unknown extra fields are dropped.
 * @param raw - Untrusted entry, e.g. `JSON.parse(...).models[i]`.
 * @param index - Position in the models array, used in error messages.
 * @throws {ManifestError} When any field is missing or malformed.
 */
export function validateModelSpec(raw: unknown, index = 0): ModelSpec {
  const path = `models[${index}]`;
  if (!isRecord(raw)) fail(path, 'must be an object');
  return Object.freeze({
    id: readTierId(raw, path),
    label: readString(raw, 'label', path),
    description: readString(raw, 'description', path),
    repo: readRepo(raw, path),
    revision: readPath(raw, 'revision', path, 1),
    file: readPath(raw, 'file', path, Number.POSITIVE_INFINITY),
    mirrorFile: readPath(raw, 'mirrorFile', path, 1),
    size: readPositiveInt(raw, 'size', path),
    sha256: readSha256(raw, path),
    resolution: readPositiveInt(raw, 'resolution', path),
    backends: readBackends(raw, path),
  });
}

function readMirrorBase(value: unknown, path: string): string {
  if (typeof value !== 'string' || !value.endsWith('/'))
    fail(path, 'must be a string ending with "/"');
  return value;
}

/**
 * Validates a whole manifest document: schema version, mirror base, every entry,
 * unique ids, and that every {@link TierId} is present.
 * @throws {ManifestError} When the document is malformed.
 */
export function parseManifest(raw: unknown): ModelManifest {
  if (!isRecord(raw)) fail('document', 'must be an object');
  if (raw.schemaVersion !== MANIFEST_SCHEMA_VERSION) {
    fail('schemaVersion', `must be ${MANIFEST_SCHEMA_VERSION}`);
  }
  const mirrorBase = readMirrorBase(raw.mirrorBase, 'mirrorBase');
  if (!Array.isArray(raw.models)) fail('models', 'must be an array');

  const models = raw.models.map((entry: unknown, i: number) => validateModelSpec(entry, i));
  const seen = new Set<TierId>();
  for (const model of models) {
    if (seen.has(model.id)) fail('models', `contains duplicate id "${model.id}"`);
    seen.add(model.id);
  }
  const missing = TIER_IDS.filter((id) => !seen.has(id));
  if (missing.length > 0) fail('models', `is missing tier(s): ${missing.join(', ')}`);

  return Object.freeze({
    schemaVersion: MANIFEST_SCHEMA_VERSION,
    mirrorBase,
    models: Object.freeze(models),
  });
}

const MANIFEST: ModelManifest = parseManifest(rawManifest);

/** All model tiers, in manifest order. Deeply frozen. */
export const MODELS: readonly ModelSpec[] = MANIFEST.models;

/** OPFS cache key for a model's bytes: its mirror file name without the extension. */
export function storeKey(model: ModelSpec): string {
  return model.mirrorFile.replace(/\.onnx$/i, '');
}

/** Mirror base URL from manifest.json (e.g. "/models/"). */
export const DEFAULT_MIRROR_BASE: string = MANIFEST.mirrorBase;

/**
 * Looks up a model tier.
 * @throws {RangeError} When no model has the given id.
 */
export function getModel(id: TierId): ModelSpec {
  const model = MODELS.find((m) => m.id === id);
  if (!model) throw new RangeError(`Unknown model id "${String(id)}"`);
  return model;
}

/**
 * Ordered download URLs for a model: the pinned Hugging Face URL
 * `https://huggingface.co/{repo}/resolve/{revision}/{file}` and the mirror URL
 * `${mirrorBase}${mirrorFile}`. `preferMirror` puts the mirror first.
 * @throws {RangeError} When `mirrorBase` does not end with "/".
 */
export function modelSources(model: ModelSpec, options: ModelSourceOptions = {}): string[] {
  const mirrorBase = options.mirrorBase ?? DEFAULT_MIRROR_BASE;
  if (!mirrorBase.endsWith('/'))
    throw new RangeError(`mirrorBase must end with "/": ${mirrorBase}`);
  const huggingFace = `${HF_BASE}/${model.repo}/resolve/${model.revision}/${model.file}`;
  const mirror = `${mirrorBase}${model.mirrorFile}`;
  return options.preferMirror ? [mirror, huggingFace] : [huggingFace, mirror];
}
