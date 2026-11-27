/**
 * Classification of ONNX Runtime / WebGPU failures into a small set of categories the UI
 * can act on (retry, fall back to a lighter tier, re-download the model, ...).
 */

/** Broad cause of an inference failure. */
export type InferenceFailure =
  | 'device-lost'
  | 'out-of-memory'
  | 'backend-unavailable'
  | 'model-corrupt'
  | 'unsupported-op'
  | 'unknown';

/** Maximum depth followed along `error.cause` chains. */
const MAX_CAUSE_DEPTH = 4;

/** Ordered rules: the first matching category wins. */
const RULES: ReadonlyArray<readonly [Exclude<InferenceFailure, 'unknown'>, readonly RegExp[]]> = [
  ['backend-unavailable', [/no available backend found/i]],
  ['device-lost', [/device lost/i, /GPUDevice was lost/i, /device (?:is|was|has been) lost/i]],
  [
    'out-of-memory',
    [
      /std::bad_alloc/i,
      /out of memory/i,
      /memory access out of bounds/i,
      /array buffer allocation failed/i,
      /RangeError:.*memory/i,
      /Maximum memory size exceeded/i,
    ],
  ],
  ['model-corrupt', [/load model.*failed/i, /protobuf parsing failed/i, /failed to load model/i]],
  ['unsupported-op', [/could not find an implementation/i, /not implemented/i, /unsupported/i]],
];

const DESCRIPTIONS: Readonly<Record<InferenceFailure, string>> = {
  'device-lost':
    'The graphics device stopped responding. Try again, or switch to the Compatible model.',
  'out-of-memory': 'Your device ran out of memory. Try a smaller image or the Compatible model.',
  'backend-unavailable':
    "This browser couldn't start the selected engine. Try the Compatible model.",
  'model-corrupt': 'The model file is damaged or incomplete. Clear it and download it again.',
  'unsupported-op':
    "Your device doesn't support an operation this model needs. Try the Compatible model.",
  unknown: 'Something went wrong while processing the image. Please try again.',
};

/** Reads a string property without letting hostile getters throw. */
function readString(value: object, key: 'name' | 'message'): string {
  try {
    const field: unknown = Reflect.get(value, key);
    return typeof field === 'string' ? field : '';
  } catch {
    return '';
  }
}

function readCause(value: object): unknown {
  try {
    return Reflect.get(value, 'cause');
  } catch {
    return undefined;
  }
}

/** Collects "Name: message" texts along the cause chain (cycle-safe, depth-limited). */
function collectMessages(error: unknown): string[] {
  const texts: string[] = [];
  const seen = new Set<unknown>();
  let current = error;
  for (
    let depth = 0;
    depth < MAX_CAUSE_DEPTH && current !== undefined && current !== null;
    depth++
  ) {
    if (seen.has(current)) break;
    seen.add(current);
    if (typeof current === 'string') {
      texts.push(current);
      break;
    }
    if (typeof current !== 'object') break;
    const name = readString(current, 'name');
    const message = readString(current, 'message');
    if (message) texts.push(name ? `${name}: ${message}` : message);
    current = readCause(current);
  }
  return texts;
}

/**
 * Classifies an ORT/WebGPU error by message patterns. Accepts any thrown value (Error,
 * string, error-like object); follows `cause` chains and never throws.
 */
export function classifyInferenceError(error: unknown): InferenceFailure {
  const text = collectMessages(error).join('\n');
  if (!text) return 'unknown';
  for (const [failure, patterns] of RULES) {
    if (patterns.some((pattern) => pattern.test(text))) return failure;
  }
  return 'unknown';
}

/** Short user-facing message for a failure category. */
export function describeFailure(failure: InferenceFailure): string {
  return DESCRIPTIONS[failure];
}
