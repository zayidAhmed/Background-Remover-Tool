"""Verify the all-WebGPU BiRefNet-lite patch against the original Fast model.

Runs the original and the patched model on onnxruntime's CPU execution provider for
every ``dev/fixtures/*.jpg`` image (resized to 1024x1024 with PIL bilinear, ImageNet
mean/std, NCHW float32) and compares the sigmoid mattes. It also audits the patched
graph (op histogram, int64 compute tensors, Concat/Split fan-out, storage buffers per
node) and, when the Pro model is present, lists every (op, dtype) signature of the
patched graph that the Pro model (which runs fully on WebGPU) does not contain.

Writes ``tools/model-patch/report.json`` and exits non-zero when any acceptance check
fails. Usage::

    tools/model-patch/.venv/Scripts/python tools/model-patch/verify.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image

from patch_lite import (
    DEFAULT_DST,
    DEFAULT_SRC,
    MAX_FAN,
    MAX_STORAGE_BUFFERS,
    ROOT,
    SOURCE_SHA256,
    GraphAudit,
    audit_graph,
    op_signatures,
)

LOG = logging.getLogger("verify")

DEFAULT_FIXTURES = ROOT / "dev" / "fixtures"
DEFAULT_REFERENCE = ROOT / "deploy" / "models" / "birefnet-full-1024-fp16-f5a69905.onnx"
DEFAULT_REPORT = Path(__file__).resolve().parent / "report.json"

INPUT_SIZE = 1024
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MASK_THRESHOLD = 0.5
MIN_IOU = 0.995
MAX_MEAN_ABS_DIFF = 0.005
HASH_CHUNK_BYTES = 1 << 20


class VerificationError(RuntimeError):
    """Raised when the verification inputs are missing or malformed."""


@dataclass(frozen=True)
class ImageComparison:
    """Per-fixture agreement between the original and patched mattes."""

    image: str
    maxAbsDiff: float
    meanAbsDiff: float
    iou: float
    passed: bool


def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 digest of a file, streamed in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_fixture(path: Path) -> np.ndarray:
    """Load an image as a normalised [1, 3, 1024, 1024] float32 NCHW tensor."""
    with Image.open(path) as image:
        rgb = image.convert("RGB").resize(
            (INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR
        )
        pixels = np.asarray(rgb, dtype=np.float32) / 255.0
    normalised = (pixels - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(normalised.transpose(2, 0, 1)[np.newaxis])


def make_session(path: Path) -> ort.InferenceSession:
    """Create a CPU-EP session with ORT's default (full) graph optimisations."""
    if not path.is_file():
        raise VerificationError(f"model not found: {path}")
    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(
        str(path), options, providers=["CPUExecutionProvider"]
    )


def sigmoid(logits: np.ndarray) -> np.ndarray:
    """Numerically stable logistic function in float64."""
    values = logits.astype(np.float64)
    return np.where(
        values >= 0,
        1.0 / (1.0 + np.exp(-np.abs(values))),
        np.exp(-np.abs(values)) / (1.0 + np.exp(-np.abs(values))),
    )


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two probability maps thresholded at 0.5 (1.0 when both are empty)."""
    mask_a = a >= MASK_THRESHOLD
    mask_b = b >= MASK_THRESHOLD
    union = int(np.count_nonzero(mask_a | mask_b))
    if union == 0:
        return 1.0
    return int(np.count_nonzero(mask_a & mask_b)) / union


def compare_mattes(name: str, original: np.ndarray, patched: np.ndarray) -> ImageComparison:
    """Compare two logit maps after the sigmoid and apply the acceptance thresholds."""
    prob_a = sigmoid(original)
    prob_b = sigmoid(patched)
    diff = np.abs(prob_a - prob_b)
    iou = mask_iou(prob_a, prob_b)
    mean_diff = float(diff.mean())
    return ImageComparison(
        image=name,
        maxAbsDiff=round(float(diff.max()), 6),
        meanAbsDiff=round(mean_diff, 7),
        iou=round(iou, 6),
        passed=iou >= MIN_IOU and mean_diff <= MAX_MEAN_ABS_DIFF,
    )


def run_logits(session: ort.InferenceSession, tensor: np.ndarray) -> np.ndarray:
    """Run one inference and return the single logits output."""
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: tensor})
    if len(outputs) != 1:
        raise VerificationError(f"expected one output, got {len(outputs)}")
    return np.asarray(outputs[0])


def verify_fixtures(original: Path, patched: Path, fixtures: Path) -> list[ImageComparison]:
    """Run both models on every fixture JPEG and compare the mattes."""
    images = sorted(fixtures.glob("*.jpg"))
    if not images:
        raise VerificationError(f"no *.jpg fixtures in {fixtures}")
    session_a = make_session(original)
    session_b = make_session(patched)
    results: list[ImageComparison] = []
    for image_path in images:
        started = time.perf_counter()
        tensor = load_fixture(image_path)
        logits_a = run_logits(session_a, tensor)
        logits_b = run_logits(session_b, tensor)
        if logits_a.shape != logits_b.shape:
            raise VerificationError(
                f"{image_path.name}: output shapes differ {logits_a.shape} vs {logits_b.shape}"
            )
        result = compare_mattes(image_path.name, logits_a, logits_b)
        LOG.info(
            "%-18s iou=%.6f meanAbs=%.7f maxAbs=%.6f %s (%.1fs)",
            result.image, result.iou, result.meanAbsDiff, result.maxAbsDiff,
            "PASS" if result.passed else "FAIL", time.perf_counter() - started,
        )
        results.append(result)
    return results


def reference_gaps(patched: onnx.ModelProto, reference: Path) -> list[str] | None:
    """Return (op, dtype) signatures of ``patched`` missing from the reference model."""
    if not reference.is_file():
        LOG.warning("reference model %s not found; skipping signature check", reference)
        return None
    known = op_signatures(onnx.load(str(reference)))
    return sorted(op_signatures(patched) - known)


def audit_passed(audit: GraphAudit) -> bool:
    """True when the graph satisfies every structural WebGPU post-condition."""
    return (
        not audit.int64_compute_nodes
        and not audit.untyped_tensors
        and audit.max_concat_inputs <= MAX_FAN
        and audit.max_split_outputs <= MAX_FAN
        and audit.max_storage_buffers <= MAX_STORAGE_BUFFERS
    )


def build_report(
    patched: Path,
    audit: GraphAudit,
    results: list[ImageComparison],
    gaps: list[str] | None,
    source_sha: str,
) -> dict[str, object]:
    """Assemble the JSON report written next to this script."""
    images_ok = all(result.passed for result in results)
    return {
        "file": patched.relative_to(ROOT).as_posix(),
        "size": patched.stat().st_size,
        "sha256": sha256_of(patched),
        "nodeCount": audit.node_count,
        "opHistogram": audit.op_histogram,
        "int64ComputeNodes": [asdict(use) for use in audit.int64_compute_nodes],
        "verification": [asdict(result) for result in results],
        "sourceSha256": source_sha,
        "acceptance": {
            "minIou": MIN_IOU,
            "maxMeanAbsDiff": MAX_MEAN_ABS_DIFF,
            "allImagesPassed": images_ok,
            "graphChecksPassed": audit_passed(audit),
            "sourceShaMatches": source_sha == SOURCE_SHA256,
        },
        "graph": {
            "maxConcatInputs": audit.max_concat_inputs,
            "maxSplitOutputs": audit.max_split_outputs,
            "maxStorageBuffersPerNode": audit.max_storage_buffers,
            "untypedTensors": list(audit.untyped_tensors),
            "float32ComputeNodes": list(audit.float32_compute_nodes),
            "signaturesMissingFromPro": gaps,
        },
        "runtime": {"onnxruntime": ort.__version__, "onnx": onnx.__version__},
    }


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--original", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--patched", type=Path, default=DEFAULT_DST)
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    """Run the verification and return the process exit code."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    args = parse_args(argv)
    patched_path = args.patched.resolve()
    if not patched_path.is_file():
        LOG.error("patched model not found: %s (run patch_lite.py first)", patched_path)
        return 1
    source_sha = sha256_of(args.original)
    patched_model = onnx.load(str(patched_path))
    audit = audit_graph(patched_model)
    gaps = reference_gaps(patched_model, args.reference)
    results = verify_fixtures(args.original, patched_path, args.fixtures)
    report = build_report(patched_path, audit, results, gaps, source_sha)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    acceptance = report["acceptance"]
    ok = isinstance(acceptance, dict) and all(
        bool(acceptance[key])
        for key in ("allImagesPassed", "graphChecksPassed", "sourceShaMatches")
    )
    LOG.info("report written to %s: %s", args.report, "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
