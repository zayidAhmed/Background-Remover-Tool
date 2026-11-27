"""Patch BiRefNet-lite 1024 (the Fast tier) so every node can run on ORT-web's WebGPU EP.

The source export emulates 20 deformable convolutions with 80 ``GatherND -> Gather``
rewrites whose index arithmetic (Cast/Slice/Add/Clip/Reshape/Concat/Mul) is int64. The
WebGPU execution provider does not run int64 compute, so onnxruntime-web 1.31 places
780 of those nodes on the CPU. This script follows the recipe of the fully-GPU Pro
export (wonfy/BiRefNet-ONNX-webgpu):

1. Coordinate maths stays in floating point (exact: every coordinate is an integer far
   below 2048), and only the per-axis coordinates are cast to int32 to build the flat
   ``y * W + x`` index fed to ``Gather``.
2. The graph is upcast losslessly to float32, constant-folded with onnxruntime's basic
   (EP-independent) optimisations, Concat/Split nodes wider than 6 are rebuilt as trees,
   variadic Sum becomes an Add chain, and the result is converted back to fp16 weights
   with float32 I/O by onnxconverter-common (``keep_io_types=True``; Resize stays fp32,
   exactly as in the source export).
3. Post-conditions are enforced: no int64 tensor flows between compute nodes (int64 is
   only left in constant shape/axes initialisers), Concat/Split fan-out <= 6 and at most
   7 storage buffers per node.

Usage::

    tools/model-patch/.venv/Scripts/python tools/model-patch/patch_lite.py
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import logging
import math
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import AttributeProto, TensorProto, helper, numpy_helper
from onnxconverter_common import float16

LOG = logging.getLogger("patch_lite")

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SRC = ROOT / "deploy" / "models" / "birefnet-lite-1024-fp16-40598960.onnx"
DEFAULT_DST = ROOT / "deploy" / "models" / "birefnet-lite-1024-allgpu-fp16.onnx"
SOURCE_SHA256 = "4059896039dfccb0f15b9080ff06d11d90e499449bb045e797055eb8901cf5f4"

MAX_FAN = 6
MAX_STORAGE_BUFFERS = 7
FP16_EXACT_INT_LIMIT = 2048
FP16_MAX = 65504.0
FP16_MIN_SUBNORMAL = 2.0**-24
PREFIX = "allgpu"
HASH_CHUNK_BYTES = 1 << 20

INT64 = TensorProto.INT64
INT32 = TensorProto.INT32
FLOAT = TensorProto.FLOAT
FLOAT16 = TensorProto.FLOAT16


class PatchError(RuntimeError):
    """Raised when the graph does not have the structure this patch expects."""


# --------------------------------------------------------------------------- utilities


def sha256_of(path: Path) -> str:
    """Return the hex SHA-256 digest of a file, streamed in 1 MiB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class GraphView:
    """Read-only lookup tables over a graph snapshot."""

    producers: Mapping[str, onnx.NodeProto]
    consumers: Mapping[str, tuple[onnx.NodeProto, ...]]
    initializers: Mapping[str, onnx.TensorProto]
    constant_nodes: Mapping[str, onnx.TensorProto]
    elem_types: Mapping[str, int]
    shapes: Mapping[str, tuple[int, ...]]

    def constant(self, name: str) -> np.ndarray | None:
        """Return the value of an initializer or Constant-node output, else None."""
        tensor = self.initializers.get(name) or self.constant_nodes.get(name)
        return None if tensor is None else numpy_helper.to_array(tensor)

    def producer_of(self, name: str, op_type: str) -> onnx.NodeProto | None:
        """Return the producer of ``name`` if it has the given op type."""
        node = self.producers.get(name)
        return node if node is not None and node.op_type == op_type else None


def _value_infos(graph: onnx.GraphProto) -> Iterable[onnx.ValueInfoProto]:
    return itertools.chain(graph.value_info, graph.input, graph.output)


def view_of(graph: onnx.GraphProto) -> GraphView:
    """Build lookup tables for ``graph`` (the graph must not change while in use)."""
    consumers: dict[str, list[onnx.NodeProto]] = defaultdict(list)
    constant_nodes: dict[str, onnx.TensorProto] = {}
    for node in graph.node:
        for name in node.input:
            if name:
                consumers[name].append(node)
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    constant_nodes[node.output[0]] = attr.t
    shapes = {
        info.name: tuple(dim.dim_value for dim in info.type.tensor_type.shape.dim)
        for info in _value_infos(graph)
        if info.type.tensor_type.HasField("shape")
    }
    return GraphView(
        producers={out: node for node in graph.node for out in node.output if out},
        consumers={name: tuple(nodes) for name, nodes in consumers.items()},
        initializers={init.name: init for init in graph.initializer},
        constant_nodes=constant_nodes,
        elem_types={info.name: info.type.tensor_type.elem_type for info in _value_infos(graph)},
        shapes=shapes,
    )


def attr_int(node: onnx.NodeProto, name: str, default: int) -> int:
    """Return an integer attribute of ``node`` or ``default``."""
    for attr in node.attribute:
        if attr.name == name:
            return int(helper.get_attribute_value(attr))
    return default


def replace_nodes(graph: onnx.GraphProto, nodes: Sequence[onnx.NodeProto]) -> None:
    """Replace the node list of ``graph`` (the only in-place edit helpers use)."""
    graph.ClearField("node")
    graph.node.extend(nodes)


def prune_dead_nodes(model: onnx.ModelProto) -> onnx.ModelProto:
    """Return a copy without nodes, initializers and value_info unreachable from outputs."""
    pruned = onnx.ModelProto()
    pruned.CopyFrom(model)
    graph = pruned.graph
    live = {out.name for out in graph.output}
    kept: list[onnx.NodeProto] = []
    for node in reversed(list(graph.node)):
        if any(out in live for out in node.output):
            kept.append(node)
            live.update(name for name in node.input if name)
    replace_nodes(graph, list(reversed(kept)))
    initializers = [init for init in graph.initializer if init.name in live]
    graph.ClearField("initializer")
    graph.initializer.extend(initializers)
    infos = [info for info in graph.value_info if info.name in live]
    graph.ClearField("value_info")
    graph.value_info.extend(infos)
    return pruned


# ------------------------------------------------------------ deformable index rewrite


@dataclass(frozen=True)
class DeformGather:
    """One ``GatherND -> Gather`` emulation whose int64 index chain will be replaced."""

    gather: str
    y_coord: str
    x_coord: str
    width: int
    flat_shape: str
    dead_nodes: frozenset[str]


def _slice_bounds(view: GraphView, node: onnx.NodeProto) -> tuple[int, int, int]:
    values = [view.constant(name) for name in node.input[1:4]]
    if len(node.input) > 4 or any(value is None or value.size != 1 for value in values):
        raise PatchError(f"{node.name}: expected scalar constant starts/ends/axes")
    start, end, axis = (int(value.reshape(-1)[0]) for value in values if value is not None)
    return start, end, axis


def _require(node: onnx.NodeProto | None, what: str, anchor: str) -> onnx.NodeProto:
    if node is None:
        raise PatchError(f"{anchor}: index chain broken, expected {what}")
    return node


def match_deform_gather(view: GraphView, gather: onnx.NodeProto) -> DeformGather | None:
    """Match the int64 ``Concat -> Reshape -> Slice -> Mul/Add -> Cast`` index chain."""
    if gather.op_type != "Gather" or attr_int(gather, "axis", 0) != 0:
        return None
    cast = view.producer_of(gather.input[1], "Cast")
    if cast is None or attr_int(cast, "to", 0) != INT32:
        return None
    anchor = gather.name
    flat = _require(view.producer_of(cast.input[0], "Reshape"), "Reshape [N]", anchor)
    add = _require(view.producer_of(flat.input[0], "Add"), "Add (y*W + x)", anchor)
    mul_index = 0 if view.producer_of(add.input[0], "Mul") is not None else 1
    mul = _require(view.producer_of(add.input[mul_index], "Mul"), "Mul (y*W)", anchor)
    slice_x = _require(view.producer_of(add.input[1 - mul_index], "Slice"), "Slice x", anchor)
    width_value = view.constant(mul.input[1])
    slice_y = _require(view.producer_of(mul.input[0], "Slice"), "Slice y", anchor)
    if width_value is None or width_value.size != 1:
        raise PatchError(f"{anchor}: row width must be a scalar constant")
    if slice_y.input[0] != slice_x.input[0]:
        raise PatchError(f"{anchor}: y and x slices read different index tensors")
    if _slice_bounds(view, slice_y) != (0, 1, 1) or _slice_bounds(view, slice_x) != (1, 2, 1):
        raise PatchError(f"{anchor}: unexpected y/x slice bounds")
    pairs = _require(view.producer_of(slice_y.input[0], "Reshape"), "Reshape [N,2]", anchor)
    concat = _require(view.producer_of(pairs.input[0], "Concat"), "Concat (y, x)", anchor)
    if len(concat.input) != 2 or attr_int(concat, "axis", 0) not in (3, -1):
        raise PatchError(f"{anchor}: expected a 2-input Concat on the last axis")
    chain = (cast, flat, add, mul, slice_x, slice_y, pairs, concat)
    _check_private_chain(view, chain, anchor)
    width = int(width_value.reshape(-1)[0])
    _check_width(view, gather, width)
    return DeformGather(
        gather=gather.name,
        y_coord=concat.input[0],
        x_coord=concat.input[1],
        width=width,
        flat_shape=flat.input[1],
        dead_nodes=frozenset(node.name for node in chain),
    )


def _check_private_chain(
    view: GraphView, chain: Sequence[onnx.NodeProto], anchor: str
) -> None:
    members = {node.name for node in chain}
    for node in chain:
        for consumer in view.consumers.get(node.output[0], ()):
            if consumer.name not in members and consumer.op_type != "Gather":
                raise PatchError(f"{anchor}: {node.name} output escapes the index chain")


def _check_width(view: GraphView, gather: onnx.NodeProto, width: int) -> None:
    table = view.producer_of(gather.input[0], "Reshape")
    source_shape = view.shapes.get(table.input[0]) if table is not None else None
    if source_shape and len(source_shape) >= 2 and source_shape[-2] not in (0, width):
        raise PatchError(f"{gather.name}: row width {width} != table width {source_shape[-2]}")
    if width <= 0 or width >= FP16_EXACT_INT_LIMIT:
        raise PatchError(f"{gather.name}: row width {width} out of range")


@dataclass(frozen=True)
class IndexRegion:
    """The int64 coordinate sub-graph upstream of the matched Concats."""

    nodes: frozenset[str]
    const_inputs: frozenset[tuple[str, int]]
    tensors: frozenset[str]
    renames: Mapping[str, str]


def _walk_region(view: GraphView, roots: Iterable[str]) -> IndexRegion:
    nodes: set[str] = set()
    const_inputs: set[tuple[str, int]] = set()
    tensors: set[str] = set()
    renames: dict[str, str] = {}
    stack = list(roots)
    while stack:
        tensor = stack.pop()
        node = view.producers.get(tensor)
        if tensor in tensors or node is None:
            if node is None:
                raise PatchError(f"int64 coordinate {tensor} has no producer")
            continue
        tensors.add(tensor)
        nodes.add(node.name)
        if node.op_type == "Cast":
            if attr_int(node, "to", 0) != INT64 or view.elem_types.get(node.input[0]) != FLOAT16:
                raise PatchError(f"{node.name}: expected Cast(float16 -> int64) region source")
            renames[node.output[0]] = node.input[0]
            continue
        data_inputs = _region_data_inputs(view, node)
        for index, name in enumerate(node.input):
            if index in data_inputs:
                stack.append(name)
            elif node.op_type in ("Clip", "Add", "Sub", "Mul"):
                const_inputs.add((node.name, index))
    return IndexRegion(frozenset(nodes), frozenset(const_inputs), frozenset(tensors), renames)


def _region_data_inputs(view: GraphView, node: onnx.NodeProto) -> set[int]:
    if node.op_type in ("Reshape", "Slice", "Clip", "Unsqueeze", "Squeeze"):
        return {0}
    if node.op_type in ("Add", "Sub", "Mul"):
        return {i for i, name in enumerate(node.input) if view.constant(name) is None}
    raise PatchError(f"{node.name}: unsupported op {node.op_type} in int64 index region")


def _check_region_closed(
    view: GraphView, region: IndexRegion, replaced: frozenset[str]
) -> None:
    allowed = region.nodes | replaced
    for tensor in region.tensors:
        for consumer in view.consumers.get(tensor, ()):
            if consumer.name not in allowed:
                raise PatchError(f"{tensor} feeds {consumer.name} outside the index region")


def _fp16_constant(value: np.ndarray, name: str) -> onnx.TensorProto:
    rounded = np.rint(value)
    if not np.array_equal(rounded, value) or np.abs(value).max(initial=0) >= FP16_EXACT_INT_LIMIT:
        raise PatchError(f"{name}: constant {value} is not an fp16-exact integer")
    return numpy_helper.from_array(value.astype(np.float16), name)


class _ConstantPool:
    """Deduplicated new initializers created by the rewrite."""

    def __init__(self) -> None:
        self.tensors: dict[str, onnx.TensorProto] = {}

    def fp16(self, value: np.ndarray) -> str:
        key = "x".join(map(str, value.shape)) or "s"
        name = f"{PREFIX}/f16/{key}/{'_'.join(str(int(v)) for v in value.reshape(-1))}"
        self.tensors.setdefault(name, _fp16_constant(value, name))
        return name

    def int32_scalar(self, value: int) -> str:
        name = f"{PREFIX}/i32/{value}"
        self.tensors.setdefault(name, numpy_helper.from_array(np.array(value, np.int32), name))
        return name


def _index_nodes(
    match: DeformGather, pool: _ConstantPool, casts: dict[str, str]
) -> tuple[list[onnx.NodeProto], str]:
    nodes: list[onnx.NodeProto] = []
    for coord in (match.y_coord, match.x_coord):
        if coord not in casts:
            casts[coord] = f"{PREFIX}/{match.gather}/{len(casts)}_i32"
            nodes.append(helper.make_node(
                "Cast", [coord], [casts[coord]], name=casts[coord], to=INT32))
    base = f"{PREFIX}/{match.gather}"
    width = pool.int32_scalar(match.width)
    nodes.append(helper.make_node(
        "Mul", [casts[match.y_coord], width], [f"{base}/row"], name=f"{base}/row"))
    nodes.append(helper.make_node(
        "Add", [f"{base}/row", casts[match.x_coord]], [f"{base}/flat"], name=f"{base}/flat"))
    nodes.append(helper.make_node(
        "Reshape", [f"{base}/flat", match.flat_shape], [f"{base}/flat1d"], name=f"{base}/flat1d"))
    return nodes, f"{base}/flat1d"


def rewrite_deform_indices(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    """Return a copy whose deformable-conv gathers use float coordinates and int32 indices."""
    patched = onnx.ModelProto()
    patched.CopyFrom(model)
    graph = patched.graph
    view = view_of(graph)
    matches = {m.gather: m for n in graph.node if (m := match_deform_gather(view, n)) is not None}
    if not matches:
        raise PatchError("no int64 deformable-conv index chains found")
    replaced = frozenset(name for m in matches.values() for name in m.dead_nodes)
    roots = [c for m in matches.values() for c in (m.y_coord, m.x_coord)]
    region = _walk_region(view, roots)
    _check_region_closed(view, region, replaced)
    pool = _ConstantPool()
    nodes = _rebuild_nodes(graph, view, matches, region, pool)
    replace_nodes(graph, nodes)
    graph.initializer.extend(pool.tensors.values())
    stale = region.tensors | set(region.renames)
    infos = [info for info in graph.value_info if info.name not in stale]
    graph.ClearField("value_info")
    graph.value_info.extend(infos)
    return prune_dead_nodes(patched), len(matches)


def _rebuild_nodes(
    graph: onnx.GraphProto,
    view: GraphView,
    matches: Mapping[str, DeformGather],
    region: IndexRegion,
    pool: _ConstantPool,
) -> list[onnx.NodeProto]:
    dead = {name for match in matches.values() for name in match.dead_nodes}
    casts: dict[str, str] = {}
    nodes: list[onnx.NodeProto] = []
    for node in graph.node:
        if node.name in dead or node.output[0] in region.renames:
            continue
        rebuilt = onnx.NodeProto()
        rebuilt.CopyFrom(node)
        for index, name in enumerate(rebuilt.input):
            rebuilt.input[index] = region.renames.get(name, name)
            if (node.name, index) in region.const_inputs:
                value = view.constant(name)
                if value is None:
                    raise PatchError(f"{node.name}: input {index} is not constant")
                rebuilt.input[index] = pool.fp16(value)
        if node.name in matches:
            index_nodes, flat = _index_nodes(matches[node.name], pool, casts)
            nodes.extend(index_nodes)
            rebuilt.input[1] = flat
        nodes.append(rebuilt)
    return nodes


# ------------------------------------------------------------- precision round trip


def _to_fp32_tensor(tensor: onnx.TensorProto) -> onnx.TensorProto:
    return numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float32), tensor.name)


def upcast_to_fp32(model: onnx.ModelProto) -> onnx.ModelProto:
    """Return a lossless float32 copy (fp16 -> fp32 is exact) for CPU constant folding."""
    upcast = onnx.ModelProto()
    upcast.CopyFrom(model)
    graph = upcast.graph
    for init in graph.initializer:
        if init.data_type == FLOAT16:
            init.CopyFrom(_to_fp32_tensor(init))
    for node in graph.node:
        for attr in node.attribute:
            if attr.type in (AttributeProto.GRAPH, AttributeProto.GRAPHS) or attr.name == "dtype":
                raise PatchError(f"{node.name}: unsupported attribute {attr.name}")
            if attr.type == AttributeProto.TENSOR and attr.t.data_type == FLOAT16:
                attr.t.CopyFrom(_to_fp32_tensor(attr.t))
            if node.op_type == "Cast" and attr.name == "to" and attr.i == FLOAT16:
                attr.i = FLOAT
    for info in _value_infos(graph):
        if info.type.tensor_type.elem_type == FLOAT16:
            info.type.tensor_type.elem_type = FLOAT
    return upcast


def fold_with_ort(model: onnx.ModelProto) -> onnx.ModelProto:
    """Constant-fold with onnxruntime's basic (EP-independent) graph optimisations."""
    with tempfile.TemporaryDirectory(prefix="model-patch-") as tmp:
        source = Path(tmp) / "fp32.onnx"
        target = Path(tmp) / "fp32-basic.onnx"
        onnx.save(model, str(source))
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        options.optimized_model_filepath = str(target)
        options.log_severity_level = 3
        ort.InferenceSession(str(source), options, providers=["CPUExecutionProvider"])
        folded = onnx.load(str(target))
    foreign = {node.domain for node in folded.graph.node if node.domain not in ("", "ai.onnx")}
    if foreign:
        raise PatchError(f"ORT basic optimisation produced non-standard domains {foreign}")
    return folded


def _identity_cast_aliases(model: onnx.ModelProto) -> tuple[dict[str, str], set[str]]:
    """Map tensor names so float->float Casts can be dropped; return (aliases, cast names)."""
    view = view_of(onnx.shape_inference.infer_shapes(model).graph)
    graph = model.graph
    outputs = {out.name for out in graph.output}
    fixed = {inp.name for inp in graph.input} | set(view.initializers) | outputs
    aliases: dict[str, str] = {}
    dropped: set[str] = set()
    for node in graph.node:
        if node.op_type != "Cast" or attr_int(node, "to", 0) != FLOAT:
            continue
        source, target = node.input[0], node.output[0]
        if view.elem_types.get(source) != FLOAT:
            raise PatchError(f"{node.name}: Cast to float from a non-float tensor")
        if target in outputs:
            root = _resolve(aliases, source)
            if root in fixed:
                raise PatchError(f"{node.name}: cannot alias graph output {target} to {root}")
            aliases[root] = target
        else:
            aliases[target] = source
        dropped.add(node.name)
    return aliases, dropped


def _resolve(aliases: Mapping[str, str], name: str) -> str:
    """Follow alias links to their final tensor name."""
    seen: set[str] = set()
    while name in aliases and name not in seen:
        seen.add(name)
        name = aliases[name]
    return name


def strip_identity_casts(model: onnx.ModelProto) -> onnx.ModelProto:
    """Return a copy without float->float Casts (the fp16 converter never retargets them)."""
    aliases, dropped = _identity_cast_aliases(model)

    def resolve(name: str) -> str:
        return _resolve(aliases, name)

    nodes: list[onnx.NodeProto] = []
    for node in model.graph.node:
        if node.name in dropped:
            continue
        rebuilt = onnx.NodeProto()
        rebuilt.CopyFrom(node)
        for index, name in enumerate(rebuilt.input):
            rebuilt.input[index] = resolve(name)
        for index, name in enumerate(rebuilt.output):
            rebuilt.output[index] = resolve(name)
        nodes.append(rebuilt)
    stripped = onnx.ModelProto()
    stripped.CopyFrom(model)
    replace_nodes(stripped.graph, nodes)
    return stripped


def to_fp16(model: onnx.ModelProto) -> onnx.ModelProto:
    """Convert to fp16 weights/compute with float32 graph I/O (Resize stays float32)."""
    return float16.convert_float_to_float16(
        model,
        min_positive_val=FP16_MIN_SUBNORMAL,
        max_finite_val=FP16_MAX,
        keep_io_types=True,
    )


# ---------------------------------------------------------------- fan-out limiting


def _chunks(items: Sequence[str], size: int) -> list[list[str]]:
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


def _concat_tree(node: onnx.NodeProto, limit: int) -> list[onnx.NodeProto]:
    axis = attr_int(node, "axis", 0)
    inputs = list(node.input)
    built: list[onnx.NodeProto] = []
    level = 0
    while len(inputs) > limit:
        groups = _chunks(inputs, limit)
        inputs = []
        for index, group in enumerate(groups):
            if len(group) == 1:
                inputs.append(group[0])
                continue
            name = f"{node.name}/{PREFIX}_tree{level}_{index}"
            built.append(helper.make_node("Concat", group, [name], name=name, axis=axis))
            inputs.append(name)
        level += 1
    built.append(helper.make_node("Concat", inputs, list(node.output), name=node.name, axis=axis))
    return built


def _split_tree(
    base: str, source: str, sizes: Sequence[int], outputs: Sequence[str], axis: int,
    limit: int, pool: dict[str, onnx.TensorProto],
) -> list[onnx.NodeProto]:
    if len(outputs) <= limit:
        split_name = f"{base}/{PREFIX}_sizes"
        pool[split_name] = numpy_helper.from_array(np.array(sizes, np.int64), split_name)
        return [helper.make_node("Split", [source, split_name], list(outputs), name=base, axis=axis)]
    step = math.ceil(len(outputs) / limit)
    group_outputs = _chunks(list(outputs), step)
    group_sizes = [list(sizes[i : i + step]) for i in range(0, len(sizes), step)]
    heads = [g[0] if len(g) == 1 else f"{base}/{PREFIX}_part{i}" for i, g in enumerate(group_outputs)]
    nodes = _split_tree(base, source, [sum(s) for s in group_sizes], heads, axis, limit, pool)
    for i, (group, group_size) in enumerate(zip(group_outputs, group_sizes)):
        if len(group) > 1:
            nodes += _split_tree(f"{base}/{PREFIX}_sub{i}", heads[i], group_size, group, axis, limit, pool)
    return nodes


def _split_sizes(view: GraphView, node: onnx.NodeProto, axis: int) -> list[int]:
    if len(node.input) > 1 and node.input[1]:
        sizes = view.constant(node.input[1])
        if sizes is None:
            raise PatchError(f"{node.name}: split sizes must be constant")
        return [int(v) for v in sizes.reshape(-1)]
    shape = view.shapes.get(node.input[0])
    if not shape or shape[axis] <= 0 or shape[axis] % len(node.output):
        raise PatchError(f"{node.name}: cannot infer equal split sizes")
    return [shape[axis] // len(node.output)] * len(node.output)


def limit_fan_out(model: onnx.ModelProto, limit: int = MAX_FAN) -> tuple[onnx.ModelProto, int]:
    """Return a copy with Concat/Split trees of fan <= limit and Sum as Add chains."""
    inferred = onnx.shape_inference.infer_shapes(model)
    view = view_of(inferred.graph)
    pool: dict[str, onnx.TensorProto] = {}
    nodes: list[onnx.NodeProto] = []
    rewritten = 0
    for node in model.graph.node:
        if node.op_type == "Concat" and len(node.input) > limit:
            nodes += _concat_tree(node, limit)
        elif node.op_type == "Split" and len(node.output) > limit:
            rank = len(view.shapes.get(node.input[0], ())) or 1
            axis = attr_int(node, "axis", 0) % rank
            sizes = _split_sizes(view, node, axis)
            nodes += _split_tree(node.name, node.input[0], sizes, node.output, axis, limit, pool)
        elif node.op_type == "Sum" and len(node.input) != 2:
            nodes += _add_chain(node)
        else:
            nodes.append(node)
            continue
        rewritten += 1
    limited = onnx.ModelProto()
    limited.CopyFrom(model)
    replace_nodes(limited.graph, nodes)
    limited.graph.initializer.extend(pool.values())
    return limited, rewritten


def _add_chain(node: onnx.NodeProto) -> list[onnx.NodeProto]:
    inputs = list(node.input)
    if len(inputs) == 1:
        return [helper.make_node("Identity", inputs, list(node.output), name=node.name)]
    nodes: list[onnx.NodeProto] = []
    acc = inputs[0]
    for index, name in enumerate(inputs[1:], start=1):
        out = node.output[0] if index == len(inputs) - 1 else f"{node.name}/{PREFIX}_acc{index}"
        nodes.append(helper.make_node("Add", [acc, name], [out], name=f"{node.name}/{PREFIX}_add{index}"))
        acc = out
    return nodes


# ------------------------------------------------------------------- post-conditions


@dataclass(frozen=True)
class Int64Use:
    """A non-constant int64 tensor read or written by a compute node."""

    node: str
    op: str
    tensor: str


@dataclass(frozen=True)
class GraphAudit:
    """Structural facts about a graph relevant to the WebGPU execution provider."""

    node_count: int
    op_histogram: dict[str, int]
    int64_compute_nodes: tuple[Int64Use, ...]
    untyped_tensors: tuple[str, ...]
    max_concat_inputs: int
    max_split_outputs: int
    max_storage_buffers: int
    float32_compute_nodes: tuple[str, ...]


def _typed_view(model: onnx.ModelProto) -> tuple[GraphView, set[str]]:
    inferred = onnx.shape_inference.infer_shapes(model)
    view = view_of(inferred.graph)
    return view, set(view.initializers) | set(view.constant_nodes)


def _storage_buffers(view: GraphView, constants: set[str], node: onnx.NodeProto) -> int:
    """Tensors a node binds on the GPU; int64 constants are CPU-side shape/axes inputs."""
    reads = sum(
        1 for name in node.input
        if name and not (name in constants and _const_type(view, name) == INT64)
    )
    return reads + sum(1 for name in node.output if name)


def _const_type(view: GraphView, name: str) -> int:
    tensor = view.initializers.get(name) or view.constant_nodes.get(name)
    return tensor.data_type if tensor is not None else -1


def audit_graph(model: onnx.ModelProto) -> GraphAudit:
    """Audit dtypes and fan-out of every node after ONNX shape inference."""
    view, constants = _typed_view(model)
    int64_uses: list[Int64Use] = []
    untyped: set[str] = set()
    float32_nodes: list[str] = []
    compute = [node for node in model.graph.node if node.op_type != "Constant"]
    for node in compute:
        for name in itertools.chain(node.input, node.output):
            if not name or name in constants:
                continue
            elem = view.elem_types.get(name)
            if elem is None or elem == TensorProto.UNDEFINED:
                untyped.add(name)
            elif elem == INT64:
                int64_uses.append(Int64Use(node.name, node.op_type, name))
        if node.op_type != "Cast" and any(
            view.elem_types.get(name) == FLOAT for name in node.output if name
        ):
            float32_nodes.append(f"{node.op_type}:{node.name}")
    fans = {op: [len(n.input) if op == "Concat" else len(n.output)
                 for n in compute if n.op_type == op] for op in ("Concat", "Split")}
    histogram = Counter(node.op_type for node in model.graph.node)
    return GraphAudit(
        node_count=len(model.graph.node),
        op_histogram=dict(sorted(histogram.items(), key=lambda kv: (-kv[1], kv[0]))),
        int64_compute_nodes=tuple(int64_uses),
        untyped_tensors=tuple(sorted(untyped)),
        max_concat_inputs=max(fans["Concat"], default=0),
        max_split_outputs=max(fans["Split"], default=0),
        max_storage_buffers=max(
            (_storage_buffers(view, constants, node) for node in compute), default=0),
        float32_compute_nodes=tuple(float32_nodes),
    )


def op_signatures(model: onnx.ModelProto) -> set[str]:
    """Return ``op(input dtypes)->(output dtypes)`` strings; ``*`` marks constants."""
    view, constants = _typed_view(model)

    def dtype(name: str) -> str:
        elem = _const_type(view, name) if name in constants else view.elem_types.get(name, 0)
        label = TensorProto.DataType.Name(elem).lower() if elem else "?"
        return f"{label}*" if name in constants else label

    return {
        f"{node.op_type}({','.join(dtype(i) for i in node.input if i)})"
        f"->({','.join(dtype(o) for o in node.output if o)})"
        for node in model.graph.node if node.op_type != "Constant"
    }


def enforce_postconditions(audit: GraphAudit) -> None:
    """Raise PatchError unless the graph is free of int64 compute and wide nodes."""
    problems: list[str] = []
    if audit.int64_compute_nodes:
        sample = ", ".join(f"{u.op}:{u.tensor}" for u in audit.int64_compute_nodes[:5])
        problems.append(f"{len(audit.int64_compute_nodes)} int64 compute uses ({sample})")
    if audit.untyped_tensors:
        problems.append(f"untyped tensors {list(audit.untyped_tensors)[:5]}")
    if max(audit.max_concat_inputs, audit.max_split_outputs) > MAX_FAN:
        problems.append("Concat/Split wider than the fan-out limit")
    if audit.max_storage_buffers > MAX_STORAGE_BUFFERS:
        problems.append(f"a node binds {audit.max_storage_buffers} storage buffers")
    if problems:
        raise PatchError("post-conditions failed: " + "; ".join(problems))


# ----------------------------------------------------------------------- pipeline


def stamp_metadata(model: onnx.ModelProto, deform_count: int) -> onnx.ModelProto:
    """Return a copy carrying provenance metadata."""
    stamped = onnx.ModelProto()
    stamped.CopyFrom(model)
    stamped.producer_name = "imageforge-model-patch"
    stamped.producer_version = "1"
    stamped.doc_string = (
        "BiRefNet-lite 1024 (ZhengPeng7/BiRefNet, MIT) via jiabins0303/birefnet-lite-1024-webgpu, "
        f"patched for onnxruntime-web WebGPU: {deform_count} deformable-conv gathers use "
        "float coordinates + int32 flat indices; fp16 weights, float32 I/O."
    )
    del stamped.metadata_props[:]
    for key, value in (("source_sha256", SOURCE_SHA256), ("license", "MIT"),
                       ("deform_gathers_rewritten", str(deform_count))):
        stamped.metadata_props.add(key=key, value=value)
    return stamped


def patch_model(source: onnx.ModelProto) -> onnx.ModelProto:
    """Run every pass and return the patched, checked fp16 model."""
    rewritten, deform_count = rewrite_deform_indices(source)
    LOG.info("rewrote %d deformable-conv index chains", deform_count)
    folded = fold_with_ort(upcast_to_fp32(rewritten))
    LOG.info("ORT basic folding (fp32): %d -> %d nodes", len(rewritten.graph.node), len(folded.graph.node))
    limited, widened = limit_fan_out(strip_identity_casts(folded))
    LOG.info("rebuilt %d wide Concat/Split/Sum nodes", widened)
    converted = to_fp16(limited)
    patched = onnx.shape_inference.infer_shapes(stamp_metadata(prune_dead_nodes(converted), deform_count))
    onnx.checker.check_model(patched, full_check=True)
    audit = audit_graph(patched)
    enforce_postconditions(audit)
    LOG.info("patched graph: %d nodes, max fan %d/%d, max storage buffers %d",
             audit.node_count, audit.max_concat_inputs, audit.max_split_outputs,
             audit.max_storage_buffers)
    return patched


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC)
    parser.add_argument("--dst", type=Path, default=DEFAULT_DST)
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    """Patch the Fast model and write it next to the original."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    args = parse_args(argv)
    src, dst = args.src.resolve(), args.dst.resolve()
    if src == dst:
        LOG.error("refusing to overwrite the source model")
        return 2
    digest = sha256_of(src)
    if digest != SOURCE_SHA256:
        LOG.error("unexpected source sha256 %s (want %s)", digest, SOURCE_SHA256)
        return 2
    try:
        patched = patch_model(onnx.load(str(src)))
    except PatchError as error:
        LOG.error("patch failed: %s", error)
        return 1
    onnx.save(patched, str(dst))
    LOG.info("wrote %s (%d bytes)", dst, dst.stat().st_size)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
