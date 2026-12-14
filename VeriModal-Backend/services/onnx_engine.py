"""Run the Xception checkpoint with ONNX Runtime instead of PyTorch.

Why this exists
---------------
PyTorch is a large dependency and may be unavailable (blocked installs,
limited disk, unsupported Python). The checkpoint only needs a handful of
standard operators (Conv, BatchNormalization, Relu, MaxPool, Add,
GlobalAveragePool, Gemm). This module

1. reads the weights with the safe, torch-free reader (``checkpoint_reader``),
2. builds an ONNX graph for the Xception architecture described in
   ``xception_reference`` (a tiny protobuf writer is included so the ``onnx``
   package is not required), and
3. runs it on the CPU with ``onnxruntime``.

Honest status
-------------
The graph is built by VeriModal from the architecture description. It has been
checked against an independent NumPy implementation of the same layers
(``tests/test_onnx_engine.py``), but it has NOT been compared with ``timm``'s
own forward pass on this checkpoint, because PyTorch could not be installed in
the build environment. ``scripts/validate_checkpoint.py`` performs that
cross-check on any machine that has both libraries. Until then results from
this engine are labelled ``engine: onnxruntime`` everywhere they appear, and
the validation gate treats an evaluation made with one engine as not applying
to the other.
"""

import struct

import numpy as np

from services.xception_reference import (
    FULL_XCEPTION,
    block_layout,
    has_skip,
    reference_state_shapes,
)

_OPSET = 13
_IR_VERSION = 7
_FLOAT, _INT64 = 1, 7


# ------------------------------------------------------ protobuf encoding --
def _varint(value):
    value &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _tag(number, wire_type):
    return _varint((number << 3) | wire_type)


def _f_varint(number, value):
    return _tag(number, 0) + _varint(value)


def _f_bytes(number, payload):
    return _tag(number, 2) + _varint(len(payload)) + payload


def _f_str(number, text):
    return _f_bytes(number, text.encode("utf-8"))


def _f_float(number, value):
    return _tag(number, 5) + struct.pack("<f", value)


def _tensor(name, array):
    array = np.ascontiguousarray(array)
    if array.dtype == np.float32:
        data_type = _FLOAT
    elif array.dtype == np.int64:
        data_type = _INT64
    else:
        raise ValueError(f"unsupported dtype {array.dtype} for {name}")
    out = b"".join(_f_varint(1, int(d)) for d in array.shape)
    out += _f_varint(2, data_type) + _f_str(8, name) + _f_bytes(9, array.tobytes())
    return out


def _attr_int(name, value):
    return _f_str(1, name) + _f_varint(3, value) + _f_varint(20, 2)


def _attr_float(name, value):
    return _f_str(1, name) + _f_float(2, value) + _f_varint(20, 1)


def _attr_ints(name, values):
    return _f_str(1, name) + b"".join(_f_varint(8, v) for v in values) + _f_varint(20, 7)


def _node(op_type, inputs, outputs, attributes=(), name=""):
    out = b"".join(_f_str(1, i) for i in inputs) + b"".join(_f_str(2, o) for o in outputs)
    out += _f_str(3, name) + _f_str(4, op_type)
    out += b"".join(_f_bytes(5, a) for a in attributes)
    return out


def _value_info(name, dims):
    shape = b"".join(
        _f_bytes(1, _f_str(2, d) if isinstance(d, str) else _f_varint(1, int(d))) for d in dims
    )
    tensor_type = _f_varint(1, _FLOAT) + _f_bytes(2, shape)
    return _f_str(1, name) + _f_bytes(2, _f_bytes(1, tensor_type))


# ---------------------------------------------------------- graph builder --
class _Graph:
    def __init__(self):
        self.nodes, self._counter = [], 0

    def _new(self, hint):
        self._counter += 1
        return f"{hint}_{self._counter}"

    def _add(self, op, inputs, attrs=(), hint=None):
        out = self._new(hint or op.lower())
        self.nodes.append(_node(op, inputs, [out], attrs, name=out))
        return out

    def conv(self, x, weight, stride=1, pad=0, group=1):
        return self._add("Conv", [x, weight], [
            _attr_ints("strides", [stride, stride]),
            _attr_ints("pads", [pad, pad, pad, pad]),
            _attr_int("group", group),
        ])

    def batch_norm(self, x, prefix, eps):
        names = [f"{prefix}.{p}" for p in ("weight", "bias", "running_mean", "running_var")]
        return self._add("BatchNormalization", [x] + names, [_attr_float("epsilon", eps)], "bn")

    def relu(self, x):
        return self._add("Relu", [x])

    def max_pool(self, x, stride):
        return self._add("MaxPool", [x], [
            _attr_ints("kernel_shape", [3, 3]),
            _attr_ints("strides", [stride, stride]),
            _attr_ints("pads", [1, 1, 1, 1]),
        ], "pool")

    def add(self, a, b):
        return self._add("Add", [a, b])

    def global_average_pool(self, x):
        return self._add("GlobalAveragePool", [x], hint="gap")

    def flatten(self, x):
        return self._add("Flatten", [x], [_attr_int("axis", 1)])

    def linear(self, x, weight, bias):
        return self._add("Gemm", [x, weight, bias], [_attr_int("transB", 1)], "logits")


_ARRAYS_NEEDED = ("weight", "bias", "running_mean", "running_var")


def build_onnx_model(weights, input_size, arch=FULL_XCEPTION, num_classes=2):
    """Serialise an ONNX model (bytes) for the architecture and the given weights.

    ``weights`` maps checkpoint tensor names to float32 NumPy arrays. Every
    tensor the architecture needs must be present with the right shape;
    otherwise ``KeyError`` / ``ValueError`` explains which.
    """
    expected = reference_state_shapes(num_classes, arch)
    for name, shape in expected.items():
        if name.endswith("num_batches_tracked"):
            continue
        if name not in weights:
            raise KeyError(f"checkpoint is missing tensor '{name}'")
        if tuple(weights[name].shape) != tuple(shape):
            raise ValueError(
                f"tensor '{name}' has shape {tuple(weights[name].shape)}, expected {tuple(shape)}"
            )

    g, eps = _Graph(), arch.bn_eps
    x = "input"

    x = g.relu(g.batch_norm(g.conv(x, "conv1.weight", stride=2), "bn1", eps))
    x = g.relu(g.batch_norm(g.conv(x, "conv2.weight"), "bn2", eps))

    for block in arch.blocks:
        y = x
        for index, (kind, inc, _outc) in enumerate(block_layout(block)):
            base = f"{block.name}.rep.{index}"
            if kind == "relu":
                y = g.relu(y)
            elif kind == "sep":
                y = g.conv(y, f"{base}.conv1.weight", pad=1, group=inc)  # depthwise 3x3
                y = g.conv(y, f"{base}.pointwise.weight")                # pointwise 1x1
            elif kind == "bn":
                y = g.batch_norm(y, base, eps)
            elif kind == "pool":
                y = g.max_pool(y, block.stride)
        if has_skip(block):
            skip = g.conv(x, f"{block.name}.skip.weight", stride=block.stride)
            skip = g.batch_norm(skip, f"{block.name}.skipbn", eps)
        else:
            skip = x
        x = g.add(y, skip)

    for conv, bn in (("conv3", "bn3"), ("conv4", "bn4")):
        x = g.conv(x, f"{conv}.conv1.weight", pad=1, group=_in_channels(weights, f"{conv}.conv1.weight"))
        x = g.conv(x, f"{conv}.pointwise.weight")
        x = g.relu(g.batch_norm(x, bn, eps))

    x = g.flatten(g.global_average_pool(x))
    x = g.linear(x, "fc.weight", "fc.bias")

    initializers = b"".join(
        _f_bytes(5, _tensor(name, np.asarray(weights[name], dtype=np.float32)))
        for name in expected if not name.endswith("num_batches_tracked")
    )
    graph = (
        b"".join(_f_bytes(1, n) for n in g.nodes)
        + _f_str(2, "xception")
        + initializers
        + _f_bytes(11, _value_info("input", ["batch", arch.in_channels, input_size, input_size]))
        + _f_bytes(12, _value_info(x, ["batch", num_classes]))
    )
    opset = _f_str(1, "") + _f_varint(2, _OPSET)
    return (
        _f_varint(1, _IR_VERSION)
        + _f_str(2, "verimodal")
        + _f_bytes(7, graph)
        + _f_bytes(8, opset)
    ), x


def _in_channels(weights, name):
    return int(weights[name].shape[0])  # depthwise weight is (C, 1, 3, 3)


class OnnxXception:
    """A ready-to-run ONNX Runtime session for the Xception checkpoint."""

    def __init__(self, weights, input_size, threads=1, arch=FULL_XCEPTION, num_classes=2):
        import onnxruntime as ort

        model_bytes, self.output_name = build_onnx_model(weights, input_size, arch, num_classes)
        options = ort.SessionOptions()
        options.intra_op_num_threads = max(1, int(threads))
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            model_bytes, sess_options=options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size
        self.onnxruntime_version = ort.__version__

    def logits(self, batch):
        """``batch``: float32 array (N, 3, S, S) -> logits (N, classes)."""
        batch = np.ascontiguousarray(batch, dtype=np.float32)
        return self.session.run([self.output_name], {self.input_name: batch})[0]
