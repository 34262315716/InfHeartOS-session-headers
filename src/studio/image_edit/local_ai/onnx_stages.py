"""Tiny model-independent pre/post ONNX graphs for the split local-AI pipeline.

The downloaded core models stay byte-identical to their upstream release; the
resize/normalise/pool work around them runs in these CPU graphs. They are
encoded here with a minimal protobuf writer so neither the ``onnx`` package
nor separately hosted wrapper models are needed at runtime.
"""

from __future__ import annotations

import struct
from collections.abc import Sequence
from functools import cache
from typing import NamedTuple

import numpy as np

OPSET = 17
IR_VERSION = 8

_FLOAT = 1
_INT64 = 7
_ATTR_FLOAT, _ATTR_INT, _ATTR_STRING, _ATTR_INTS = 1, 2, 3, 7

AttributeValue = float | int | str | tuple[int, ...]
Dimension = int | str


class Node(NamedTuple):
    op_type: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    attributes: tuple[tuple[str, AttributeValue], ...] = ()


class TensorInfo(NamedTuple):
    name: str
    elem_type: int
    shape: tuple[Dimension, ...]


# --- protobuf wire format ------------------------------------------------------

def _varint(value: int) -> bytes:
    if value < 0:
        value += 1 << 64
    out = bytearray()
    while True:
        bits = value & 0x7F
        value >>= 7
        if value:
            out.append(bits | 0x80)
        else:
            out.append(bits)
            return bytes(out)


def _key(field: int, wire: int) -> bytes:
    return _varint(field << 3 | wire)


def _int_field(field: int, value: int) -> bytes:
    return _key(field, 0) + _varint(value)


def _bytes_field(field: int, value: bytes) -> bytes:
    return _key(field, 2) + _varint(len(value)) + value


def _str_field(field: int, value: str) -> bytes:
    return _bytes_field(field, value.encode("utf-8"))


def _float_field(field: int, value: float) -> bytes:
    return _key(field, 5) + struct.pack("<f", value)


# --- ONNX messages ---------------------------------------------------------------

def _attribute(name: str, value: AttributeValue) -> bytes:
    body = _str_field(1, name)
    if isinstance(value, bool):
        raise TypeError("ONNX attributes do not take bool values")
    if isinstance(value, float):
        return body + _float_field(2, value) + _int_field(20, _ATTR_FLOAT)
    if isinstance(value, int):
        return body + _int_field(3, value) + _int_field(20, _ATTR_INT)
    if isinstance(value, str):
        return body + _str_field(4, value) + _int_field(20, _ATTR_STRING)
    return body + b"".join(_int_field(8, item) for item in value) + _int_field(20, _ATTR_INTS)


def _node(node: Node, index: int) -> bytes:
    return (b"".join(_str_field(1, name) for name in node.inputs)
            + b"".join(_str_field(2, name) for name in node.outputs)
            + _str_field(3, f"{node.op_type.lower()}_{index}")
            + _str_field(4, node.op_type)
            + b"".join(_bytes_field(5, _attribute(name, value)) for name, value in node.attributes))


def _initializer(name: str, array: np.ndarray) -> bytes:
    if array.dtype == np.float32:
        elem_type = _FLOAT
    elif array.dtype == np.int64:
        elem_type = _INT64
    else:
        raise TypeError(f"Unsupported initializer dtype {array.dtype}")
    data = np.ascontiguousarray(array).astype(array.dtype.newbyteorder("<"), copy=False).tobytes()
    return (b"".join(_int_field(1, dim) for dim in array.shape)
            + _int_field(2, elem_type) + _str_field(8, name) + _bytes_field(9, data))


def _value_info(info: TensorInfo) -> bytes:
    dims = b"".join(_bytes_field(1, _int_field(1, dim) if isinstance(dim, int) else _str_field(2, dim))
                    for dim in info.shape)
    tensor = _int_field(1, info.elem_type) + _bytes_field(2, dims)
    return _str_field(1, info.name) + _bytes_field(2, _bytes_field(1, tensor))


def build_model(name: str, nodes: Sequence[Node], inputs: Sequence[TensorInfo],
                outputs: Sequence[TensorInfo], initializers: Sequence[tuple[str, np.ndarray]]) -> bytes:
    """Serialize one default-domain ModelProto at ``OPSET``."""
    graph = (b"".join(_bytes_field(1, _node(node, index)) for index, node in enumerate(nodes))
             + _str_field(2, name)
             + b"".join(_bytes_field(5, _initializer(key, array)) for key, array in initializers)
             + b"".join(_bytes_field(11, _value_info(info)) for info in inputs)
             + b"".join(_bytes_field(12, _value_info(info)) for info in outputs))
    opset = _str_field(1, "") + _int_field(2, OPSET)
    return (_int_field(1, IR_VERSION) + _str_field(2, "infheartos")
            + _bytes_field(7, graph) + _bytes_field(8, opset))


# --- stages ----------------------------------------------------------------------

_LINEAR_RESIZE: tuple[tuple[str, AttributeValue], ...] = (
    ("coordinate_transformation_mode", "half_pixel"), ("mode", "linear"))
_UNIT_RANGE = (("zero", np.array(0.0, np.float32)), ("one", np.array(1.0, np.float32)))


@cache
def matte_pre() -> bytes:
    """``rgb`` [1,3,H,W] in 0..1 + ``size`` int64[4] -> ImageNet-normalised ``x``."""
    return build_model(
        "matte_pre",
        (Node("Resize", ("rgb", "", "", "size"), ("rs",), _LINEAR_RESIZE),
         Node("Sub", ("rs", "mean"), ("sub",)),
         Node("Div", ("sub", "std"), ("x",))),
        (TensorInfo("rgb", _FLOAT, (1, 3, "H", "W")), TensorInfo("size", _INT64, (4,))),
        (TensorInfo("x", _FLOAT, (1, 3, "h", "w")),),
        (("mean", np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 3, 1, 1)),
         ("std", np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 3, 1, 1))))


@cache
def matte_post() -> bytes:
    """Probability ``logits`` [1,1,h,w] + ``size`` int64[4] -> clipped ``alpha`` [1,1,H,W]."""
    return build_model(
        "matte_post",
        (Node("Resize", ("logits", "", "", "size"), ("up",), _LINEAR_RESIZE),
         Node("Clip", ("up", "zero", "one"), ("alpha",))),
        (TensorInfo("logits", _FLOAT, (1, 1, "h", "w")), TensorInfo("size", _INT64, (4,))),
        (TensorInfo("alpha", _FLOAT, (1, 1, "H", "W")),),
        _UNIT_RANGE)


@cache
def sr_pool2() -> bytes:
    """4x model output [1,3,H,W] -> 2x2 average + clip, i.e. a 2x result."""
    return build_model(
        "sr_pool2",
        (Node("AveragePool", ("y",), ("p",), (("kernel_shape", (2, 2)), ("strides", (2, 2)))),
         Node("Clip", ("p", "zero", "one"), ("rgb",))),
        (TensorInfo("y", _FLOAT, (1, 3, "H", "W")),),
        (TensorInfo("rgb", _FLOAT, (1, 3, "h", "w")),),
        _UNIT_RANGE)
