"""onnx graph -> ostrich graph

the weights are not read: every weight becomes a tensor backed by a lazy HostBuffer that points into the onnx file
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ostrich.core.dtype import DType
from ostrich.core.host_buffer import HostBuffer
from ostrich.core.tensor import Tensor, avg_pool2d, batch_norm, conv2d, from_host_buffer, max_pool2d
from ostrich.ir.graph import Graph
from ostrich.onnx.proto import OnnxModel, OnnxNode, OnnxTensor, parse_model


class UnsupportedOpsError(NotImplementedError):
    def __init__(self, path: str | Path, op_types: set[str]) -> None:
        self.op_types = set(op_types)
        super().__init__(f"{Path(path).name} uses ops that ostrich doesn't support yet: {', '.join(sorted(self.op_types))}")


def load_onnx(path: str | Path, input_shapes: dict[str, Any] | None = None) -> Graph:
    # the graph of the onnx file, its tensors are labeled with their onnx names:
    #  - graph.inputs(): the onnx inputs, without values
    #  - graph.weights(): the onnx initializers, with lazy buffers that point into the file
    #  - graph.outputs: the onnx outputs, in the order of the file
    # input_shapes: {input name: shape}, needed when an input has symbolic dims like "batch_size"
    # the rest of the file (producer, opset, metadata) is not part of the graph, see ostrich.onnx.parse_model
    proto = parse_model(path)
    importer = _Importer(proto, input_shapes or {})
    return importer.run()


class _Importer:
    def __init__(self, proto: OnnxModel, input_shapes: dict[str, Any]) -> None:
        self.proto = proto
        if proto.graph is None:
            raise ValueError(f"{proto.path} has no graph")
        self.graph = proto.graph
        self.opset = proto.opset_import.get("", proto.opset_import.get("ai.onnx", 1))
        self.input_shapes = input_shapes
        self.tensors: dict[str, Tensor] = {}  # onnx value name -> ostrich Tensor
        self.constants: dict[str, OnnxTensor] = {}  # onnx value name -> OnnxTensor that is not a float tensor, e.g. the shape of a Reshape
        self.inputs: list[str] = []  # names of the onnx inputs that are not weights, in file order

    def run(self) -> Graph:
        self.check_ops()
        self.add_initializers()
        self.add_inputs()
        expected_shapes = self.onnx_shapes()

        for node in self.graph.nodes:
            output = CONVERTERS[node.op_type](self, node)
            name = node.outputs[0]
            output.label = name
            if output.operation is not None:
                output.operation.label = node.name
            if name in expected_shapes:
                _check_shape(node, output.shape, expected_shapes[name])
            self.tensors[name] = output

        # the inputs as the file declares them, in its order and with the unused ones, so binding them by position works
        return Graph([self.tensor(info.name) for info in self.graph.outputs], [self.tensors[name] for name in self.inputs])

    def check_ops(self) -> None:
        # one error with every unsupported op, not just the first one
        unsupported = set()
        for node in self.graph.nodes:
            if node.domain not in ("", "ai.onnx"):
                unsupported.add(f"{node.domain}:{node.op_type}")
            elif node.op_type not in CONVERTERS:
                unsupported.add(node.op_type)
        if unsupported:
            raise UnsupportedOpsError(self.proto.path, unsupported)

    def add_initializers(self) -> None:
        for onnx_tensor in self.graph.initializers:
            if onnx_tensor.data_type not in (1, 10, 11):
                self.constants[onnx_tensor.name] = onnx_tensor
                continue
            dtype = DType.from_onnx(onnx_tensor.data_type)
            if onnx_tensor.file is not None:
                buffer = HostBuffer.from_file(dtype, onnx_tensor.file, onnx_tensor.offset, onnx_tensor.nbytes)
            else:
                buffer = HostBuffer.from_bytes(onnx_tensor.read_bytes(), dtype)
            tensor = from_host_buffer(tuple(onnx_tensor.dims), buffer, label=onnx_tensor.name)
            self.tensors[onnx_tensor.name] = tensor

    def add_inputs(self) -> None:
        names = set()
        for info in self.graph.inputs:
            names.add(info.name)
            # old onnx files list the weights as graph inputs too
            if info.name in self.tensors or info.name in self.constants:
                continue
            if info.elem_type is None:
                raise ValueError(f"input {info.name!r} is not a tensor")
            shape = self.input_shapes.get(info.name, info.shape)
            if shape is None:
                raise ValueError(f"input {info.name!r} has no shape, give it with input_shapes={{{info.name!r}: ...}}")
            for dim in shape:
                if not isinstance(dim, int):
                    raise ValueError(f"input {info.name!r} has the symbolic dim {dim!r} in {info.shape}, give its shape with input_shapes")
            tensor = Tensor(shape, DType.from_onnx(info.elem_type), label=info.name)
            self.tensors[info.name] = tensor
            self.inputs.append(info.name)
        for name in self.input_shapes:
            if name not in names:
                raise ValueError(f"input_shapes has {name!r}, but the model's inputs are {self.inputs}")

    def onnx_shapes(self) -> dict[str, list[int | str | None]]:
        # the shapes onnx stores for intermediate values and outputs, every computed shape is checked against them
        shapes = {}
        for info in self.graph.value_info + self.graph.outputs:
            if info.shape is not None:
                shapes[info.name] = info.shape
        return shapes

    def tensor(self, name: str) -> Tensor:
        if name not in self.tensors:
            raise ValueError(f"value {name!r} is not a float tensor produced by the graph")
        return self.tensors[name]

    def constant_ints(self, name: str) -> list[int]:
        if name not in self.constants:
            raise NotImplementedError(f"value {name!r} must be a constant stored in the file, computed values are not supported")
        return self.constants[name].read_values()


def _check_shape(node: OnnxNode, shape: tuple[int, ...], expected: list[int | str | None]) -> None:
    # symbolic or unknown dims in the onnx shape are not checked
    same = len(shape) == len(expected)
    if same:
        for size, expected_size in zip(shape, expected, strict=True):
            if isinstance(expected_size, int) and size != expected_size:
                same = False
    if not same:
        raise ValueError(f"node {node.name!r} ({node.op_type}): ostrich computed the shape {shape}, onnx says {expected}")


def _not_supported(node: OnnxNode, what: str) -> NotImplementedError:
    return NotImplementedError(f"node {node.name!r} ({node.op_type}): {what} is not supported yet")


def _normalize_axis(axis: int, ndim: int) -> int:
    if axis < 0:
        return axis + ndim
    return axis


# ---------- padding of conv and pooling


def _padding(node: OnnxNode, input_shape: tuple[int, ...], kernel_shape: list[int], strides: list[int], dilations: list[int]) -> int:
    # ostrich has one symmetric padding for both spatial dims, onnx has one per side
    auto_pad = node.attributes.get("auto_pad", "NOTSET")
    if auto_pad == "VALID":
        return 0
    if auto_pad in ("SAME_UPPER", "SAME_LOWER"):
        pads = []
        for size, kernel, stride, dilation in zip(input_shape[2:], kernel_shape, strides, dilations, strict=True):
            output_size = math.ceil(size / stride)
            total = max((output_size - 1) * stride + (kernel - 1) * dilation + 1 - size, 0)
            if total % 2 != 0:
                raise _not_supported(node, f"auto_pad={auto_pad} with odd total padding {total}")
            pads.append(total // 2)
    else:
        pads = node.attributes.get("pads", [0] * 2 * len(kernel_shape))
    for pad in pads:
        if pad != pads[0]:
            raise _not_supported(node, f"asymmetric padding {pads}")
    return pads[0]


def _same_value(node: OnnxNode, name: str, values: list[int]) -> int:
    for value in values:
        if value != values[0]:
            raise _not_supported(node, f"different {name} per dim {values}")
    return values[0]


# ---------- converters: each one builds the ostrich tensor for one onnx node


def _convert_binary(node: OnnxNode, importer: _Importer, op: str) -> Tensor:
    a = importer.tensor(node.inputs[0])
    b = importer.tensor(node.inputs[1])
    if importer.opset < 7:
        b = _legacy_broadcast(node, a, b)
    if op == "Add":
        return a + b
    if op == "Sub":
        return a - b
    if op == "Mul":
        return a * b
    return a / b


def _legacy_broadcast(node: OnnxNode, a: Tensor, b: Tensor) -> Tensor:
    # before opset 7 broadcasting is explicit: without broadcast=1 both shapes are equal,
    # with broadcast=1 the dims of b match the dims of a starting at axis (by default the last ones),
    # e.g. a (1, 2, 2), b (2,), axis=1: b goes along dim 1, one value per row, not per column,
    # so b gets trailing 1s and the usual broadcasting (which aligns the last dims) does the rest
    if not node.attributes.get("broadcast", 0):
        if a.shape != b.shape:
            raise ValueError(f"node {node.name!r} ({node.op_type}): shapes {a.shape} and {b.shape} differ without broadcast=1")
        return b
    axis = _normalize_axis(node.attributes.get("axis", len(a.shape) - len(b.shape)), len(a.shape))
    matched = a.shape[axis : axis + len(b.shape)]
    fits = axis >= 0 and len(matched) == len(b.shape)
    if not fits or any(size_b not in (size_a, 1) for size_a, size_b in zip(matched, b.shape, strict=True)):
        raise ValueError(f"node {node.name!r} ({node.op_type}): {b.shape} doesn't match {a.shape} at axis {axis}")
    trailing = len(a.shape) - axis - len(b.shape)
    if trailing == 0:
        return b
    return b.reshape(b.shape + (1,) * trailing)


def _convert_add(importer: _Importer, node: OnnxNode) -> Tensor:
    return _convert_binary(node, importer, "Add")


def _convert_sub(importer: _Importer, node: OnnxNode) -> Tensor:
    return _convert_binary(node, importer, "Sub")


def _convert_mul(importer: _Importer, node: OnnxNode) -> Tensor:
    return _convert_binary(node, importer, "Mul")


def _convert_div(importer: _Importer, node: OnnxNode) -> Tensor:
    return _convert_binary(node, importer, "Div")


def _convert_relu(importer: _Importer, node: OnnxNode) -> Tensor:
    return importer.tensor(node.inputs[0]).relu()


def _convert_exp(importer: _Importer, node: OnnxNode) -> Tensor:
    return importer.tensor(node.inputs[0]).exp()


def _convert_log(importer: _Importer, node: OnnxNode) -> Tensor:
    return importer.tensor(node.inputs[0]).log()


def _convert_sqrt(importer: _Importer, node: OnnxNode) -> Tensor:
    return importer.tensor(node.inputs[0]).sqrt()


def _convert_tanh(importer: _Importer, node: OnnxNode) -> Tensor:
    return importer.tensor(node.inputs[0]).tanh()


def _convert_matmul(importer: _Importer, node: OnnxNode) -> Tensor:
    return importer.tensor(node.inputs[0]) @ importer.tensor(node.inputs[1])


def _convert_conv(importer: _Importer, node: OnnxNode) -> Tensor:
    x = importer.tensor(node.inputs[0])
    weight = importer.tensor(node.inputs[1])
    if len(x.shape) != 4:
        raise _not_supported(node, f"a {len(x.shape) - 2}d convolution")
    if node.attributes.get("group", 1) != 1:
        raise _not_supported(node, f"group={node.attributes['group']}")
    kernel_shape = node.attributes.get("kernel_shape", list(weight.shape[2:]))
    strides = node.attributes.get("strides", [1, 1])
    dilations = node.attributes.get("dilations", [1, 1])
    _same_value(node, "kernel sizes", kernel_shape)
    if dilations != [1, 1]:
        raise _not_supported(node, f"dilations={dilations}")
    stride = _same_value(node, "strides", strides)
    padding = _padding(node, x.shape, kernel_shape, strides, dilations)

    output = conv2d(x, weight, stride, padding)
    if len(node.inputs) > 2 and node.inputs[2] != "":
        bias = importer.tensor(node.inputs[2])
        # the bias has one value per output channel, (C,) -> (C, 1, 1) broadcasts over height and width
        output = output + bias.reshape((bias.shape[0], 1, 1))
    return output


def _convert_pool(importer: _Importer, node: OnnxNode, pool: Callable[..., Tensor]) -> Tensor:
    x = importer.tensor(node.inputs[0])
    if len(x.shape) != 4:
        raise _not_supported(node, f"a {len(x.shape) - 2}d pooling")
    if node.attributes.get("ceil_mode", 0) != 0:
        raise _not_supported(node, "ceil_mode=1")
    kernel_shape = node.attributes["kernel_shape"]
    strides = node.attributes.get("strides", [1, 1])
    dilations = node.attributes.get("dilations", [1, 1])
    if dilations != [1, 1]:
        raise _not_supported(node, f"dilations={dilations}")
    kernel_size = _same_value(node, "kernel sizes", kernel_shape)
    stride = _same_value(node, "strides", strides)
    padding = _padding(node, x.shape, kernel_shape, strides, dilations)
    return pool(x, kernel_size, stride, padding)


def _convert_max_pool(importer: _Importer, node: OnnxNode) -> Tensor:
    return _convert_pool(importer, node, max_pool2d)


def _convert_average_pool(importer: _Importer, node: OnnxNode) -> Tensor:
    return _convert_pool(importer, node, avg_pool2d)


def _convert_batch_norm(importer: _Importer, node: OnnxNode) -> Tensor:
    if node.attributes.get("spatial", 1) != 1:
        raise _not_supported(node, "spatial=0")
    x, scale, bias, mean, var = [importer.tensor(name) for name in node.inputs[:5]]
    return batch_norm(x, mean, var, scale, bias, node.attributes.get("epsilon", 1e-5))


def _convert_reshape(importer: _Importer, node: OnnxNode) -> Tensor:
    x = importer.tensor(node.inputs[0])
    if importer.opset < 5:
        shape = list(node.attributes["shape"])
    else:
        shape = importer.constant_ints(node.inputs[1])
    allow_zero = node.attributes.get("allowzero", 0)

    # 0 copies the dim of the input, -1 is whatever is left
    known = 1
    unknown_axis = None
    for axis, size in enumerate(shape):
        if size == 0 and not allow_zero:
            shape[axis] = x.shape[axis]
        if shape[axis] == -1:
            unknown_axis = axis
        else:
            known *= shape[axis]
    if unknown_axis is not None:
        shape[unknown_axis] = math.prod(x.shape) // known
    return x.reshape(tuple(shape))


def _convert_flatten(importer: _Importer, node: OnnxNode) -> Tensor:
    x = importer.tensor(node.inputs[0])
    axis = _normalize_axis(node.attributes.get("axis", 1), len(x.shape))
    return x.reshape((math.prod(x.shape[:axis]), math.prod(x.shape[axis:])))


def _convert_transpose(importer: _Importer, node: OnnxNode) -> Tensor:
    x = importer.tensor(node.inputs[0])
    perm = node.attributes.get("perm", list(reversed(range(len(x.shape)))))
    return x.transpose(perm)


def _convert_softmax(importer: _Importer, node: OnnxNode) -> Tensor:
    x = importer.tensor(node.inputs[0])
    if importer.opset >= 13:
        return x.softmax(node.attributes.get("axis", -1))

    # before opset 13 softmax works on x flattened to 2d at axis, i.e. over all the dims from axis on
    axis = _normalize_axis(node.attributes.get("axis", 1), len(x.shape))
    if math.prod(x.shape[axis + 1 :]) == 1:
        return x.softmax(axis)
    flat = x.reshape((math.prod(x.shape[:axis]), math.prod(x.shape[axis:])))
    return flat.softmax(-1).reshape(x.shape)


def _convert_gemm(importer: _Importer, node: OnnxNode) -> Tensor:
    # y = alpha * a @ b + beta * c
    a = importer.tensor(node.inputs[0])
    b = importer.tensor(node.inputs[1])
    if node.attributes.get("transA", 0):
        a = a.transpose((1, 0))
    if node.attributes.get("transB", 0):
        b = b.transpose((1, 0))
    output = a @ b
    alpha = node.attributes.get("alpha", 1.0)
    if alpha != 1.0:
        output = output * alpha
    if len(node.inputs) > 2 and node.inputs[2] != "":
        c = importer.tensor(node.inputs[2])
        beta = node.attributes.get("beta", 1.0)
        if beta != 1.0:
            c = c * beta
        output = output + c
    return output


def _convert_reduce(importer: _Importer, node: OnnxNode, method: str) -> Tensor:
    x = importer.tensor(node.inputs[0])
    if "axes" in node.attributes:
        axes = node.attributes["axes"]
    elif len(node.inputs) > 1 and node.inputs[1] != "":
        axes = importer.constant_ints(node.inputs[1])
    else:
        axes = list(range(len(x.shape)))
    if len(axes) != 1:
        raise _not_supported(node, f"reducing over several axes {axes}")
    keepdims = bool(node.attributes.get("keepdims", 1))
    if method == "sum":
        return x.sum(axes[0], keepdims)
    return x.max(axes[0], keepdims)


def _convert_reduce_sum(importer: _Importer, node: OnnxNode) -> Tensor:
    return _convert_reduce(importer, node, "sum")


def _convert_reduce_max(importer: _Importer, node: OnnxNode) -> Tensor:
    return _convert_reduce(importer, node, "max")


CONVERTERS = {
    "Add": _convert_add,
    "Sub": _convert_sub,
    "Mul": _convert_mul,
    "Div": _convert_div,
    "Relu": _convert_relu,
    "Exp": _convert_exp,
    "Log": _convert_log,
    "Sqrt": _convert_sqrt,
    "Tanh": _convert_tanh,
    "MatMul": _convert_matmul,
    "Conv": _convert_conv,
    "MaxPool": _convert_max_pool,
    "AveragePool": _convert_average_pool,
    "BatchNormalization": _convert_batch_norm,
    "Reshape": _convert_reshape,
    "Flatten": _convert_flatten,
    "Transpose": _convert_transpose,
    "Softmax": _convert_softmax,
    "Gemm": _convert_gemm,
    "ReduceSum": _convert_reduce_sum,
    "ReduceMax": _convert_reduce_max,
}
