from __future__ import annotations

import ctypes
import random
import struct
from collections.abc import Sequence
from typing import Any

from ostrich.core.dtype import DType
from ostrich.core.host_buffer import HostBuffer
from ostrich.core.shape import Shape, check_shape, num_elements
from ostrich.ir import operation as op
from ostrich.ir.graph import Graph


def _flatten(value: float | list | tuple) -> tuple[Shape, list[float]]:
    # nested lists -> (shape, flat list of values), a scalar has shape ()
    if not isinstance(value, (list, tuple)):
        if not _is_number(value):
            raise TypeError(f"expected a number, got {value!r}")
        return (), [value]
    if len(value) == 0:
        return (0,), []

    # every item must have the same shape as the first one
    item_shape, values = _flatten(value[0])
    for item in value[1:]:
        shape, item_values = _flatten(item)
        if shape != item_shape:
            raise ValueError(f"all elements must have the same shape, got {item_shape} and {shape}")
        values.extend(item_values)
    return (len(value),) + item_shape, values


class Tensor:
    # a tensor never changes after it is created: what computes it, its shape, dtype and data are fixed,
    # they are read-only properties, only the label (a name for display) can change,
    # so a graph built from a tensor stays valid and compiled graphs can share tensors with the original
    def __init__(
        self,
        shape: Sequence[int],
        dtype: DType,
        prev: Sequence[Tensor] = (),
        operation: op.Operation | None = None,
        host_buffer: HostBuffer | None = None,
        label: str = "",
    ) -> None:
        self._shape: Shape = check_shape(shape)
        if operation is None:
            if prev:
                raise ValueError("a tensor without an operation can't have inputs")
        else:
            if host_buffer is not None:
                raise ValueError("the output of an operation has no host buffer, its values are computed")
            # the same checks as for x + y: the operation must accept prev and give this shape and dtype
            expected_shape, expected_dtype = _output_type(operation, prev)
            if (self._shape, dtype) != (expected_shape, expected_dtype):
                raise ValueError(f"{operation.name} gives {expected_dtype.value}{list(expected_shape)}, not {dtype.value}{list(self._shape)}")
        if host_buffer is not None:
            if host_buffer.dtype != dtype:
                raise ValueError(f"tensor of {dtype.value} can't hold a host buffer of {host_buffer.dtype.value}")
            if num_elements(self._shape) != len(host_buffer):
                raise ValueError(f"shape {self._shape} needs {num_elements(self._shape)} values, host buffer has {len(host_buffer)}")
        self._dtype = dtype
        self._prev = tuple(prev)
        self._operation = operation
        self._host_buffer = host_buffer
        self._graph: Graph | None = None  # built by the graph property on the first access
        self.label = label
        if operation is not None:
            # the operation's parameters decide the shape, they can't change anymore either
            operation.freeze()

    @property
    def shape(self) -> Shape:
        return self._shape

    @property
    def dtype(self) -> DType:
        return self._dtype

    @property
    def prev(self) -> tuple[Tensor, ...]:
        return self._prev

    @property
    def operation(self) -> op.Operation | None:
        return self._operation

    @property
    def host_buffer(self) -> HostBuffer | None:
        # the values of a weight in cpu memory, None for an input or the output of an operation
        return self._host_buffer

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, dtype={self.dtype.value}, label={self.label!r})"

    @property
    def graph(self) -> Graph:
        # the graph that computes this tensor, built on the first access by walking back from it,
        # the same object afterwards: the tensor can't change, so the graph stays valid
        # a property without a setter, so y.graph = x.graph is rejected
        if self._graph is None:
            self._graph = Graph([self])
        return self._graph

    def rebuild_graph(self) -> Graph:
        # drops the cached graph, with every compiled version stored in it, and builds it again
        self._graph = None
        return self.graph

    # ---------- arithmetic: tensor with tensor -> elementwise op, tensor with number -> const op

    def __add__(self, other: Tensor | float) -> Tensor:
        if isinstance(other, Tensor):
            return _apply(op.AddElem(), self, other)
        if _is_number(other):
            return _apply(op.AddConst(float(other)), self)
        return NotImplemented

    def __radd__(self, other: float) -> Tensor:
        # number + tensor
        return self.__add__(other)

    def __sub__(self, other: Tensor | float) -> Tensor:
        if isinstance(other, Tensor):
            return _apply(op.SubElem(), self, other)
        if _is_number(other):
            return _apply(op.AddConst(-float(other)), self)
        return NotImplemented

    def __rsub__(self, other: float) -> Tensor:
        # number - tensor = -tensor + number
        if _is_number(other):
            return (-self).__add__(other)
        return NotImplemented

    def __mul__(self, other: Tensor | float) -> Tensor:
        if isinstance(other, Tensor):
            return _apply(op.MultElem(), self, other)
        if _is_number(other):
            return _apply(op.MultConst(float(other)), self)
        return NotImplemented

    def __rmul__(self, other: float) -> Tensor:
        # number * tensor
        return self.__mul__(other)

    def __truediv__(self, other: Tensor | float) -> Tensor:
        if isinstance(other, Tensor):
            return _apply(op.DivElem(), self, other)
        if _is_number(other):
            return _apply(op.MultConst(1.0 / float(other)), self)
        return NotImplemented

    def __rtruediv__(self, other: float) -> Tensor:
        # number / tensor = number * tensor^-1
        if _is_number(other):
            return (self**-1).__mul__(other)
        return NotImplemented

    def __pow__(self, other: float) -> Tensor:
        # only a number exponent, there is no elementwise pow of two tensors
        if _is_number(other):
            return _apply(op.PowConst(float(other)), self)
        return NotImplemented

    def __neg__(self) -> Tensor:
        return _apply(op.MultConst(-1.0), self)

    def __matmul__(self, other: Tensor) -> Tensor:
        if isinstance(other, Tensor):
            return _apply(op.Matmul(), self, other)
        return NotImplemented

    def __ge__(self, other: Tensor | float) -> Tensor:
        raise NotImplementedError("comparisons are not supported yet")

    def __gt__(self, other: Tensor | float) -> Tensor:
        raise NotImplementedError("comparisons are not supported yet")

    # ---------- elementwise functions

    def exp(self) -> Tensor:
        return _apply(op.Exp(), self)

    def log(self) -> Tensor:
        return _apply(op.Log(), self)

    def sqrt(self) -> Tensor:
        return _apply(op.Sqrt(), self)

    def tanh(self) -> Tensor:
        return _apply(op.Tanh(), self)

    def relu(self) -> Tensor:
        return _apply(op.Relu(), self)

    # ---------- reductions

    def sum(self, axis: int, keepdims: bool = False) -> Tensor:
        return _apply(op.Sum(axis, keepdims), self)

    def max(self, axis: int, keepdims: bool = False) -> Tensor:
        return _apply(op.Max(axis, keepdims), self)

    # ---------- layout

    def transpose(self, axes: Sequence[int]) -> Tensor:
        return _apply(op.Transpose(axes), self)

    def reshape(self, shape: Sequence[int]) -> Tensor:
        return _apply(op.Reshape(shape), self)

    # ---------- composite functions, built from the operations above

    def softmax(self, axis: int = -1) -> Tensor:
        # subtracting the max doesn't change the result, but avoids overflow in exp
        shifted = self - self.max(axis, keepdims=True)
        exponents = shifted.exp()
        return exponents / exponents.sum(axis, keepdims=True)


def _is_number(value: object) -> bool:
    # bool is a subclass of int in python, but we don't treat it as a number
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _output_type(operation: op.Operation, inputs: Sequence[Tensor]) -> tuple[Shape, DType]:
    # the shape and dtype of the operation's output, raises if the inputs don't fit the operation
    if len(inputs) != operation.num_inputs:
        raise ValueError(f"{operation.name} expects {operation.num_inputs} inputs, got {len(inputs)}")
    shape = operation.infer_shape([tensor.shape for tensor in inputs])
    dtype = operation.infer_dtype([tensor.dtype for tensor in inputs])
    return shape, dtype


def _apply(operation: op.Operation, *inputs: Tensor) -> Tensor:
    # creates the lazy output tensor of an operation, nothing is computed
    # the constructor checks the inputs again, inferring a shape costs nothing next to running the graph
    shape, dtype = _output_type(operation, inputs)
    return Tensor(shape, dtype, prev=inputs, operation=operation)


# ---------- operations that are functions, not methods


def conv2d(x: Tensor, weight: Tensor, stride: int = 1, padding: int = 0) -> Tensor:
    return _apply(op.Conv2d(stride, padding), x, weight)


def max_pool2d(x: Tensor, kernel_size: int, stride: int | None = None, padding: int = 0) -> Tensor:
    return _apply(op.MaxPool2d(kernel_size, stride, padding), x)


def avg_pool2d(x: Tensor, kernel_size: int, stride: int | None = None, padding: int = 0) -> Tensor:
    return _apply(op.AvgPool2d(kernel_size, stride, padding), x)


def batch_norm(x: Tensor, mean: Tensor, var: Tensor, weight: Tensor, bias: Tensor, eps: float = 1e-5) -> Tensor:
    return _apply(op.BatchNorm(eps), x, mean, var, weight, bias)


def from_host_buffer(shape: Shape, host_buffer: HostBuffer, label: str = "") -> Tensor:
    # the constructor checks that the host buffer has as many values as the shape
    return Tensor(shape, host_buffer.dtype, host_buffer=host_buffer, label=label)


# an input of the graph: only a shape and a dtype, no values, they are given when the graph runs
# it hides python's input() only inside this file, which doesn't use it, users call it as ostr.input
def input(shape: Shape, dtype: DType = DType.float32, label: str = "") -> Tensor:
    return Tensor(shape, dtype, label=label)


def zeros(shape: Shape, dtype: DType = DType.float32, label: str = "") -> Tensor:
    buffer = HostBuffer(dtype, num_elements(shape))
    return from_host_buffer(shape, buffer, label)


# samples from the normal distribution N(0, 1)
def rand(shape: Shape, dtype: DType = DType.float32, label: str = "") -> Tensor:
    # each sample is packed straight into bytes, without a list of python floats
    # random.gauss is kept so that random.seed() gives the same values
    packer = struct.Struct(dtype.struct_format())
    count = num_elements(shape)
    raw = bytearray(count * packer.size)
    for i in range(count):
        packer.pack_into(raw, i * packer.size, random.gauss(0.0, 1.0))
    return from_host_buffer(shape, HostBuffer.from_bytes(raw, dtype), label)


def const(shape: Shape, value: float, dtype: DType | None = None, label: str = "") -> Tensor:
    if dtype is None:
        dtype = DType.from_python(type(value))
    # the value is converted to bytes once and the bytes are repeated, -0.0 keeps its sign
    raw = struct.pack(dtype.struct_format(), value) * num_elements(shape)
    return from_host_buffer(shape, HostBuffer.from_bytes(raw, dtype), label)


# creates a tensor from a python scalar or a nested list of scalars
def from_python(value: float | list | tuple, dtype: DType | None = None, label: str = "") -> Tensor:
    shape, values = _flatten(value)
    if dtype is None:
        # python floats are 64-bit
        dtype = DType.float64
    return from_host_buffer(shape, HostBuffer.from_values(values, dtype), label)


# copies the bytes of the torch tensor into memory the ostrich tensor owns, a gpu tensor is copied to the cpu first
# torch and numpy are optional, so their tensors and arrays are typed as Any
def from_torch(torch_tensor: Any, dtype: DType | None = None, label: str = "") -> Tensor:
    # Tensor.detach(): Returns a new Tensor, detached from the current graph. The result will never require gradient.
    torch_tensor = torch_tensor.detach().cpu()
    if dtype is None:
        dtype = DType.from_torch(torch_tensor.dtype)
    # to() converts the dtype only if needed, contiguous() puts the values in row-major order (e.g. after a transpose)
    torch_tensor = torch_tensor.to(dtype.to_torch()).contiguous()
    buffer = HostBuffer(dtype, torch_tensor.numel())
    ctypes.memmove(buffer.address(), torch_tensor.data_ptr(), buffer.nbytes())
    return from_host_buffer(tuple(torch_tensor.shape), buffer, label)


# copies the bytes of the numpy array into memory the ostrich tensor owns
def from_numpy(array: Any, dtype: DType | None = None, label: str = "") -> Tensor:
    if dtype is None:
        dtype = DType.from_numpy(array.dtype)
    # astype converts the dtype (and a big-endian byte order) only if needed, tobytes copies the values in row-major order
    raw = array.astype(dtype.to_numpy(), copy=False).tobytes()
    return from_host_buffer(tuple(array.shape), HostBuffer.from_bytes(raw, dtype), label)
