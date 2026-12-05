from __future__ import annotations

import ctypes
import random
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import graphviz

from ostrich.core.buffer import Buffer
from ostrich.core.dtype import DType
from ostrich.core.shape import Shape, num_elements
from ostrich.explain.render import Direction, render
from ostrich.ir import operation as op
from ostrich.ir.graph import Graph


def _flatten(value: float | list | tuple) -> tuple[Shape, list[float]]:
    # nested lists -> (shape, flat list of values), a scalar has shape ()
    if not isinstance(value, (list, tuple)):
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
    def __init__(
        self,
        data: float | list | tuple | None = None,
        dtype: DType | None = None,
        prev: Sequence[Tensor] = (),
        operation: op.Operation | None = None,
        label: str = "",
    ) -> None:
        self.buffer: Buffer | None = None
        self.shape: Shape = ()
        self.dtype = dtype if dtype is not None else DType.float32

        if data is not None:
            shape, values = _flatten(data)
            if dtype is None:
                # python float -> float64, other python types are not supported
                for value in values:
                    self.dtype = DType.from_python(type(value))
            self.shape = shape
            self.buffer = Buffer.from_values(values, self.dtype)

        self.prev = tuple(prev)
        self.operation = operation
        self.label = label

    def __repr__(self) -> str:
        return f"Tensor(shape={self.shape}, dtype={self.dtype.value}, label={self.label!r})"

    def compile(self, config):
        pass

    def compute(self):
        pass

    def convert_to(self, dtype: DType):
        pass

    @property
    def graph(self) -> Graph:
        # the graph that computes this tensor, built on each access by walking back from it
        return Graph([self])

    def display(
        self,
        direction: Direction = "down",
        path: str | Path | None = None,
        format: str = "svg",
        show_shapes: bool = True,
        show_parameters: bool = True,
        show_inputs: bool = True,
        view: bool = False,
    ) -> graphviz.Digraph:
        # renders the graph that computes this tensor, see ostrich.explain.render.render
        return render(self.graph, direction, path, format, show_shapes, show_parameters, show_inputs, view)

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


def _apply(operation: op.Operation, *inputs: Tensor) -> Tensor:
    # creates the lazy output tensor of an operation, nothing is computed
    if len(inputs) != operation.num_inputs:
        raise ValueError(f"{operation.name} expects {operation.num_inputs} inputs, got {len(inputs)}")
    output = Tensor(prev=inputs, operation=operation)
    output.shape = operation.infer_shape([tensor.shape for tensor in inputs])
    output.dtype = operation.infer_dtype([tensor.dtype for tensor in inputs])
    return output


# ---------- operations that are functions, not methods


def conv2d(x: Tensor, weight: Tensor, stride: int = 1, padding: int = 0) -> Tensor:
    return _apply(op.Conv2d(stride, padding), x, weight)


def max_pool2d(x: Tensor, kernel_size: int, stride: int | None = None, padding: int = 0) -> Tensor:
    return _apply(op.MaxPool2d(kernel_size, stride, padding), x)


def avg_pool2d(x: Tensor, kernel_size: int, stride: int | None = None, padding: int = 0) -> Tensor:
    return _apply(op.AvgPool2d(kernel_size, stride, padding), x)


def batch_norm(x: Tensor, mean: Tensor, var: Tensor, weight: Tensor, bias: Tensor, eps: float = 1e-5) -> Tensor:
    return _apply(op.BatchNorm(eps), x, mean, var, weight, bias)


def from_buffer(shape: Shape, buffer: Buffer, label: str = "") -> Tensor:
    if num_elements(shape) != len(buffer):
        raise ValueError(f"shape {shape} needs {num_elements(shape)} values, buffer has {len(buffer)}")
    tensor = Tensor(dtype=buffer.dtype, label=label)
    tensor.shape = tuple(shape)
    tensor.buffer = buffer
    return tensor


def zeros(shape: Shape, dtype: DType = DType.float32, label: str = "") -> Tensor:
    buffer = Buffer(dtype, num_elements(shape))
    return from_buffer(shape, buffer, label)


# samples from the normal distribution N(0, 1)
def rand(shape: Shape, dtype: DType = DType.float32, label: str = "") -> Tensor:
    buffer = Buffer(dtype, num_elements(shape))
    array = buffer.load()
    # each sample is written straight into the buffer's memory, without a list of python floats
    # random.gauss is kept so that random.seed() gives the same values
    packer = struct.Struct(dtype.struct_format())
    for i in range(buffer.size):
        packer.pack_into(array, i * packer.size, random.gauss(0.0, 1.0))
    return from_buffer(shape, buffer, label)


def const(shape: Shape, value: float, dtype: DType | None = None, label: str = "") -> Tensor:
    if dtype is None:
        dtype = DType.from_python(type(value))
    # the value is converted to bytes once and the bytes are repeated, -0.0 keeps its sign
    raw = struct.pack(dtype.struct_format(), value) * num_elements(shape)
    return from_buffer(shape, Buffer.from_bytes(raw, dtype), label)


# creates a tensor from a python scalar or a nested list of scalars
def from_python(value: float | list | tuple, dtype: DType | None = None, label: str = "") -> Tensor:
    return Tensor(value, dtype, label=label)


# copies the bytes of the torch tensor into memory the ostrich tensor owns, a gpu tensor is copied to the cpu first
# torch and numpy are optional, so their tensors and arrays are typed as Any
def from_torch(torch_tensor: Any, dtype: DType | None = None, label: str = "") -> Tensor:
    # Tensor.detach(): Returns a new Tensor, detached from the current graph. The result will never require gradient.
    torch_tensor = torch_tensor.detach().cpu()
    if dtype is None:
        dtype = DType.from_torch(torch_tensor.dtype)
    # to() converts the dtype only if needed, contiguous() puts the values in row-major order (e.g. after a transpose)
    torch_tensor = torch_tensor.to(dtype.to_torch()).contiguous()
    buffer = Buffer(dtype, torch_tensor.numel())
    ctypes.memmove(buffer.address(), torch_tensor.data_ptr(), buffer.nbytes())
    return from_buffer(tuple(torch_tensor.shape), buffer, label)


# copies the bytes of the numpy array into memory the ostrich tensor owns
def from_numpy(array: Any, dtype: DType | None = None, label: str = "") -> Tensor:
    if dtype is None:
        dtype = DType.from_numpy(array.dtype)
    # astype converts the dtype (and a big-endian byte order) only if needed, tobytes copies the values in row-major order
    raw = array.astype(dtype.to_numpy(), copy=False).tobytes()
    return from_buffer(tuple(array.shape), Buffer.from_bytes(raw, dtype), label)
