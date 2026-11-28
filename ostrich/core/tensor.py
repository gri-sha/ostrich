import random

from ostrich.core.buffer import Buffer
from ostrich.core.dtype import DType
from ostrich.core.shape import num_elements
from ostrich.explain.render import render
from ostrich.ir import operation as op
from ostrich.ir.graph import Graph


def _flatten(value):
    # nested lists -> (shape, flat list of values), a scalar has shape ()
    if not isinstance(value, (list, tuple)):
        return (), [value]
    if len(value) == 0:
        return (0,), []

    item_shape = None
    values = []
    for item in value:
        shape, item_values = _flatten(item)
        if item_shape is None:
            item_shape = shape
        elif shape != item_shape:
            raise ValueError(f"all elements must have the same shape, got {item_shape} and {shape}")
        values.extend(item_values)
    return (len(value),) + item_shape, values


class Tensor:
    def __init__(self, data=None, dtype=None, prev=(), operation=None, label=""):
        self.buffer = None
        self.shape = ()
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

    def __repr__(self):
        return f"Tensor(shape={self.shape}, dtype={self.dtype.value}, label={self.label!r})"

    def compile(self, config):
        pass

    def compute(self):
        pass

    def convert_to(self, dtype: DType):
        pass

    def display(
        self,
        direction="down",
        path=None,
        format="svg",
        show_shapes=True,
        show_parameters=True,
        show_inputs=True,
        view=False,
    ):
        # renders the graph that computes this tensor, see ostrich.explain.render.render
        graph = Graph([self])
        return render(graph, direction, path, format, show_shapes, show_parameters, show_inputs, view)

    # ---------- arithmetic: tensor with tensor -> elementwise op, tensor with number -> const op

    def __add__(self, other):
        if isinstance(other, Tensor):
            return _apply(op.AddElem(), self, other)
        if _is_number(other):
            return _apply(op.AddConst(float(other)), self)
        return NotImplemented

    def __radd__(self, other):
        # number + tensor
        return self.__add__(other)

    def __sub__(self, other):
        if isinstance(other, Tensor):
            return _apply(op.SubElem(), self, other)
        if _is_number(other):
            return _apply(op.AddConst(-float(other)), self)
        return NotImplemented

    def __rsub__(self, other):
        # number - tensor = -tensor + number
        if _is_number(other):
            return (-self).__add__(other)
        return NotImplemented

    def __mul__(self, other):
        if isinstance(other, Tensor):
            return _apply(op.MultElem(), self, other)
        if _is_number(other):
            return _apply(op.MultConst(float(other)), self)
        return NotImplemented

    def __rmul__(self, other):
        # number * tensor
        return self.__mul__(other)

    def __truediv__(self, other):
        if isinstance(other, Tensor):
            return _apply(op.DivElem(), self, other)
        if _is_number(other):
            return _apply(op.MultConst(1.0 / float(other)), self)
        return NotImplemented

    def __rtruediv__(self, other):
        # number / tensor = number * tensor^-1
        if _is_number(other):
            return (self**-1).__mul__(other)
        return NotImplemented

    def __pow__(self, other):
        # only a number exponent, there is no elementwise pow of two tensors
        if _is_number(other):
            return _apply(op.PowConst(float(other)), self)
        return NotImplemented

    def __neg__(self):
        return _apply(op.MultConst(-1.0), self)

    def __matmul__(self, other):
        if isinstance(other, Tensor):
            return _apply(op.Matmul(), self, other)
        return NotImplemented

    def __ge__(self, other):
        raise NotImplementedError("comparisons are not supported yet")

    def __gt__(self, other):
        raise NotImplementedError("comparisons are not supported yet")

    # ---------- elementwise functions

    def exp(self):
        return _apply(op.Exp(), self)

    def log(self):
        return _apply(op.Log(), self)

    def sqrt(self):
        return _apply(op.Sqrt(), self)

    def tanh(self):
        return _apply(op.Tanh(), self)

    def relu(self):
        return _apply(op.Relu(), self)

    # ---------- reductions

    def sum(self, axis, keepdims=False):
        return _apply(op.Sum(axis, keepdims), self)

    def max(self, axis, keepdims=False):
        return _apply(op.Max(axis, keepdims), self)

    # ---------- layout

    def transpose(self, axes):
        return _apply(op.Transpose(axes), self)

    def reshape(self, shape):
        return _apply(op.Reshape(shape), self)

    # ---------- composite functions, built from the operations above

    def softmax(self, axis=-1):
        # subtracting the max doesn't change the result, but avoids overflow in exp
        shifted = self - self.max(axis, keepdims=True)
        exponents = shifted.exp()
        return exponents / exponents.sum(axis, keepdims=True)


def _is_number(value):
    # bool is a subclass of int in python, but we don't treat it as a number
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _apply(operation, *inputs):
    # creates the lazy output tensor of an operation, nothing is computed
    if len(inputs) != operation.num_inputs():
        raise ValueError(f"{operation.name} expects {operation.num_inputs()} inputs, got {len(inputs)}")
    output = Tensor(prev=inputs, operation=operation)
    output.shape = operation.infer_shape([tensor.shape for tensor in inputs])
    output.dtype = operation.infer_dtype([tensor.dtype for tensor in inputs])
    return output


# ---------- operations that are functions, not methods


def conv2d(x, weight, stride=1, padding=0):
    return _apply(op.Conv2d(stride, padding), x, weight)


def max_pool2d(x, kernel_size, stride=None, padding=0):
    return _apply(op.MaxPool2d(kernel_size, stride, padding), x)


def avg_pool2d(x, kernel_size, stride=None, padding=0):
    return _apply(op.AvgPool2d(kernel_size, stride, padding), x)


def batch_norm(x, mean, var, weight, bias, eps=1e-5):
    return _apply(op.BatchNorm(eps), x, mean, var, weight, bias)


def from_buffer(shape, buffer, label=""):
    if num_elements(shape) != len(buffer):
        raise ValueError(f"shape {shape} needs {num_elements(shape)} values, buffer has {len(buffer)}")
    tensor = Tensor(dtype=buffer.dtype, label=label)
    tensor.shape = tuple(shape)
    tensor.buffer = buffer
    return tensor


def zeros(shape, dtype=DType.float32, label=""):
    buffer = Buffer(dtype, num_elements(shape))
    return from_buffer(shape, buffer, label)


# samples from the normal distribution N(0, 1)
def rand(shape, dtype=DType.float32, label=""):
    values = [random.gauss(0.0, 1.0) for _ in range(num_elements(shape))]
    return from_buffer(shape, Buffer.from_values(values, dtype), label)


def const(shape, value, dtype=None, label=""):
    if dtype is None:
        dtype = DType.from_python(type(value))
    values = [value] * num_elements(shape)
    return from_buffer(shape, Buffer.from_values(values, dtype), label)


# creates a tensor from a python scalar or a nested list of scalars
def from_python(value, dtype=None, label=""):
    return Tensor(value, dtype, label=label)


# copies the tensor to the cpu even if it was on gpu
def from_torch(tensor, dtype=None, label=""):
    # Tensor.detach(): Returns a new Tensor, detached from the current graph. The result will never require gradient.
    tensor = tensor.detach().cpu()
    if dtype is None:
        dtype = DType.from_torch(tensor.dtype)
    return Tensor(tensor.tolist(), dtype, label=label)


# creates a tensor by copying the np array
def from_numpy(array, dtype=None, label=""):
    if dtype is None:
        dtype = DType.from_numpy(array.dtype)
    return Tensor(array.tolist(), dtype, label=label)
