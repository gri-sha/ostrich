from collections.abc import Sequence
from enum import Enum
from typing import Any, ClassVar

from ostrich.core.dtype import DType
from ostrich.core.shape import Shape, broadcast_shapes, num_elements


class OperationKind(Enum):
    ELEMENTWISE = "elementwise"
    REDUCTION = "reduction"
    MATMUL = "matmul"
    CONVOLUTION = "convolution"
    POOLING = "pooling"
    LAYOUT = "layout"


class Operation:
    # every subclass sets these, they are the same for all operations of the class
    name: ClassVar[str]
    kind: ClassVar[OperationKind]
    inputs: ClassVar[tuple[str, ...]] = ()  # names of the tensor inputs, in order

    # set by freeze(), the class value is the default for every operation
    _frozen: ClassVar[bool] = False

    def __init__(self, label: str = "") -> None:
        self.label = label

    def freeze(self) -> None:
        # called by the tensor that uses the operation: its parameters decide the output shape, so they can't change anymore,
        # subclasses set their parameters in __init__, so freezing can't happen there
        self.__dict__["_frozen"] = True

    def __setattr__(self, name: str, value: Any) -> None:
        if self._frozen and name != "label":
            raise AttributeError(f"{self.name} is part of a graph, its {name} can't change")
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        # deleting a parameter would break the graph as much as changing it
        if self._frozen:
            raise AttributeError(f"{self.name} is part of a graph, its {name} can't be deleted")
        super().__delattr__(name)

    @property
    def num_inputs(self) -> int:
        return len(self.inputs)

    def parameters(self) -> dict[str, Any]:
        # non-tensor arguments of the operation, e.g. the constant in AddConst
        return {}

    def infer_shape(self, input_shapes: list[Shape]) -> Shape:
        raise NotImplementedError

    def infer_dtype(self, input_dtypes: list[DType]) -> DType:
        first = input_dtypes[0]
        for dtype in input_dtypes:
            if dtype != first:
                raise TypeError(f"{self.name} got inputs with different dtypes: {input_dtypes}")
        return first

    def __repr__(self) -> str:
        return f"{type(self).__name__}(parameters={self.parameters()}, label={self.label!r})"


# ---------- elementwise ----------


class ElementwiseBinary(Operation):
    kind = OperationKind.ELEMENTWISE
    inputs = ("a", "b")

    def infer_shape(self, input_shapes: list[Shape]) -> Shape:
        # numpy broadcasting rules for elementwise ops
        return broadcast_shapes(input_shapes[0], input_shapes[1])


class AddElem(ElementwiseBinary):
    name = "add"


class SubElem(ElementwiseBinary):
    name = "sub"


class MultElem(ElementwiseBinary):
    name = "mul"


class DivElem(ElementwiseBinary):
    name = "div"


class ElementwiseConst(Operation):
    kind = OperationKind.ELEMENTWISE
    inputs = ("x",)

    def __init__(self, value: float, label: str = "") -> None:
        super().__init__(label)
        self.value = value

    def parameters(self) -> dict[str, Any]:
        return {"value": self.value}

    def infer_shape(self, input_shapes: list[Shape]) -> Shape:
        return input_shapes[0]


class AddConst(ElementwiseConst):
    name = "add_const"


class MultConst(ElementwiseConst):
    name = "mul_const"


class PowConst(ElementwiseConst):
    name = "pow_const"


class ElementwiseUnary(Operation):
    kind = OperationKind.ELEMENTWISE
    inputs = ("x",)

    def infer_shape(self, input_shapes: list[Shape]) -> Shape:
        return input_shapes[0]


class Exp(ElementwiseUnary):
    name = "exp"


class Log(ElementwiseUnary):
    name = "log"


class Sqrt(ElementwiseUnary):
    name = "sqrt"


class Tanh(ElementwiseUnary):
    name = "tanh"


class Relu(ElementwiseUnary):
    name = "relu"


class BatchNorm(Operation):
    # inference only, inputs: x (N, C, H, W), mean, var, weight, bias (each of shape (C,))
    name = "batch_norm"
    kind = OperationKind.ELEMENTWISE
    inputs = ("x", "mean", "var", "weight", "bias")

    def __init__(self, eps: float = 1e-5, label: str = "") -> None:
        super().__init__(label)
        self.eps = eps

    def parameters(self) -> dict[str, Any]:
        return {"eps": self.eps}

    def infer_shape(self, input_shapes: list[Shape]) -> Shape:
        # in this function we return the shape unchanged
        # but we check whether all the other inputs have the same length as the number of channels of the input tensor
        x = input_shapes[0]
        if len(x) != 4:
            raise ValueError(f"batch_norm expects an input of shape (N, C, H, W), got {x}")
        channels = x[1]
        for shape in input_shapes[1:]:
            if shape != (channels,):
                raise ValueError(f"batch_norm expects parameters of shape ({channels},), got {shape}")
        return x


# ---------- reductions ----------


class Reduction(Operation):
    kind = OperationKind.REDUCTION
    inputs = ("x",)

    def __init__(self, axis: int, keepdims: bool = False, label: str = "") -> None:
        super().__init__(label)
        self.axis = axis
        self.keepdims = keepdims

    def parameters(self) -> dict[str, Any]:
        return {"axis": self.axis, "keepdims": self.keepdims}

    def infer_shape(self, input_shapes: list[Shape]) -> Shape:
        shape = list(input_shapes[0])
        rank = len(shape)
        if not -rank <= self.axis < rank:
            raise ValueError(f"{self.name}: axis {self.axis} is out of range for shape {input_shapes[0]}")
        # a negative axis counts from the end, e.g. -1 is the last one, % turns it into the positive index
        axis = self.axis % rank
        if self.keepdims:
            shape[axis] = 1
        else:
            del shape[axis]
        return tuple(shape)


class Sum(Reduction):
    name = "sum"


class Max(Reduction):
    name = "max"


# ---------- matmul ----------


class Matmul(Operation):
    # (..., M, K) @ (..., K, N) -> (..., M, N)
    name = "matmul"
    kind = OperationKind.MATMUL
    inputs = ("a", "b")

    def infer_shape(self, input_shapes: list[Shape]) -> Shape:
        a, b = input_shapes
        if len(a) < 2 or len(b) < 2:
            raise ValueError(f"matmul needs inputs with at least 2 dimensions: {a} @ {b}")
        if a[-1] != b[-2]:
            raise ValueError(f"matmul shapes don't match: {a} @ {b}")
        batch = broadcast_shapes(a[:-2], b[:-2])
        return batch + (a[-2], b[-1])


# ---------- convolution and pooling ----------


def _window_output_size(name: str, size: int, kernel_size: int, stride: int, padding: int) -> int:
    output_size = (size + 2 * padding - kernel_size) // stride + 1
    # the formula goes to zero or below when the kernel doesn't fit in the padded input even once
    if output_size < 1:
        raise ValueError(f"{name}: kernel {kernel_size} doesn't fit in size {size} with padding {padding}")
    return output_size


def _check_window(name: str, kernel_size: int, stride: int, padding: int) -> None:
    # checked when the operation is created: a kernel of 0 makes the output larger than the input,
    # a stride of 0 divides by zero in _window_output_size
    if kernel_size < 1:
        raise ValueError(f"{name}: kernel size must be at least 1, got {kernel_size}")
    if stride < 1:
        raise ValueError(f"{name}: stride must be at least 1, got {stride}")
    if padding < 0:
        raise ValueError(f"{name}: padding must be at least 0, got {padding}")


def _check_rank_4(name: str, shape: Shape) -> None:
    if len(shape) != 4:
        raise ValueError(f"{name} expects an input of shape (N, C, H, W), got {shape}")


class Conv2d(Operation):
    # inputs: x (N, C, H, W) and weight (K, C, R, R), the bias is a separate add
    name = "conv2d"
    kind = OperationKind.CONVOLUTION
    inputs = ("x", "weight")

    def __init__(self, stride: int = 1, padding: int = 0, label: str = "") -> None:
        # the kernel size comes from the weight, it is checked in infer_shape
        _check_window("conv2d", 1, stride, padding)
        super().__init__(label)
        self.stride = stride
        self.padding = padding

    def parameters(self) -> dict[str, Any]:
        return {"stride": self.stride, "padding": self.padding}

    def infer_shape(self, input_shapes: list[Shape]) -> Shape:
        _check_rank_4("conv2d", input_shapes[0])
        if len(input_shapes[1]) != 4:
            raise ValueError(f"conv2d expects a weight of shape (K, C, R, R), got {input_shapes[1]}")
        n, c, h, w = input_shapes[0]
        k, weight_c, r, s = input_shapes[1]
        if c != weight_c:
            raise ValueError(f"conv2d: input has {c} channels, weight expects {weight_c}")
        if r != s:
            raise ValueError(f"conv2d supports only square kernels, got {r}x{s}")
        _check_window("conv2d", r, self.stride, self.padding)
        h_out = _window_output_size("conv2d", h, r, self.stride, self.padding)
        w_out = _window_output_size("conv2d", w, r, self.stride, self.padding)
        return (n, k, h_out, w_out)


class Pool2d(Operation):
    kind = OperationKind.POOLING
    inputs = ("x",)

    def __init__(self, kernel_size: int, stride: int | None = None, padding: int = 0, label: str = "") -> None:
        stride = stride if stride is not None else kernel_size
        _check_window(self.name, kernel_size, stride, padding)
        super().__init__(label)
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def parameters(self) -> dict[str, Any]:
        return {"kernel_size": self.kernel_size, "stride": self.stride, "padding": self.padding}

    def infer_shape(self, input_shapes: list[Shape]) -> Shape:
        _check_rank_4(self.name, input_shapes[0])
        n, c, h, w = input_shapes[0]
        h_out = _window_output_size(self.name, h, self.kernel_size, self.stride, self.padding)
        w_out = _window_output_size(self.name, w, self.kernel_size, self.stride, self.padding)
        return (n, c, h_out, w_out)


class MaxPool2d(Pool2d):
    name = "max_pool2d"


class AvgPool2d(Pool2d):
    name = "avg_pool2d"


# ---------- layout ----------


class Transpose(Operation):
    # axes is a permutation of the dimensions, e.g. (0, 2, 1)
    name = "transpose"
    kind = OperationKind.LAYOUT
    inputs = ("x",)

    def __init__(self, axes: Sequence[int], label: str = "") -> None:
        super().__init__(label)
        self.axes = tuple(axes)

    def parameters(self) -> dict[str, Any]:
        return {"axes": self.axes}

    def infer_shape(self, input_shapes: list[Shape]) -> Shape:
        shape = input_shapes[0]
        # every axis exactly once, this also rejects missing, repeated and out of range axes
        if sorted(self.axes) != list(range(len(shape))):
            raise ValueError(f"transpose: axes {self.axes} are not a permutation of the {len(shape)} axes of shape {shape}")
        return tuple(shape[axis] for axis in self.axes)


class Reshape(Operation):
    name = "reshape"
    kind = OperationKind.LAYOUT
    inputs = ("x",)

    def __init__(self, shape: Sequence[int], label: str = "") -> None:
        super().__init__(label)
        self.shape: Shape = tuple(shape)

    def parameters(self) -> dict[str, Any]:
        return {"shape": self.shape}

    def infer_shape(self, input_shapes: list[Shape]) -> Shape:
        # the importer already resolves onnx's -1 and 0, so every size here must be a real one
        if any(size < 0 for size in self.shape):
            raise ValueError(f"reshape: negative size in {self.shape}")
        if num_elements(input_shapes[0]) != num_elements(self.shape):
            raise ValueError(f"reshape: can't reshape {input_shapes[0]} to {self.shape}")
        return self.shape
