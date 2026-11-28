from enum import Enum

from ostrich.core.shape import broadcast_shapes, num_elements


class OperationKind(Enum):
    ELEMENTWISE = "elementwise"
    REDUCTION = "reduction"
    MATMUL = "matmul"
    CONVOLUTION = "convolution"
    POOLING = "pooling"
    LAYOUT = "layout"


class Operation:
    name = None
    kind = None
    inputs = ()  # names of the tensor inputs, in order

    def __init__(self, label=""):
        self.label = label

    def num_inputs(self):
        return len(self.inputs)

    def parameters(self):
        # non-tensor arguments of the operation, e.g. the constant in AddConst
        return {}

    def infer_shape(self, input_shapes):
        raise NotImplementedError

    def infer_dtype(self, input_dtypes):
        first = input_dtypes[0]
        for dtype in input_dtypes:
            if dtype != first:
                raise TypeError(f"{self.name} got inputs with different dtypes: {input_dtypes}")
        return first

    def __repr__(self):
        return f"{type(self).__name__}(parameters={self.parameters()}, label={self.label!r})"


# ---------- elementwise ----------


class ElementwiseBinary(Operation):
    kind = OperationKind.ELEMENTWISE
    inputs = ("a", "b")

    def infer_shape(self, input_shapes):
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

    def __init__(self, value, label=""):
        super().__init__(label)
        self.value = value

    def parameters(self):
        return {"value": self.value}

    def infer_shape(self, input_shapes):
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

    def infer_shape(self, input_shapes):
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

    def __init__(self, eps=1e-5, label=""):
        super().__init__(label)
        self.eps = eps

    def parameters(self):
        return {"eps": self.eps}

    def infer_shape(self, input_shapes):
        # in this function we return the shape unchanged
        # but we check whether all the other inputs have the same length as the number of channels of the input tensor
        x = input_shapes[0]
        channels = x[1]
        for shape in input_shapes[1:]:
            if shape != (channels,):
                raise ValueError(f"batch_norm expects parameters of shape ({channels},), got {shape}")
        return x


# ---------- reductions ----------


class Reduction(Operation):
    kind = OperationKind.REDUCTION
    inputs = ("x",)

    def __init__(self, axis, keepdims=False, label=""):
        super().__init__(label)
        self.axis = axis
        self.keepdims = keepdims

    def parameters(self):
        return {"axis": self.axis, "keepdims": self.keepdims}

    def infer_shape(self, input_shapes):
        shape = list(input_shapes[0])
        axis = self.axis % len(shape)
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

    def infer_shape(self, input_shapes):
        a, b = input_shapes
        if a[-1] != b[-2]:
            raise ValueError(f"matmul shapes don't match: {a} @ {b}")
        batch = broadcast_shapes(a[:-2], b[:-2])
        return batch + (a[-2], b[-1])


# ---------- convolution and pooling ----------


def _window_output_size(size, kernel_size, stride, padding):
    return (size + 2 * padding - kernel_size) // stride + 1


class Conv2d(Operation):
    # inputs: x (N, C, H, W) and weight (K, C, R, R), the bias is a separate add
    name = "conv2d"
    kind = OperationKind.CONVOLUTION
    inputs = ("x", "weight")

    def __init__(self, stride=1, padding=0, label=""):
        super().__init__(label)
        self.stride = stride
        self.padding = padding

    def parameters(self):
        return {"stride": self.stride, "padding": self.padding}

    def infer_shape(self, input_shapes):
        n, c, h, w = input_shapes[0]
        k, weight_c, r, _ = input_shapes[1]
        if c != weight_c:
            raise ValueError(f"conv2d: input has {c} channels, weight expects {weight_c}")
        h_out = _window_output_size(h, r, self.stride, self.padding)
        w_out = _window_output_size(w, r, self.stride, self.padding)
        return (n, k, h_out, w_out)


class Pool2d(Operation):
    kind = OperationKind.POOLING
    inputs = ("x",)

    def __init__(self, kernel_size, stride=None, padding=0, label=""):
        super().__init__(label)
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding

    def parameters(self):
        return {"kernel_size": self.kernel_size, "stride": self.stride, "padding": self.padding}

    def infer_shape(self, input_shapes):
        n, c, h, w = input_shapes[0]
        h_out = _window_output_size(h, self.kernel_size, self.stride, self.padding)
        w_out = _window_output_size(w, self.kernel_size, self.stride, self.padding)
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

    def __init__(self, axes, label=""):
        super().__init__(label)
        self.axes = tuple(axes)

    def parameters(self):
        return {"axes": self.axes}

    def infer_shape(self, input_shapes):
        shape = input_shapes[0]
        return tuple(shape[axis] for axis in self.axes)


class Reshape(Operation):
    name = "reshape"
    kind = OperationKind.LAYOUT
    inputs = ("x",)

    def __init__(self, shape, label=""):
        super().__init__(label)
        self.shape = tuple(shape)

    def parameters(self):
        return {"shape": self.shape}

    def infer_shape(self, input_shapes):
        if num_elements(input_shapes[0]) != num_elements(self.shape):
            raise ValueError(f"reshape: can't reshape {input_shapes[0]} to {self.shape}")
        return self.shape
