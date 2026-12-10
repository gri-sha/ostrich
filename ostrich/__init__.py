"""ostrich: a configurable and explainable CUDA tensor graph compiler

import ostrich as ostr

x = ostr.input((32, 128), label="x")
w = ostr.rand((128, 64), label="w")
y = (x @ w).relu()
y.graph.display()
"""

# only the tensors, their data and the functions that create them are here, the rest is reached through its package:
# ostr.onnx.load(...), ostr.ir.Graph, ostr.sys.info()
from ostrich import explain, ir, onnx, sys
from ostrich.core.dtype import DType
from ostrich.core.host_buffer import HostBuffer
from ostrich.core.tensor import (
    Tensor,
    avg_pool2d,
    batch_norm,
    const,
    conv2d,
    from_host_buffer,
    from_numpy,
    from_python,
    from_torch,
    input,
    max_pool2d,
    rand,
    zeros,
)

# shortcuts, so that one can write ostr.float32 instead of ostr.DType.float32
float64 = DType.float64
float32 = DType.float32
float16 = DType.float16

__all__ = [
    # tensors and their data
    "Tensor",
    "HostBuffer",
    "DType",
    "float64",
    "float32",
    "float16",
    # creating tensors
    "input",
    "zeros",
    "rand",
    "const",
    "from_python",
    "from_numpy",
    "from_torch",
    "from_host_buffer",
    # operations that are functions, the others are tensor methods and operators
    "conv2d",
    "max_pool2d",
    "avg_pool2d",
    "batch_norm",
    # the other packages
    "explain",
    "ir",
    "onnx",
    "sys",
]
