"""ostrich: a configurable and explainable CUDA tensor graph compiler

import ostrich as ostr

x = ostr.rand((32, 128), label="x")
w = ostr.rand((128, 64), label="w")
y = (x @ w).relu()
y.display()
"""

from ostrich import system
from ostrich.core.buffer import Buffer
from ostrich.core.dtype import DType
from ostrich.core.tensor import (
    Tensor,
    avg_pool2d,
    batch_norm,
    const,
    conv2d,
    from_buffer,
    from_numpy,
    from_python,
    from_torch,
    max_pool2d,
    rand,
    zeros,
)
from ostrich.explain.render import render
from ostrich.ir.graph import Graph
from ostrich.onnx import load_onnx
from ostrich.system import sys_info

# shortcuts, so that one can write ostr.float32 instead of ostr.DType.float32
float64 = DType.float64
float32 = DType.float32
float16 = DType.float16

__all__ = [
    # tensors and their data
    "Tensor",
    "Buffer",
    "DType",
    "float64",
    "float32",
    "float16",
    # creating tensors
    "zeros",
    "rand",
    "const",
    "from_python",
    "from_numpy",
    "from_torch",
    "from_buffer",
    "load_onnx",
    # operations that are functions, the others are tensor methods and operators
    "conv2d",
    "max_pool2d",
    "avg_pool2d",
    "batch_norm",
    # graph and rendering
    "Graph",
    "render",
    # information about the machine
    "system",
    "sys_info",
]
