"""ostrich: a configurable and explainable CUDA tensor graph compiler

import ostrich as ostr

x = ostr.input((32, 128), label="x")
w = ostr.rand((128, 64), label="w")
y = (x @ w).relu()
y.graph.display()
"""

from ostrich import system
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
from ostrich.explain.render import render
from ostrich.ir.compiled_graph import CompiledGraph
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
    "load_onnx",
    # operations that are functions, the others are tensor methods and operators
    "conv2d",
    "max_pool2d",
    "avg_pool2d",
    "batch_norm",
    # graph and rendering
    "Graph",
    "CompiledGraph",
    "render",
    # information about the machine
    "system",
    "sys_info",
]
