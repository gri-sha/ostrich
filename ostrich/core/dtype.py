import ctypes
from enum import Enum

from ostrich.system import find


class DType(Enum):
    float64 = "float64"
    float32 = "float32"
    float16 = "float16"

    def to_ctypes(self):
        return _CTYPES_DTYPES[self]

    def to_struct(self):
        return _STRUCT_FORMATS[self]

    def to_python(self):
        return _PYTHON_DTYPES[self]

    @staticmethod
    def from_python(python_type):
        for dtype, mapped in _PYTHON_DTYPES.items():
            if mapped == python_type:
                return dtype
        raise TypeError(f"unsupported python type: {python_type}")

    def to_numpy(self):
        _require("numpy")
        return _NUMPY_DTYPES[self]

    @staticmethod
    def from_numpy(numpy_dtype):
        _require("numpy")
        for dtype, mapped in _NUMPY_DTYPES.items():
            if mapped == numpy_dtype:
                return dtype
        raise TypeError(f"unsupported numpy dtype: {numpy_dtype}")

    def to_torch(self):
        _require("torch")
        return _TORCH_DTYPES[self]

    @staticmethod
    def from_torch(torch_dtype):
        _require("torch")
        for dtype, mapped in _TORCH_DTYPES.items():
            if mapped == torch_dtype:
                return dtype
        raise TypeError(f"unsupported torch dtype: {torch_dtype}")


def _require(package):
    if not find(package)["found"]:
        raise RuntimeError(f"{package} is not installed: uv add {package}")


# ctypes has no half precision type, float16 values are stored as their raw 16 bits
# https://docs.python.org/3/library/ctypes.html#fundamental-data-types
_CTYPES_DTYPES = {
    DType.float64: ctypes.c_double,
    DType.float32: ctypes.c_float,
    DType.float16: ctypes.c_uint16,
}

# formats of the struct module, used to convert python floats to raw bytes
# https://docs.python.org/3/library/struct.html#byte-order-size-and-alignment
_STRUCT_FORMATS = {
    DType.float64: "d",
    DType.float32: "f",
    DType.float16: "e",
}

_PYTHON_DTYPES = {
    DType.float64: float,
}

_NUMPY_DTYPES = {}
if find("numpy")["found"]:
    import numpy as np

    _NUMPY_DTYPES = {
        DType.float64: np.float64,
        DType.float32: np.float32,
        DType.float16: np.float16,
    }

_TORCH_DTYPES = {}
if find("torch")["found"]:
    import torch

    _TORCH_DTYPES = {
        DType.float64: torch.float64,
        DType.float32: torch.float32,
        DType.float16: torch.float16,
    }
