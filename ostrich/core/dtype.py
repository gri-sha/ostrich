from __future__ import annotations

import ctypes
from enum import Enum
from functools import cache
from typing import Any

from ostrich.system import find


class DType(Enum):
    float64 = "float64"
    float32 = "float32"
    float16 = "float16"

    def to_ctypes(self) -> type[ctypes._SimpleCData]:
        return _CTYPES_DTYPES[self]

    def struct_format(self) -> str:
        return _STRUCT_FORMATS[self]

    def to_python(self) -> type:
        return _PYTHON_DTYPES[self]

    @staticmethod
    def from_python(python_type: type) -> DType:
        for dtype, mapped in _PYTHON_DTYPES.items():
            if mapped == python_type:
                return dtype
        raise TypeError(f"unsupported python type: {python_type}")

    @staticmethod
    def from_onnx(data_type: int) -> DType:
        # data_type is the number of TensorProto.DataType in onnx.proto
        if data_type not in _ONNX_DTYPES:
            raise TypeError(f"unsupported onnx data type: {data_type}")
        return _ONNX_DTYPES[data_type]

    # numpy and torch are optional, so their dtypes are typed as Any
    def to_numpy(self) -> Any:
        return _numpy_dtypes()[self]

    @staticmethod
    def from_numpy(numpy_dtype: Any) -> DType:
        for dtype, mapped in _numpy_dtypes().items():
            if mapped == numpy_dtype:
                return dtype
        raise TypeError(f"unsupported numpy dtype: {numpy_dtype}")

    def to_torch(self) -> Any:
        return _torch_dtypes()[self]

    @staticmethod
    def from_torch(torch_dtype: Any) -> DType:
        for dtype, mapped in _torch_dtypes().items():
            if mapped == torch_dtype:
                return dtype
        raise TypeError(f"unsupported torch dtype: {torch_dtype}")


def _require(package: str) -> None:
    if not find(package)["found"]:
        raise RuntimeError(f"{package} is not installed: uv add {package}")


# ctypes has no half precision type, float16 values are stored as their raw 16 bits
# https://docs.python.org/3/library/ctypes.html#fundamental-data-types
_CTYPES_DTYPES: dict[DType, type[ctypes._SimpleCData]] = {
    DType.float64: ctypes.c_double,
    DType.float32: ctypes.c_float,
    DType.float16: ctypes.c_uint16,
}

# formats of the struct module, used to convert python floats to raw bytes
# https://docs.python.org/3/library/struct.html#byte-order-size-and-alignment
_STRUCT_FORMATS: dict[DType, str] = {
    DType.float64: "d",
    DType.float32: "f",
    DType.float16: "e",
}

_PYTHON_DTYPES: dict[DType, type] = {
    DType.float64: float,
}

# https://github.com/onnx/onnx/blob/main/onnx/onnx-ml.proto, TensorProto.DataType
_ONNX_DTYPES: dict[int, DType] = {
    1: DType.float32,
    10: DType.float16,
    11: DType.float64,
}

# numpy and torch are imported only on the first conversion, not when ostrich is imported:
# import torch alone takes about half a second and ~170 MiB
# @cache runs each function once and returns the same dict afterwards


@cache
def _numpy_dtypes() -> dict[DType, Any]:
    _require("numpy")
    import numpy as np

    return {
        DType.float64: np.float64,
        DType.float32: np.float32,
        DType.float16: np.float16,
    }


@cache
def _torch_dtypes() -> dict[DType, Any]:
    _require("torch")
    import torch

    return {
        DType.float64: torch.float64,
        DType.float32: torch.float32,
        DType.float16: torch.float16,
    }
