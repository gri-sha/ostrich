from __future__ import annotations

import ctypes
import struct
import sys
from pathlib import Path

from ostrich.core.dtype import DType

# conventions of every buffer:
#  - values are contiguous and row-major (the last dimension changes fastest), the tensor knows the shape
#  - bytes are little-endian, like onnx files and the gpu, they are copied byte for byte from and to both
if sys.byteorder != "little":
    raise RuntimeError("ostrich supports only little-endian machines")


class Buffer:
    # flat, fixed size, strictly typed block of cpu memory,
    # it doesn't know its shape (tensor holds it),
    # where the values come from:
    #  - from_values, from_bytes: given in code, held in memory right away
    #  - from_file: e.g. the weights of an onnx model, read from the file only on the first access,
    #    a missing or too short file fails already in from_file
    #  - Buffer(dtype, size): no values, zeros are allocated on the first access, e.g. zeros()

    def __init__(self, dtype: DType, size: int) -> None:
        self.dtype = dtype
        self.size = size
        self.file: Path | None = None
        self.offset = 0
        self._array: ctypes.Array | None = None

    @staticmethod
    def from_values(values: list[float], dtype: DType) -> Buffer:
        raw = struct.pack(f"{len(values)}{dtype.struct_format()}", *values)
        return Buffer.from_bytes(raw, dtype)

    @staticmethod
    def from_bytes(raw: bytes, dtype: DType) -> Buffer:
        item_size = ctypes.sizeof(dtype.to_ctypes())
        if len(raw) % item_size != 0:
            raise ValueError(f"{len(raw)} bytes is not a whole number of {dtype.value} values")
        buffer = Buffer(dtype, len(raw) // item_size)
        buffer._array = (dtype.to_ctypes() * buffer.size).from_buffer_copy(raw)
        return buffer

    @staticmethod
    def from_file(dtype: DType, path: Path, offset: int, nbytes: int) -> Buffer:
        # nothing is read here, but a wrong file must fail now and not at the first access
        item_size = ctypes.sizeof(dtype.to_ctypes())
        if nbytes % item_size != 0:
            raise ValueError(f"{nbytes} bytes is not a whole number of {dtype.value} values")
        file_size = path.stat().st_size
        if offset + nbytes > file_size:
            raise ValueError(f"{path} has {file_size} bytes, can't read {nbytes} bytes at offset {offset}")
        buffer = Buffer(dtype, nbytes // item_size)
        buffer.file = path
        buffer.offset = offset
        return buffer

    def is_loaded(self) -> bool:
        return self._array is not None

    # note that load() return the loaded array
    def load(self) -> ctypes.Array:
        if self._array is None:
            array = (self.dtype.to_ctypes() * self.size)()
            if self.file is not None:
                with open(self.file, "rb") as f:
                    f.seek(self.offset)
                    count = f.readinto(array)
                if count != self.nbytes():
                    raise ValueError(f"expected {self.nbytes()} bytes at offset {self.offset} of {self.file}, got {count}")
            self._array = array
        return self._array

    def to_values(self) -> list[float]:
        return list(struct.unpack(f"{self.size}{self.dtype.struct_format()}", self.to_bytes()))

    def to_bytes(self) -> bytes:
        return bytes(self.load())

    def nbytes(self) -> int:
        return self.size * ctypes.sizeof(self.dtype.to_ctypes())

    def address(self) -> int:
        # what a C function or cudaMemcpy needs
        return ctypes.addressof(self.load())

    def __len__(self) -> int:
        return self.size

    def __repr__(self) -> str:
        if self.file is not None:
            return f"Buffer(dtype={self.dtype.value}, size={self.size}, file={str(self.file)!r}, offset={self.offset})"
        return f"Buffer(dtype={self.dtype.value}, size={self.size})"
