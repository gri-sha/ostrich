from __future__ import annotations

import ctypes
import struct
import sys
from pathlib import Path

from ostrich.core.dtype import DType

# conventions of every host buffer:
#  - values are contiguous and row-major (the last dimension changes fastest), the tensor knows the shape
#  - bytes are little-endian, like onnx files and the gpu, they are copied byte for byte from and to both
if sys.byteorder != "little":
    raise RuntimeError("ostrich supports only little-endian machines")


class HostBuffer:
    # flat, fixed size, strictly typed block of cpu (host) memory, the gpu (device) side will have its own buffers,
    # it doesn't know its shape (tensor holds it),
    # where the values come from:
    #  - from_values, from_bytes: given in code, held in memory right away
    #  - from_file: e.g. the weights of an onnx model, read from the file only on the first access,
    #    a missing or too short file fails already in from_file
    #  - HostBuffer(dtype, size): no values, zeros are allocated on the first access, e.g. zeros()
    # dtype, size, file and offset are read-only, a tensor checks them once when it takes the buffer
    # the values are fixed once the buffer is created, rewrites like constant folding rely on it,
    # graphs and their compiled versions share buffers, so a change would reach all of them:
    # load() gives a read-only view, writing into it raises TypeError,
    # address() is the raw pointer for C and cuda, it is not checked, only from_torch writes through it, before any tensor holds the buffer

    def __init__(self, dtype: DType, size: int, file: Path | None = None, offset: int = 0) -> None:
        self._dtype = dtype
        self._size = size
        self._file = file
        self._offset = offset
        self._array: ctypes.Array | None = None

    @property
    def dtype(self) -> DType:
        return self._dtype

    @property
    def size(self) -> int:
        return self._size

    @property
    def file(self) -> Path | None:
        # the file the values are read from on the first access, None if they are in memory
        return self._file

    @property
    def offset(self) -> int:
        return self._offset

    @staticmethod
    def from_values(values: list[float], dtype: DType) -> HostBuffer:
        raw = struct.pack(f"{len(values)}{dtype.struct_format()}", *values)
        return HostBuffer.from_bytes(raw, dtype)

    @staticmethod
    def from_bytes(raw: bytes | bytearray, dtype: DType) -> HostBuffer:
        # the bytes are copied, so changing a bytearray afterwards doesn't change the buffer
        item_size = ctypes.sizeof(dtype.to_ctypes())
        if len(raw) % item_size != 0:
            raise ValueError(f"{len(raw)} bytes is not a whole number of {dtype.value} values")
        buffer = HostBuffer(dtype, len(raw) // item_size)
        buffer._array = (dtype.to_ctypes() * buffer.size).from_buffer_copy(raw)
        return buffer

    @staticmethod
    def from_file(dtype: DType, path: Path, offset: int, nbytes: int) -> HostBuffer:
        # nothing is read here, but a wrong file must fail now and not at the first access
        item_size = ctypes.sizeof(dtype.to_ctypes())
        if nbytes % item_size != 0:
            raise ValueError(f"{nbytes} bytes is not a whole number of {dtype.value} values")
        file_size = path.stat().st_size
        if offset + nbytes > file_size:
            raise ValueError(f"{path} has {file_size} bytes, can't read {nbytes} bytes at offset {offset}")
        return HostBuffer(dtype, nbytes // item_size, path, offset)

    def is_loaded(self) -> bool:
        return self._array is not None

    def load(self) -> memoryview:
        # the bytes of the values, read-only, the values are read from the file or allocated on the first call
        return memoryview(self._load()).cast("B").toreadonly()

    def _load(self) -> ctypes.Array:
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
        return bytes(self._load())

    def nbytes(self) -> int:
        return self.size * ctypes.sizeof(self.dtype.to_ctypes())

    def address(self) -> int:
        # what a C function or cudaMemcpy needs
        return ctypes.addressof(self._load())

    def __len__(self) -> int:
        return self.size

    def __repr__(self) -> str:
        if self.file is not None:
            return f"HostBuffer(dtype={self.dtype.value}, size={self.size}, file={str(self.file)!r}, offset={self.offset})"
        return f"HostBuffer(dtype={self.dtype.value}, size={self.size})"
