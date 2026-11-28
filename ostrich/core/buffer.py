import ctypes
import struct


class Buffer:
    # flat, fixed size, strictly typed block of cpu memory, it knows nothing about the shape

    def __init__(self, dtype, size):
        # ctypes arrays start filled with zeros
        self.dtype = dtype
        self.size = size
        self.array = (dtype.to_ctypes() * size)()

    @staticmethod
    def from_values(values, dtype):
        buffer = Buffer(dtype, len(values))
        raw = struct.pack(f"{len(values)}{dtype.to_struct()}", *values)
        ctypes.memmove(buffer.array, raw, len(raw))
        return buffer

    @staticmethod
    def from_bytes(raw, dtype):
        item_size = ctypes.sizeof(dtype.to_ctypes())
        if len(raw) % item_size != 0:
            raise ValueError(f"{len(raw)} bytes is not a whole number of {dtype.value} values")
        buffer = Buffer(dtype, len(raw) // item_size)
        ctypes.memmove(buffer.array, raw, len(raw))
        return buffer

    def to_values(self):
        return list(struct.unpack(f"{self.size}{self.dtype.to_struct()}", self.to_bytes()))

    def to_bytes(self):
        return bytes(self.array)

    def nbytes(self):
        return ctypes.sizeof(self.array)

    def address(self):
        # what a C function or cudaMemcpy needs
        return ctypes.addressof(self.array)

    def __len__(self):
        return self.size

    def __repr__(self):
        return f"Buffer(dtype={self.dtype.value}, size={self.size})"
