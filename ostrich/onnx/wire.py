"""the protobuf wire format, just enough to read onnx files

https://protobuf.dev/programming-guides/encoding/
"""

import mmap
import struct
from collections.abc import Iterator
from typing import Any

VARINT = 0
FIXED64 = 1
LENGTH = 2
FIXED32 = 5


def read_varint(data: bytes | mmap.mmap, pos: int) -> tuple[int, int]:
    # 7 bits per byte, least significant group first, the high bit says whether another byte follows
    result = 0
    shift = 0
    while True:
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if byte < 0x80:
            return result, pos
        shift += 7


def to_signed(value: int) -> int:
    # negative int64 values are written as their 64 bit two's complement
    if value >= 2**63:
        return value - 2**64
    return value


def iter_fields(data: bytes | mmap.mmap, start: int, end: int) -> Iterator[tuple[int, int, Any, int, int]]:
    # yields (number, wire_type, value, value_start, value_end)
    # value depends on wire_type, so it is typed as Any: int for VARINT, bytes for FIXED32 and FIXED64,
    # None for LENGTH, there only the position of the bytes is given, nothing is copied
    # value_start, value_end: where the value's bytes are in data, for every wire type
    pos = start
    while pos < end:
        tag, pos = read_varint(data, pos)
        number = tag >> 3
        wire_type = tag & 7
        if wire_type == VARINT:
            value_start = pos
            value, pos = read_varint(data, pos)
            yield number, wire_type, value, value_start, pos
        elif wire_type == FIXED64:
            yield number, wire_type, bytes(data[pos : pos + 8]), pos, pos + 8
            pos += 8
        elif wire_type == LENGTH:
            length, pos = read_varint(data, pos)
            yield number, wire_type, None, pos, pos + length
            pos += length
        elif wire_type == FIXED32:
            yield number, wire_type, bytes(data[pos : pos + 4]), pos, pos + 4
            pos += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire_type} at byte {pos}")


def read_string(data: bytes | mmap.mmap, start: int, end: int) -> str:
    return bytes(data[start:end]).decode("utf-8")


def read_bytes(data: bytes | mmap.mmap, start: int, end: int) -> bytes:
    return bytes(data[start:end])


# repeated numbers can be packed into one LENGTH field, or written as one field per value
# so these helpers append to a list and accept both


def add_ints(values: list[int] | list[float], wire_type: int, value: Any, data: bytes | mmap.mmap, start: int, end: int) -> None:
    if wire_type == LENGTH:
        pos = start
        while pos < end:
            item, pos = read_varint(data, pos)
            values.append(to_signed(item))
    else:
        values.append(to_signed(value))


def add_floats(values: list[float], wire_type: int, value: Any, data: bytes | mmap.mmap, start: int, end: int) -> None:
    if wire_type == LENGTH:
        count = (end - start) // 4
        values.extend(struct.unpack(f"<{count}f", data[start:end]))
    else:
        values.append(struct.unpack("<f", value)[0])


def add_doubles(values: list[float], wire_type: int, value: Any, data: bytes | mmap.mmap, start: int, end: int) -> None:
    if wire_type == LENGTH:
        count = (end - start) // 8
        values.extend(struct.unpack(f"<{count}d", data[start:end]))
    else:
        values.append(struct.unpack("<d", value)[0])
