"""the messages of onnx.proto that ostrich needs, read into plain python objects

field numbers come from onnx/onnx-ml.proto:
https://github.com/onnx/onnx/blob/main/onnx/onnx-ml.proto
"""

from __future__ import annotations

import mmap
import struct
from pathlib import Path
from typing import Any

from ostrich.onnx import wire

# TensorProto.DataType: (name, struct format of one stored element)
# float16 and bfloat16 are kept as their raw 16 bits
DATA_TYPES: dict[int, tuple[str, str]] = {
    1: ("float32", "f"),
    2: ("uint8", "B"),
    3: ("int8", "b"),
    4: ("uint16", "H"),
    5: ("int16", "h"),
    6: ("int32", "i"),
    7: ("int64", "q"),
    9: ("bool", "?"),
    10: ("float16", "H"),
    11: ("float64", "d"),
    12: ("uint32", "I"),
    13: ("uint64", "Q"),
    16: ("bfloat16", "H"),
}

# AttributeProto.AttributeType
FLOAT = 1
INT = 2
STRING = 3
TENSOR = 4
GRAPH = 5
FLOATS = 6
INTS = 7
STRINGS = 8
TENSORS = 9
GRAPHS = 10

EXTERNAL = 1  # TensorProto.DataLocation


def data_type_name(data_type: int | None) -> str:
    if data_type not in DATA_TYPES:
        return f"unknown({data_type})"
    return DATA_TYPES[data_type][0]


class OnnxModel:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.ir_version = 0
        self.producer_name = ""
        self.producer_version = ""
        self.domain = ""
        self.model_version = 0
        self.doc_string = ""
        self.opset_import: dict[str, int] = {}  # domain -> version, "" is the default onnx domain
        self.metadata_props: dict[str, str] = {}
        # declared without a value: parse_model sets it, or fails for a file without a graph
        self.graph: OnnxGraph

    def __repr__(self) -> str:
        return f"OnnxModel(path={str(self.path)!r}, ir_version={self.ir_version}, opset={self.opset_import}, producer={self.producer_name!r})"


class OnnxGraph:
    def __init__(self) -> None:
        self.name = ""
        self.doc_string = ""
        self.nodes: list[OnnxNode] = []
        self.initializers: list[OnnxTensor] = []
        self.inputs: list[OnnxValueInfo] = []
        self.outputs: list[OnnxValueInfo] = []
        self.value_info: list[OnnxValueInfo] = []

    def __repr__(self) -> str:
        return f"OnnxGraph(name={self.name!r}, nodes={len(self.nodes)}, initializers={len(self.initializers)})"


class OnnxNode:
    def __init__(self) -> None:
        self.name = ""
        self.op_type = ""
        self.domain = ""
        self.doc_string = ""
        self.inputs: list[str] = []
        self.outputs: list[str] = []
        # values of different types: float, int, str, OnnxTensor, OnnxGraph or a list of one of them
        self.attributes: dict[str, Any] = {}

    def __repr__(self) -> str:
        return f"OnnxNode(op_type={self.op_type!r}, name={self.name!r}, inputs={self.inputs}, outputs={self.outputs})"


class OnnxValueInfo:
    # a graph input, output or intermediate value: its name, element type and shape
    # a dim of the shape is an int, a string for a symbolic dim like "batch_size", or None if unknown
    # elem_type and shape are None when the value is not a tensor or its shape is not given
    def __init__(self) -> None:
        self.name = ""
        self.doc_string = ""
        self.elem_type: int | None = None
        self.shape: list[int | str | None] | None = None

    def __repr__(self) -> str:
        return f"OnnxValueInfo(name={self.name!r}, elem_type={data_type_name(self.elem_type)}, shape={self.shape})"


class OnnxTensor:
    # the data stays in the file: file, offset and nbytes say where it is
    # small tensors stored as a list of numbers are converted to bytes right away and kept in data
    def __init__(self) -> None:
        self.name = ""
        self.doc_string = ""
        self.dims: list[int] = []
        self.data_type = 0
        self.file: Path | None = None
        self.offset = 0
        self.nbytes = 0
        self.data: bytes | None = None

    def is_in_file(self) -> bool:
        return self.data is None

    def read_bytes(self) -> bytes:
        if self.data is not None:
            return self.data
        if self.file is None:
            raise ValueError(f"tensor {self.name!r} has neither data nor a file")
        with open(self.file, "rb") as f:
            f.seek(self.offset)
            raw = f.read(self.nbytes)
        if len(raw) != self.nbytes:
            raise ValueError(f"tensor {self.name!r}: expected {self.nbytes} bytes at offset {self.offset} of {self.file}, got {len(raw)}")
        return raw

    def read_values(self) -> list[Any]:
        # float16 and bfloat16 come back as their raw 16 bit integers
        item_format = DATA_TYPES[self.data_type][1]
        raw = self.read_bytes()
        count = len(raw) // struct.calcsize(item_format)
        return list(struct.unpack(f"<{count}{item_format}", raw))

    def __repr__(self) -> str:
        place = f"file offset {self.offset}" if self.is_in_file() else "in memory"
        return f"OnnxTensor(name={self.name!r}, dims={self.dims}, dtype={data_type_name(self.data_type)}, nbytes={self.nbytes}, {place})"


def parse_model(path: str | Path) -> OnnxModel:
    path = Path(path)
    model = OnnxModel(path)
    graph: OnnxGraph | None = None
    with open(path, "rb") as f:
        if path.stat().st_size == 0:
            raise ValueError(f"{path} is empty")
        data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            for number, _, value, start, end in wire.iter_fields(data, 0, len(data)):
                if number == 1:
                    model.ir_version = value
                elif number == 2:
                    model.producer_name = wire.read_string(data, start, end)
                elif number == 3:
                    model.producer_version = wire.read_string(data, start, end)
                elif number == 4:
                    model.domain = wire.read_string(data, start, end)
                elif number == 5:
                    model.model_version = value
                elif number == 6:
                    model.doc_string = wire.read_string(data, start, end)
                elif number == 7:
                    graph = _parse_graph(data, start, end, path)
                elif number == 8:
                    domain, version = _parse_opset(data, start, end)
                    model.opset_import[domain] = version
                elif number == 14:
                    key, value = _parse_string_pair(data, start, end)
                    model.metadata_props[key] = value
        finally:
            data.close()
    if graph is None:
        raise ValueError(f"{path} has no graph, is it an onnx model?")
    model.graph = graph
    return model


def _parse_graph(data: mmap.mmap, start: int, end: int, path: Path) -> OnnxGraph:
    graph = OnnxGraph()
    for number, _, _, field_start, field_end in wire.iter_fields(data, start, end):
        if number == 1:
            graph.nodes.append(_parse_node(data, field_start, field_end, path))
        elif number == 2:
            graph.name = wire.read_string(data, field_start, field_end)
        elif number == 5:
            graph.initializers.append(_parse_tensor(data, field_start, field_end, path))
        elif number == 10:
            graph.doc_string = wire.read_string(data, field_start, field_end)
        elif number == 11:
            graph.inputs.append(_parse_value_info(data, field_start, field_end))
        elif number == 12:
            graph.outputs.append(_parse_value_info(data, field_start, field_end))
        elif number == 13:
            graph.value_info.append(_parse_value_info(data, field_start, field_end))
    return graph


def _parse_node(data: mmap.mmap, start: int, end: int, path: Path) -> OnnxNode:
    node = OnnxNode()
    for number, _, _, field_start, field_end in wire.iter_fields(data, start, end):
        if number == 1:
            node.inputs.append(wire.read_string(data, field_start, field_end))
        elif number == 2:
            node.outputs.append(wire.read_string(data, field_start, field_end))
        elif number == 3:
            node.name = wire.read_string(data, field_start, field_end)
        elif number == 4:
            node.op_type = wire.read_string(data, field_start, field_end)
        elif number == 5:
            name, value = _parse_attribute(data, field_start, field_end, path)
            node.attributes[name] = value
        elif number == 6:
            node.doc_string = wire.read_string(data, field_start, field_end)
        elif number == 7:
            node.domain = wire.read_string(data, field_start, field_end)
    return node


def _parse_attribute(data: mmap.mmap, start: int, end: int, path: Path) -> tuple[str, Any]:
    name = ""
    attribute_type = None
    f = None
    i = None
    s = None
    t = None
    g = None
    floats = []
    ints = []
    strings = []
    tensors = []
    graphs = []
    for number, wire_type, value, field_start, field_end in wire.iter_fields(data, start, end):
        if number == 1:
            name = wire.read_string(data, field_start, field_end)
        elif number == 2:
            f = struct.unpack("<f", value)[0]
        elif number == 3:
            i = wire.to_signed(value)
        elif number == 4:
            s = wire.read_bytes(data, field_start, field_end)
        elif number == 5:
            t = _parse_tensor(data, field_start, field_end, path)
        elif number == 6:
            g = _parse_graph(data, field_start, field_end, path)
        elif number == 7:
            wire.add_floats(floats, wire_type, value, data, field_start, field_end)
        elif number == 8:
            wire.add_ints(ints, wire_type, value, data, field_start, field_end)
        elif number == 9:
            strings.append(wire.read_bytes(data, field_start, field_end))
        elif number == 10:
            tensors.append(_parse_tensor(data, field_start, field_end, path))
        elif number == 11:
            graphs.append(_parse_graph(data, field_start, field_end, path))
        elif number == 20:
            attribute_type = value

    # very old files have no type field, then the type is the field that was set
    if attribute_type is None:
        if f is not None:
            attribute_type = FLOAT
        elif i is not None:
            attribute_type = INT
        elif s is not None:
            attribute_type = STRING
        elif t is not None:
            attribute_type = TENSOR
        elif g is not None:
            attribute_type = GRAPH
        elif floats:
            attribute_type = FLOATS
        elif ints:
            attribute_type = INTS
        elif strings:
            attribute_type = STRINGS
        elif tensors:
            attribute_type = TENSORS
        elif graphs:
            attribute_type = GRAPHS

    # protobuf leaves out fields that have their default value, e.g. i=0 or f=0.0
    if attribute_type == FLOAT:
        return name, f if f is not None else 0.0
    if attribute_type == INT:
        return name, i if i is not None else 0
    if attribute_type == STRING:
        return name, s.decode("utf-8") if s is not None else ""
    if attribute_type == TENSOR:
        return name, t
    if attribute_type == GRAPH:
        return name, g
    if attribute_type == FLOATS:
        return name, floats
    if attribute_type == INTS:
        return name, ints
    if attribute_type == STRINGS:
        return name, [item.decode("utf-8") for item in strings]
    if attribute_type == TENSORS:
        return name, tensors
    if attribute_type == GRAPHS:
        return name, graphs
    raise ValueError(f"attribute {name!r} has an unsupported type {attribute_type}")


def _parse_tensor(data: mmap.mmap, start: int, end: int, path: Path) -> OnnxTensor:
    tensor = OnnxTensor()
    chunks = []  # (start, end) of raw_data or packed float_data / double_data, normally just one
    numbers = []  # numbers written one field each, or packed integers
    location = 0
    external = {}
    for number, wire_type, value, field_start, field_end in wire.iter_fields(data, start, end):
        if number == 1:
            wire.add_ints(tensor.dims, wire_type, value, data, field_start, field_end)
        elif number == 2:
            tensor.data_type = value
        elif number == 8:
            tensor.name = wire.read_string(data, field_start, field_end)
        elif number == 12:
            tensor.doc_string = wire.read_string(data, field_start, field_end)
        elif number == 9:
            chunks.append((field_start, field_end))
        elif number == 4 or number == 10:
            # float_data and double_data, packed they are the same little endian bytes as raw_data
            if wire_type == wire.LENGTH:
                chunks.append((field_start, field_end))
            elif number == 4:
                wire.add_floats(numbers, wire_type, value, data, field_start, field_end)
            else:
                wire.add_doubles(numbers, wire_type, value, data, field_start, field_end)
        elif number == 5 or number == 7 or number == 11:
            # int32_data, int64_data, uint64_data
            wire.add_ints(numbers, wire_type, value, data, field_start, field_end)
        elif number == 13:
            key, value = _parse_string_pair(data, field_start, field_end)
            external[key] = value
        elif number == 14:
            location = value

    if location == EXTERNAL:
        tensor.file = path.parent / external["location"]
        tensor.offset = int(external.get("offset", 0))
        if "length" in external:
            tensor.nbytes = int(external["length"])
        else:
            tensor.nbytes = tensor.file.stat().st_size - tensor.offset
    elif len(chunks) == 1 and not numbers:
        tensor.file = path
        tensor.offset = chunks[0][0]
        tensor.nbytes = chunks[0][1] - chunks[0][0]
    else:
        raw = b""
        for chunk_start, chunk_end in chunks:
            raw += wire.read_bytes(data, chunk_start, chunk_end)
        if numbers:
            if tensor.data_type not in DATA_TYPES:
                raise ValueError(f"tensor {tensor.name!r} has an unsupported data type {tensor.data_type}")
            item_format = DATA_TYPES[tensor.data_type][1]
            if item_format in ("Q", "I", "H", "B"):
                # int32_data and uint64_data hold these as plain non negative integers, undo to_signed
                numbers = [item % 2**64 for item in numbers]
            raw += struct.pack(f"<{len(numbers)}{item_format}", *numbers)
        tensor.data = raw
        tensor.nbytes = len(raw)
    return tensor


def _parse_value_info(data: mmap.mmap, start: int, end: int) -> OnnxValueInfo:
    info = OnnxValueInfo()
    for number, _, _, field_start, field_end in wire.iter_fields(data, start, end):
        if number == 1:
            info.name = wire.read_string(data, field_start, field_end)
        elif number == 2:
            _parse_type(info, data, field_start, field_end)
        elif number == 3:
            info.doc_string = wire.read_string(data, field_start, field_end)
    return info


def _parse_type(info: OnnxValueInfo, data: mmap.mmap, start: int, end: int) -> None:
    # TypeProto: only tensor_type (field 1) is read, sequences and maps are left as None
    for number, _, _, field_start, field_end in wire.iter_fields(data, start, end):
        if number != 1:
            continue
        for tensor_number, _, value, shape_start, shape_end in wire.iter_fields(data, field_start, field_end):
            if tensor_number == 1:
                info.elem_type = value
            elif tensor_number == 2:
                info.shape = _parse_shape(data, shape_start, shape_end)


def _parse_shape(data: mmap.mmap, start: int, end: int) -> list[int | str | None]:
    shape = []
    for number, _, _, dim_start, dim_end in wire.iter_fields(data, start, end):
        if number != 1:
            continue
        dim = None
        for dim_number, _, value, value_start, value_end in wire.iter_fields(data, dim_start, dim_end):
            if dim_number == 1:
                dim = wire.to_signed(value)
            elif dim_number == 2:
                dim = wire.read_string(data, value_start, value_end)
        shape.append(dim)
    return shape


def _parse_opset(data: mmap.mmap, start: int, end: int) -> tuple[str, int]:
    domain = ""
    version = 0
    for number, _, value, field_start, field_end in wire.iter_fields(data, start, end):
        if number == 1:
            domain = wire.read_string(data, field_start, field_end)
        elif number == 2:
            version = value
    return domain, version


def _parse_string_pair(data: mmap.mmap, start: int, end: int) -> tuple[str, str]:
    key = ""
    value = ""
    for number, _, _, field_start, field_end in wire.iter_fields(data, start, end):
        if number == 1:
            key = wire.read_string(data, field_start, field_end)
        elif number == 2:
            value = wire.read_string(data, field_start, field_end)
    return key, value
