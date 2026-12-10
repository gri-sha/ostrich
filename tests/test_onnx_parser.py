"""the ostrich onnx parser against the onnx package: both read the same file, everything must be the same"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from conftest import MODEL_NAMES, model_path

import ostrich as ostr

onnx = pytest.importorskip("onnx")

# the onnx types, only for the type checker: when onnx is missing the tests are skipped above
if TYPE_CHECKING:
    from onnx import TensorProto, ValueInfoProto

FLOAT_TYPES = (1, 10, 11)  # float32, float16, float64


# every test that takes path runs once for each model
@pytest.fixture(params=MODEL_NAMES + ["small"])
def path(request: pytest.FixtureRequest) -> Path:
    if request.param == "small":
        return request.getfixturevalue("small_model")
    return model_path(request.param)


def _onnx_shape(value_info: ValueInfoProto) -> tuple[int | None, list[int | str | None] | None]:
    # (elem type, shape) the way ostrich stores them: a dim is a size, a symbolic name like "batch", or None if unknown
    if not value_info.type.HasField("tensor_type"):
        return None, None
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        return tensor_type.elem_type, None
    shape = []
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_value"):
            shape.append(dim.dim_value)
        elif dim.HasField("dim_param"):
            shape.append(dim.dim_param)
        else:
            shape.append(None)
    return tensor_type.elem_type, shape


def _check_value_infos(ours: list[ostr.onnx.proto.OnnxValueInfo], theirs: Sequence[ValueInfoProto]) -> None:
    assert len(ours) == len(theirs)
    for info, expected in zip(ours, theirs, strict=True):
        elem_type, shape = _onnx_shape(expected)
        assert info.name == expected.name
        assert info.elem_type == elem_type, info.name
        assert info.shape == shape, info.name


def _host_buffer(tensor: ostr.onnx.proto.OnnxTensor) -> ostr.HostBuffer:
    # the host buffer ostrich builds for a weight, lazy if the data is in a file
    dtype = ostr.DType.from_onnx(tensor.data_type)
    if tensor.is_in_file():
        assert tensor.file is not None
        return ostr.HostBuffer.from_file(dtype, tensor.file, tensor.offset, tensor.nbytes)
    assert tensor.data is not None
    return ostr.HostBuffer.from_bytes(tensor.data, dtype)


def _sample_indices(count: int) -> list[int]:
    # which of the count values of a tensor are compared: the first 10, the last 10 and 10 random ones
    indices = list(range(min(10, count))) + list(range(max(count - 10, 0), count))
    generator = random.Random(0)
    for _ in range(10):
        indices.append(generator.randrange(count))
    return indices


def _check_tensor(tensor: ostr.onnx.proto.OnnxTensor, expected: TensorProto) -> None:
    # expected is an onnx TensorProto, its values are read with numpy_helper, which also follows external data
    assert tensor.name == expected.name
    assert tensor.dims == list(expected.dims), tensor.name
    assert tensor.data_type == expected.data_type, tensor.name

    folder = None
    if expected.data_location == onnx.TensorProto.EXTERNAL:
        assert tensor.file is not None, tensor.name
        folder = str(tensor.file.parent)
    array = onnx.numpy_helper.to_array(expected, base_dir=folder or "")
    assert tensor.read_bytes() == array.tobytes(), tensor.name

    expected_values = array.ravel().tolist()
    if tensor.data_type in FLOAT_TYPES:
        values = _host_buffer(tensor).to_values()
    else:
        values = tensor.read_values()
    assert len(values) == len(expected_values), tensor.name
    if len(values) == 0:
        return
    for index in _sample_indices(len(values)):
        assert values[index] == expected_values[index], f"{tensor.name}[{index}]"


def test_metadata(path: Path):
    ours = ostr.onnx.parse_model(path)
    theirs = onnx.load(path, load_external_data=False)
    assert ours.ir_version == theirs.ir_version
    assert ours.producer_name == theirs.producer_name
    assert ours.producer_version == theirs.producer_version
    assert ours.domain == theirs.domain
    assert ours.model_version == theirs.model_version
    assert ours.doc_string == theirs.doc_string
    assert ours.opset_import == {opset.domain: opset.version for opset in theirs.opset_import}
    assert ours.metadata_props == {prop.key: prop.value for prop in theirs.metadata_props}
    assert ours.graph.name == theirs.graph.name
    assert ours.graph.doc_string == theirs.graph.doc_string


def test_graph_inputs_outputs(path: Path):
    ours = ostr.onnx.parse_model(path).graph
    theirs = onnx.load(path, load_external_data=False).graph
    _check_value_infos(ours.inputs, theirs.input)
    _check_value_infos(ours.outputs, theirs.output)


def test_value_info(path: Path):
    ours = ostr.onnx.parse_model(path).graph
    theirs = onnx.load(path, load_external_data=False).graph
    _check_value_infos(ours.value_info, theirs.value_info)


def test_nodes(path: Path):
    ours = ostr.onnx.parse_model(path).graph
    theirs = onnx.load(path, load_external_data=False).graph
    assert len(ours.nodes) == len(theirs.node)
    for node, expected in zip(ours.nodes, theirs.node, strict=True):
        assert node.op_type == expected.op_type
        assert node.name == expected.name
        assert node.domain == expected.domain
        assert node.inputs == list(expected.input), node.name
        assert node.outputs == list(expected.output), node.name
        assert list(node.attributes) == [attribute.name for attribute in expected.attribute], node.name
        for attribute in expected.attribute:
            value = node.attributes[attribute.name]
            expected_value = onnx.helper.get_attribute_value(attribute)
            if attribute.type == onnx.AttributeProto.TENSOR:
                _check_tensor(value, expected_value)
            elif attribute.type == onnx.AttributeProto.STRING:
                assert value == expected_value.decode(), f"{node.name}.{attribute.name}"
            elif attribute.type == onnx.AttributeProto.STRINGS:
                assert value == [item.decode() for item in expected_value], f"{node.name}.{attribute.name}"
            else:
                assert value == expected_value, f"{node.name}.{attribute.name}"


def test_initializers(path: Path):
    ours = ostr.onnx.parse_model(path).graph
    theirs = onnx.load(path, load_external_data=False).graph
    assert [tensor.name for tensor in ours.initializers] == [tensor.name for tensor in theirs.initializer]
    for tensor, expected in zip(ours.initializers, theirs.initializer, strict=True):
        _check_tensor(tensor, expected)


def test_weights_are_lazy(path: Path):
    for tensor in ostr.onnx.parse_model(path).graph.initializers:
        if tensor.data_type not in FLOAT_TYPES or not tensor.is_in_file():
            continue
        buffer = _host_buffer(tensor)
        assert not buffer.is_loaded()
        assert buffer.nbytes() == tensor.nbytes
        assert len(buffer) == math.prod(tensor.dims)
        assert not buffer.is_loaded()
        buffer.to_values()
        assert buffer.is_loaded()


def test_small_model_details(small_model: Path):
    # the cases built on purpose in onnx_models.py
    model = ostr.onnx.parse_model(small_model)
    tensors = {tensor.name: tensor for tensor in model.graph.initializers}

    assert tensors["shape"].read_values() == [-1, 4]
    assert model.graph.nodes[2].attributes == {"axis": -1}
    assert model.graph.inputs[0].shape == ["batch", 8]
    assert model.graph.outputs[0].shape == [None, 4]
    assert model.metadata_props == {"author": "tests", "purpose": "external data"}

    # every tensor is in the .data file, one after the other
    for tensor in tensors.values():
        assert tensor.file == small_model.parent / "small.onnx.data"
    assert _host_buffer(tensors["half"]).to_values() == [0.5, -1.25, 3.0]
    assert _host_buffer(tensors["double"]).to_values() == [1.0, -2.5, 1e-300, 7.0]
