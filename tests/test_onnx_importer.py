"""onnx file -> ostrich graph, the shapes are checked against onnx's own shape inference"""

import math

import pytest

onnx = pytest.importorskip("onnx")

from conftest import model_path  # noqa: E402
from onnx_models import build_small_model  # noqa: E402

from ostrich.onnx import UnsupportedOpsError, load_onnx  # noqa: E402

# ops each model uses that ostrich doesn't have yet, remove an op from here when it is added
# when a set becomes empty, move the model to test_shapes_match_onnx
MISSING_OPS = {
    "squeezenet1.0-12": {"Concat", "Dropout", "GlobalAveragePool"},
    "mobilenetv2-12": {"Clip", "Concat", "Constant", "Gather", "GlobalAveragePool", "Shape", "Unsqueeze"},
    "resnet18-v1-7": {"GlobalAveragePool"},
}


def _inferred_shapes(path):
    model = onnx.shape_inference.infer_shapes(onnx.load(path, load_external_data=False))
    shapes = {}
    for info in list(model.graph.value_info) + list(model.graph.output):
        dims = info.type.tensor_type.shape.dim
        shapes[info.name] = [dim.dim_value if dim.HasField("dim_value") else None for dim in dims]
    return shapes


def _check_shapes(graph, path):
    inferred = _inferred_shapes(path)
    checked = 0
    for tensor in graph.tensors:
        if tensor.operation is None or tensor.label not in inferred:
            continue
        expected = inferred[tensor.label]
        assert len(tensor.shape) == len(expected), tensor.label
        for size, expected_size in zip(tensor.shape, expected, strict=True):
            if expected_size is not None:
                assert size == expected_size, f"{tensor.label}: {tensor.shape} vs {expected}"
        checked += 1
    assert checked > 0


def test_mnist_graph():
    graph = load_onnx(model_path("mnist-12"))
    names = [tensor.operation.name for tensor in graph.operations()]
    assert names == [
        "conv2d", "add", "relu", "max_pool2d",
        "conv2d", "add", "relu", "max_pool2d",
        "reshape", "reshape", "matmul", "add",
    ]  # fmt: skip
    assert [tensor.label for tensor in graph.inputs()] == ["Input3"]
    assert graph.tensor("Input3").shape == (1, 1, 28, 28)
    assert graph.tensor("Input3").host_buffer is None
    assert [tensor.label for tensor in graph.outputs] == ["Plus214_Output_0"]
    assert graph.outputs[0].shape == (1, 10)

    assert len(graph.weights()) == 6
    assert graph.tensor("Parameter5").shape == (8, 1, 5, 5)
    assert graph.tensor("Parameter193").shape == (16, 4, 4, 10)
    for tensor in graph.weights():
        assert tensor.host_buffer.file is not None
        assert not tensor.host_buffer.is_loaded(), "load_onnx must not read the weights"


@pytest.mark.parametrize("name", ["mnist-12", "small"])
def test_shapes_match_onnx(name, tmp_path):
    if name == "small":
        path = build_small_model(tmp_path)
        graph = load_onnx(path, input_shapes={"X": (3, 8)})
    else:
        path = model_path(name)
        graph = load_onnx(path)
    _check_shapes(graph, path)


@pytest.mark.parametrize("name", list(MISSING_OPS))
def test_unsupported_ops(name):
    with pytest.raises(UnsupportedOpsError) as error:
        load_onnx(model_path(name))
    assert error.value.op_types == MISSING_OPS[name]


def test_symbolic_dim(tmp_path):
    path = build_small_model(tmp_path)
    with pytest.raises(ValueError, match="batch"):
        load_onnx(path)
    graph = load_onnx(path, input_shapes={"X": (3, 8)})
    # (3, 8) reshaped with [-1, 4]
    assert graph.tensor("Y").shape == (6, 4)
    with pytest.raises(ValueError, match="input_shapes"):
        load_onnx(path, input_shapes={"x": (3, 8)})


def test_inputs_as_declared(tmp_path):
    # the model declares a, b, unused and computes b - a: the graph keeps that signature
    from onnx import TensorProto, helper

    values = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [2]) for name in ("a", "b", "unused", "y")]
    graph = helper.make_graph([helper.make_node("Sub", ["b", "a"], ["y"])], "signature", values[:3], values[3:])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    onnx.save(model, tmp_path / "signature.onnx")
    graph = load_onnx(tmp_path / "signature.onnx")
    assert [tensor.label for tensor in graph.inputs()] == ["a", "b", "unused"]
    assert graph.tensor("unused").shape == (2,)


def _legacy_add_model(path, b_shape, **attributes):
    # an opset 6 Add, where broadcasting is set by the broadcast and axis attributes
    from onnx import TensorProto, helper

    bias = helper.make_tensor("B", TensorProto.FLOAT, b_shape, [10.0] * math.prod(b_shape))
    # ir version 3 also lists the weights as graph inputs
    inputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, shape) for name, shape in [("X", [1, 2, 2]), ("B", b_shape)]]
    output = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2, 2])
    node = helper.make_node("Add", ["X", "B"], ["Y"], **attributes)
    graph = helper.make_graph([node], "legacy_add", inputs, [output], initializer=[bias])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 6)])
    model.ir_version = 3
    onnx.checker.check_model(model)
    onnx.save(model, path)
    return path


def test_legacy_broadcast_axis(tmp_path):
    # x (1, 2, 2) + b (2,) at axis 1: one value of b per row, so b must become (2, 1), not stay (2,)
    graph = load_onnx(_legacy_add_model(tmp_path / "axis.onnx", [2], broadcast=1, axis=1))
    y = graph.tensor("Y")
    assert y.shape == (1, 2, 2)
    assert y.prev[1].shape == (2, 1)
    # without axis the dims of b match the last dims of x, nothing to reshape
    graph = load_onnx(_legacy_add_model(tmp_path / "last.onnx", [2], broadcast=1))
    assert graph.tensor("Y").prev[1] is graph.tensor("B")


def test_legacy_broadcast_mismatch(tmp_path):
    # b (2,) at axis 0 would match the dim of size 1
    with pytest.raises(ValueError, match="doesn't match"):
        load_onnx(_legacy_add_model(tmp_path / "bad.onnx", [2], broadcast=1, axis=0))


@pytest.mark.xfail(reason="GlobalAveragePool isn't in ostrich yet", raises=UnsupportedOpsError, strict=True)
def test_dynamic_batch_resnet():
    path = model_path("resnet18-v1-7")
    graph = load_onnx(path, input_shapes={"data": (2, 3, 224, 224)})
    assert graph.outputs[0].shape == (2, 1000)
