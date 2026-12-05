"""onnx file -> ostrich graph, the shapes are checked against onnx's own shape inference"""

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


def _check_shapes(model, path):
    inferred = _inferred_shapes(path)
    checked = 0
    for tensor in model.graph.tensors:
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
    model = load_onnx(model_path("mnist-12"))
    names = [tensor.operation.name for tensor in model.graph.operations()]
    assert names == [
        "conv2d", "add", "relu", "max_pool2d",
        "conv2d", "add", "relu", "max_pool2d",
        "reshape", "reshape", "matmul", "add",
    ]  # fmt: skip
    assert list(model.inputs) == ["Input3"]
    assert model.inputs["Input3"].shape == (1, 1, 28, 28)
    assert model.outputs["Plus214_Output_0"].shape == (1, 10)
    assert model.metadata["producer_name"] == "CNTK"
    assert model.metadata["opset"] == {"": 12}

    assert model.weights["Parameter5"].shape == (8, 1, 5, 5)
    assert model.weights["Parameter193"].shape == (16, 4, 4, 10)
    for tensor in model.weights.values():
        assert tensor.buffer.file is not None
        assert not tensor.buffer.is_loaded(), "load_onnx must not read the weights"


@pytest.mark.parametrize("name", ["mnist-12", "small"])
def test_shapes_match_onnx(name, tmp_path):
    if name == "small":
        path = build_small_model(tmp_path)
        model = load_onnx(path, input_shapes={"X": (3, 8)})
    else:
        path = model_path(name)
        model = load_onnx(path)
    _check_shapes(model, path)


@pytest.mark.parametrize("name", list(MISSING_OPS))
def test_unsupported_ops(name):
    with pytest.raises(UnsupportedOpsError) as error:
        load_onnx(model_path(name))
    assert error.value.op_types == MISSING_OPS[name]


def test_symbolic_dim(tmp_path):
    path = build_small_model(tmp_path)
    with pytest.raises(ValueError, match="batch"):
        load_onnx(path)
    model = load_onnx(path, input_shapes={"X": (3, 8)})
    # (3, 8) reshaped with [-1, 4]
    assert model.outputs["Y"].shape == (6, 4)
    with pytest.raises(ValueError, match="input_shapes"):
        load_onnx(path, input_shapes={"x": (3, 8)})


@pytest.mark.xfail(reason="GlobalAveragePool isn't in ostrich yet", raises=UnsupportedOpsError, strict=True)
def test_dynamic_batch_resnet():
    path = model_path("resnet18-v1-7")
    model = load_onnx(path, input_shapes={"data": (2, 3, 224, 224)})
    assert list(model.outputs.values())[0].shape == (2, 1000)
