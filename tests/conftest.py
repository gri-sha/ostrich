"""helpers shared by the tests, and onnx models, downloaded into tests/models/ the first time a test needs them"""

import urllib.request
from pathlib import Path

import pytest

import ostrich as ostr


# a tensor's host_buffer and operation can be None (inputs, operation outputs, weights),
# these check which kind the test expects, so the type checker knows the value is not None
def host_buffer(tensor: ostr.Tensor) -> ostr.HostBuffer:
    assert tensor.host_buffer is not None, f"{tensor} has no host buffer, it is not a weight"
    return tensor.host_buffer


def operation(tensor: ostr.Tensor) -> ostr.ir.operation.Operation:
    assert tensor.operation is not None, f"{tensor} has no operation, it is an input or a weight"
    return tensor.operation


MODELS_FOLDER = Path(__file__).parent / "models"

# small models from the onnx model zoo, together they cover every way onnx stores weights and shapes:
#  - mnist-12: weights in packed float_data, reshape shapes in int64_data, value_info for every value
#  - squeezenet1.0-12: weights in raw_data, value_info for almost every value
#  - mobilenetv2-12: raw_data and float_data mixed, symbolic batch dim, a Constant node (tensor attribute)
#  - resnet18-v1-7: old format (ir 3, opset 8), symbolic batch dim, BatchNormalization, Gemm, Flatten
BASE = "https://github.com/onnx/models/raw/main/validated/vision/classification"
MODEL_URLS = {
    "mnist-12": BASE + "/mnist/model/mnist-12.onnx",
    "squeezenet1.0-12": BASE + "/squeezenet/model/squeezenet1.0-12.onnx",
    "mobilenetv2-12": BASE + "/mobilenet/model/mobilenetv2-12.onnx",
    "resnet18-v1-7": BASE + "/resnet/model/resnet18-v1-7.onnx",
}
MODEL_NAMES = list(MODEL_URLS)


@pytest.fixture(scope="session")
def small_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    # the path of the tiny model of onnx_models.py, built once for the whole run, the tests only read it
    # onnx is imported here and not at the top, so tests that don't need onnx run without it
    pytest.importorskip("onnx")
    from onnx_models import build_small_model

    return build_small_model(tmp_path_factory.mktemp("small"))


def model_path(name: str) -> Path:
    # name: a key of MODEL_URLS, e.g. "mnist-12"
    path = MODELS_FOLDER / f"{name}.onnx"
    if path.exists():
        return path
    MODELS_FOLDER.mkdir(exist_ok=True)
    partial = path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(MODEL_URLS[name], partial)
    except OSError as error:
        pytest.skip(f"couldn't download {name}: {error}")
    # renamed only when complete, so a cut download isn't taken for a model next time
    partial.rename(path)
    return path
