"""onnx models for the tests, downloaded into tests/models/ the first time a test needs them"""

import urllib.request
from pathlib import Path

import pytest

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


def model_path(name):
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
