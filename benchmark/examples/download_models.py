"""Downloads the model for the example notebooks to benchmark/examples/models/

uv run python benchmark/examples/download_models.py
"""

import urllib.request
from pathlib import Path

MODELS_FOLDER = Path(__file__).parent / "models"

# small CNN for MNIST from the ONNX model zoo
MODELS = {
    "mnist-12": "https://github.com/onnx/models/raw/main/validated/vision/classification/mnist/model/mnist-12.onnx",
}

if __name__ == "__main__":
    MODELS_FOLDER.mkdir(exist_ok=True)
    for name, url in MODELS.items():
        path = MODELS_FOLDER / f"{name}.onnx"
        urllib.request.urlretrieve(url, path)
        print(f"saved {path}")
