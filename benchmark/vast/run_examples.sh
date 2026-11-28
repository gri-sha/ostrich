#!/usr/bin/env bash
# Runs on the vast.ai machine: executes the example notebooks, their outputs are saved in the notebooks themselves

set -euo pipefail

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"

# the image has the environment in /opt/venv, but ssh sessions do not always get the image's variables
if [ -d /opt/venv ]; then
    export UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_INSTALL_DIR=/opt/python UV_LINK_MODE=copy
fi

# everything is already installed in the image, this only adds ostrich itself
uv sync --locked --group bench-cu13
uv run python -m ostrich.system
uv run python benchmark/examples/download_models.py

for notebook in torch_compile xla onnxruntime tensorrt; do
    echo "running $notebook.ipynb"
    # --allow-errors: a failing notebook does not stop the others, its error is saved in its outputs
    uv run jupyter nbconvert --to notebook --execute --inplace --allow-errors \
        --ExecutePreprocessor.timeout=1800 "benchmark/examples/$notebook.ipynb"
done
