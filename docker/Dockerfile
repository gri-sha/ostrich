# Environment of the vast.ai machines: CUDA 13.2 with cuDNN and nvcc, the bench-cu13 packages installed in /opt/venv
# Built and published to ghcr.io/gri-sha/ostrich-bench:cu13 by .github/workflows/image.yml

# 13.2: the same CUDA version as the one torch brings in the bench-cu13 venv
# devel: nvcc and the CUDA headers, cudnn: the cuDNN library and headers
FROM nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends graphviz git rsync \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11.21 /uv /uvx /usr/local/bin/

# the venv and python live outside the repo: the repo is copied to the machine later,
# uv sync then only adds ostrich itself
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_LINK_MODE=copy
# ssh sessions do not get the variables above, login shells read this file
RUN echo "export UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_INSTALL_DIR=/opt/python UV_LINK_MODE=copy" > /etc/profile.d/uv.sh

WORKDIR /opt/ostrich
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --locked --group bench-cu13 --no-install-project \
    && uv cache clean
