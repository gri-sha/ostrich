"""What is installed on this machine: GPU, CUDA libraries, tools and python packages

find("cudnn")  -> {"found": True, "version": "9.1.0", "path": ".../libcudnn.so.9", ...}
info()         -> {name: find(name) for every component}
problems()     -> why ostrich can't compile and run here, [] if it can
load("nvrtc")  -> the library, loaded with ctypes

Every check runs once, the result is kept in _cache.

ostrich compiles kernels with nvrtc while the program runs and calls the CUDA libraries with ctypes,
so it needs only the libraries (libcuda, libnvrtc, libcublas, libcudnn), not their headers, nvcc or a C++ compiler.
A library is found by loading it, its version is asked from the library itself.
Linux only (WSL included): on other systems nothing is found.

The checks are in:
  loading.py      where the CUDA libraries are looked for and how they are loaded
  cuda.py         the GPU and the CUDA libraries
  programs.py     nvcc, nvidia-smi, the profilers, ...
  environment.py  ostrich, the os, python and the python packages
"""

import platform
from collections.abc import Callable
from typing import Any

from ostrich.sys import cuda, environment, loading, programs
from ostrich.sys.loading import load

_CHECKS: dict[str, Callable[[], dict[str, Any]]] = {
    # machine
    "ostrich": environment._ostrich,
    "os": environment._os,
    "python": environment._python,
    # GPU and CUDA libraries
    "gpu": cuda._gpu,
    "cuda_driver": cuda._cuda_driver,
    "nvrtc": cuda._nvrtc,
    "cublas": lambda: cuda._library("cublas", lambda cublas: cuda._property_version(cublas.cublasGetProperty)),
    "cublaslt": lambda: cuda._library("cublaslt", lambda cublaslt: cuda._property_version(cublaslt.cublasLtGetProperty)),
    "cudnn": lambda: cuda._library("cudnn", cuda._cudnn_version),
    "cuda_runtime": lambda: cuda._library("cuda_runtime", cuda._cuda_runtime_version),
    # programs, ostrich doesn't need nvcc or a C++ compiler, they are shown for the benchmarks
    "nvcc": programs._nvcc,
    "host_compiler": lambda: programs._tool("g++", r"(\d+\.\d+\.\d+)"),
    "nvidia_smi": lambda: programs._tool("nvidia-smi", r"DRIVER version\s*:\s*([\d.]+)"),
    "nsys": lambda: programs._tool("nsys", r"version ([\w.\-]+)"),
    "ncu": lambda: programs._tool("ncu", r"Version ([\w.\-]+)"),
    "compute_sanitizer": lambda: programs._tool("compute-sanitizer", r"Version ([\w.\-]+)"),
    "graphviz_dot": lambda: programs._tool("dot", r"version ([\d.]+)", version_flag="-V"),
    # python packages
    "graphviz": lambda: environment._package(["graphviz"]),
    "numpy": lambda: environment._package(["numpy"]),
    "torch": lambda: environment._package(["torch"]),
    "tensorflow": lambda: environment._package(["tensorflow", "tensorflow-cpu"]),
    "onnx": lambda: environment._package(["onnx"]),
    "onnxruntime": lambda: environment._package(["onnxruntime-gpu", "onnxruntime"]),
    "tf2onnx": lambda: environment._package(["tf2onnx"]),
}

_cache: dict[str, dict[str, Any]] = {}


def find(name: str) -> dict[str, Any]:
    if name not in _CHECKS:
        raise ValueError(f"unknown component {name!r}, known ones: {', '.join(_CHECKS)}")
    if name not in _cache:
        _cache[name] = _CHECKS[name]()
    return _cache[name]


def info() -> dict[str, dict[str, Any]]:
    # everything ostrich knows about the machine, e.g. to save next to benchmark results
    info: dict[str, dict[str, Any]] = {}
    for name in _CHECKS:
        info[name] = find(name)
    return info


def problems() -> list[str]:
    # what keeps ostrich from compiling and running on this machine, [] if nothing does
    if platform.system() != "Linux":
        return [f"ostrich needs Linux and an NVIDIA GPU, this is {platform.system()}"]
    messages: list[str] = []
    for name in ["cuda_driver", "gpu", "nvrtc", "cublas", "cudnn"]:
        if not find(name)["found"]:
            messages.append(f"{name}: {find(name)['error']}")
    driver, gpu, nvrtc = find("cuda_driver"), find("gpu"), find("nvrtc")
    if driver["found"] and nvrtc["found"]:
        # code compiled by nvrtc 13 can't run on a driver that supports only CUDA 12
        driver_major = int(driver["max_cuda_version"].split(".")[0])
        if int(nvrtc["version"].split(".")[0]) > driver_major:
            messages.append(
                f"nvrtc {nvrtc['version']} is newer than the driver, which runs CUDA up to {driver['max_cuda_version']}: "
                f"update the driver or use nvrtc {driver_major}"
            )
    if gpu["found"] and nvrtc["found"]:
        for device in gpu["devices"]:
            arch = int(device["compute_capability"].replace(".", ""))
            if arch not in nvrtc["supported_archs"]:
                messages.append(f"nvrtc {nvrtc['version']} can't compile for the {device['name']} (sm_{arch})")
    return messages


__all__ = ["find", "info", "problems", "load", "cuda", "environment", "loading", "programs"]
