"""What is installed on this machine: GPU, CUDA libraries, tools and python packages

find("cudnn")  -> {"found": True, "version": "9.1.0", "path": ".../libcudnn.so", ...}
sys_info()     -> {name: find(name) for every component}

Every check runs once, the result is kept in _sys_info_cache.
CUDA libraries are never loaded into the process (it would clash with the copies inside torch and tensorflow),
their versions are read from the headers that nvcc compiles the generated code against.
"""

import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from typing import Any


def _run(command: list[str]) -> str | None:
    # output of a program (stdout + stderr), None if it can't be run
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    return result.stdout + result.stderr


def _search(pattern: str, text: str | None) -> str | None:
    if text is None:
        return None
    match = re.search(pattern, text)
    if match is None:
        return None
    return match.group(1)


def _not_found() -> dict[str, Any]:
    return {"found": False, "version": None, "path": None}


def _cuda_home() -> str | None:
    for variable in ["CUDA_HOME", "CUDA_PATH"]:
        if os.environ.get(variable):
            return os.environ[variable]
    nvcc = shutil.which("nvcc")
    if nvcc is not None:
        # nvcc is in <cuda home>/bin
        return os.path.dirname(os.path.dirname(os.path.realpath(nvcc)))
    if os.path.isdir("/usr/local/cuda"):
        return "/usr/local/cuda"
    return None


def _include_folders() -> list[str]:
    folders: list[str] = []
    for variable in ["CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH"]:
        for folder in os.environ.get(variable, "").split(":"):
            if folder:
                folders.append(folder)
    cuda_home = _cuda_home()
    if cuda_home is not None:
        folders.append(os.path.join(cuda_home, "include"))
    folders.append("/usr/include")
    folders.append("/usr/local/include")
    return folders


def _library_folders() -> list[str]:
    folders: list[str] = []
    for folder in os.environ.get("LD_LIBRARY_PATH", "").split(":"):
        if folder:
            folders.append(folder)
    cuda_home = _cuda_home()
    if cuda_home is not None:
        folders.append(os.path.join(cuda_home, "lib64"))
        folders.append(os.path.join(cuda_home, "lib"))
    folders.append("/usr/lib/x86_64-linux-gnu")
    folders.append("/usr/lib/aarch64-linux-gnu")
    folders.append("/usr/lib/wsl/lib")
    folders.append("/usr/lib64")
    folders.append("/usr/local/lib")
    folders.append("/usr/lib")
    return folders


def _find_file(folders: list[str], name: str) -> str | None:
    for folder in folders:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    return None


def _read_defines(header: str, names: list[str]) -> list[str] | None:
    # values of the #define NAME VALUE lines of a header, None if any of them is missing
    with open(header) as file:
        text = file.read()
    values: list[str] = []
    for name in names:
        value = _search(rf"#define\s+{name}\s+(\d+)", text)
        if value is None:
            return None
        values.append(value)
    return values


# programs


def _tool(program: str, version_pattern: str, version_flag: str = "--version") -> dict[str, Any]:
    path = shutil.which(program)
    cuda_home = _cuda_home()
    if path is None and cuda_home is not None and os.path.isfile(os.path.join(cuda_home, "bin", program)):
        path = os.path.join(cuda_home, "bin", program)
    if path is None:
        return _not_found()
    version = _search(version_pattern, _run([path, version_flag]))
    return {"found": True, "version": version, "path": path}


def _nvcc() -> dict[str, Any]:
    info = _tool("nvcc", r"release ([\d.]+)")
    info["cuda_home"] = _cuda_home()
    return info


# python packages


def _package(names: list[str]) -> dict[str, Any]:
    # a package can be published under several names, e.g. onnxruntime and onnxruntime-gpu
    for name in names:
        try:
            return {"found": True, "version": importlib.metadata.version(name), "path": None}
        except importlib.metadata.PackageNotFoundError:
            pass
    return _not_found()


# machine


def _ostrich() -> dict[str, Any]:
    return {
        "found": True,
        "version": importlib.metadata.version("ostrich"),
        "path": os.path.dirname(os.path.abspath(__file__)),
    }


def _os() -> dict[str, Any]:
    machine = platform.machine()
    if platform.system() == "Darwin":
        return {"found": True, "version": platform.mac_ver()[0], "path": None, "name": "macOS", "machine": machine}
    if platform.system() == "Linux":
        try:
            release = platform.freedesktop_os_release()
            return {"found": True, "version": release.get("VERSION_ID"), "path": None, "name": release.get("NAME"), "machine": machine}
        except OSError:
            pass
    return {"found": True, "version": platform.release(), "path": None, "name": platform.system(), "machine": machine}


def _python() -> dict[str, Any]:
    return {"found": True, "version": platform.python_version(), "path": sys.executable}


def _gpu() -> dict[str, Any]:
    if shutil.which("nvidia-smi") is None:
        return {"found": False, "version": None, "path": None, "devices": []}
    output = _run(["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader"])
    devices: list[dict[str, str]] = []
    if output is not None:
        for line in output.splitlines():
            if not line.strip():
                continue
            name, compute_capability, memory = [part.strip() for part in line.split(",")]
            devices.append({"name": name, "compute_capability": compute_capability, "memory": memory})
    return {"found": len(devices) > 0, "version": None, "path": None, "devices": devices}


# CUDA libraries


def _cuda_driver() -> dict[str, Any]:
    path = _find_file(_library_folders(), "libcuda.so.1")
    if path is None or shutil.which("nvidia-smi") is None:
        return {"found": False, "version": None, "path": path, "max_cuda_version": None}
    version = _search(r"(\S+)", _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]))
    # the newest CUDA version this driver can run
    max_cuda_version = _search(r"CUDA Version:\s*([\d.]+)", _run(["nvidia-smi"]))
    return {"found": True, "version": version, "path": path, "max_cuda_version": max_cuda_version}


def _cuda_library(header_name: str, library_name: str, read_version: Callable[[str], str | None]) -> dict[str, Any]:
    # found only if both are there: nvcc needs the header to compile and the library to link
    header = _find_file(_include_folders(), header_name)
    library = _find_file(_library_folders(), library_name)
    version = None
    if header is not None:
        version = read_version(header)
    return {"found": header is not None and library is not None, "version": version, "path": library, "header": header}


def _cuda_runtime_version(header: str) -> str | None:
    # e.g. 12040 means 12.4
    values = _read_defines(header, ["CUDART_VERSION"])
    if values is None:
        return None
    number = int(values[0])
    return f"{number // 1000}.{number % 1000 // 10}"


def _cublas_version(header: str) -> str | None:
    # cublasLt.h has no version, cublas_api.h next to it has
    api_header = os.path.join(os.path.dirname(header), "cublas_api.h")
    if not os.path.isfile(api_header):
        return None
    parts = _read_defines(api_header, ["CUBLAS_VER_MAJOR", "CUBLAS_VER_MINOR", "CUBLAS_VER_PATCH"])
    if parts is None:
        return None
    return ".".join(parts)


def _cudnn_version(header: str) -> str | None:
    parts = _read_defines(header, ["CUDNN_MAJOR", "CUDNN_MINOR", "CUDNN_PATCHLEVEL"])
    if parts is None:
        return None
    return ".".join(parts)


def _nvrtc_version(header: str) -> str | None:
    # nvrtc.h has no version, nvrtc comes with the toolkit, so it has the version of nvcc
    return find("nvcc")["version"]


def _cudnn_frontend() -> dict[str, Any]:
    # header only library, nothing to link
    header = _find_file(_include_folders(), "cudnn_frontend_version.h")
    if header is None:
        return _not_found()
    parts = _read_defines(header, ["CUDNN_FRONTEND_MAJOR_VERSION", "CUDNN_FRONTEND_MINOR_VERSION", "CUDNN_FRONTEND_PATCH_VERSION"])
    version = None if parts is None else ".".join(parts)
    return {"found": True, "version": version, "path": os.path.dirname(header)}


_CHECKS: dict[str, Callable[[], dict[str, Any]]] = {
    # machine
    "ostrich": _ostrich,
    "os": _os,
    "python": _python,
    # GPU and CUDA libraries
    "gpu": _gpu,
    "cuda_driver": _cuda_driver,
    "cuda_runtime": lambda: _cuda_library("cuda_runtime_api.h", "libcudart.so", _cuda_runtime_version),
    "cublaslt": lambda: _cuda_library("cublasLt.h", "libcublasLt.so", _cublas_version),
    "cudnn": lambda: _cuda_library("cudnn_version.h", "libcudnn.so", _cudnn_version),
    "cudnn_frontend": _cudnn_frontend,
    "nvrtc": lambda: _cuda_library("nvrtc.h", "libnvrtc.so", _nvrtc_version),
    # programs
    "nvcc": _nvcc,
    "host_compiler": lambda: _tool("g++", r"(\d+\.\d+\.\d+)"),
    "nvidia_smi": lambda: _tool("nvidia-smi", r"DRIVER version\s*:\s*([\d.]+)"),
    "nsys": lambda: _tool("nsys", r"version ([\w.\-]+)"),
    "ncu": lambda: _tool("ncu", r"Version ([\w.\-]+)"),
    "compute_sanitizer": lambda: _tool("compute-sanitizer", r"Version ([\w.\-]+)"),
    "graphviz_dot": lambda: _tool("dot", r"version ([\d.]+)", version_flag="-V"),
    # python packages
    "graphviz": lambda: _package(["graphviz"]),
    "numpy": lambda: _package(["numpy"]),
    "torch": lambda: _package(["torch"]),
    "tensorflow": lambda: _package(["tensorflow", "tensorflow-cpu"]),
    "onnx": lambda: _package(["onnx"]),
    "onnxruntime": lambda: _package(["onnxruntime-gpu", "onnxruntime"]),
    "tf2onnx": lambda: _package(["tf2onnx"]),
}

_sys_info_cache: dict[str, dict[str, Any]] = {}


def find(name: str) -> dict[str, Any]:
    if name not in _CHECKS:
        raise ValueError(f"unknown component {name!r}, known ones: {', '.join(_CHECKS)}")
    if name not in _sys_info_cache:
        _sys_info_cache[name] = _CHECKS[name]()
    return _sys_info_cache[name]


def sys_info() -> dict[str, dict[str, Any]]:
    # everything ostrich knows about the machine, e.g. to save next to benchmark results
    info: dict[str, dict[str, Any]] = {}
    for name in _CHECKS:
        info[name] = find(name)
    return info


if __name__ == "__main__":
    print(json.dumps(sys_info(), indent=2))
