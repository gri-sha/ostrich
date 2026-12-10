"""The GPU and the CUDA libraries: found by loading them, the version is asked from the library itself"""

import ctypes
from collections.abc import Callable
from typing import Any

# the module and not its names: the tests replace loading._libraries with an empty dict
from ostrich.sys import loading
from ostrich.sys.programs import _run, _search


def _call(function: Any, *arguments: Any) -> None:
    # the CUDA libraries return 0 on success and an error number otherwise
    status = function(*arguments)
    if status != 0:
        raise RuntimeError(f"{function.__name__} failed with error {status}")


def _cuda_version(number: int) -> str:
    # CUDA writes versions as numbers, e.g. 12040 means 12.4
    return f"{number // 1000}.{number % 1000 // 10}"


def _gpu() -> dict[str, Any]:
    # the GPUs the driver sees, asked from the driver itself, nvidia-smi is not needed
    devices: list[dict[str, str]] = []
    try:
        cuda = loading.load("cuda_driver")
        _call(cuda.cuInit, 0)
        count = ctypes.c_int()
        _call(cuda.cuDeviceGetCount, ctypes.byref(count))
        for index in range(count.value):
            device = ctypes.c_int()
            _call(cuda.cuDeviceGet, ctypes.byref(device), index)
            name = ctypes.create_string_buffer(256)
            _call(cuda.cuDeviceGetName, name, 256, device)
            major, minor = ctypes.c_int(), ctypes.c_int()
            _call(cuda.cuDeviceGetAttribute, ctypes.byref(major), 75, device)  # 75: compute capability major
            _call(cuda.cuDeviceGetAttribute, ctypes.byref(minor), 76, device)  # 76: compute capability minor
            memory = ctypes.c_size_t()
            _call(cuda.cuDeviceTotalMem_v2, ctypes.byref(memory), device)
            compute_capability = f"{major.value}.{minor.value}"
            devices.append({"name": name.value.decode(), "compute_capability": compute_capability, "memory": f"{memory.value // 2**20} MiB"})
    except (OSError, RuntimeError, AttributeError) as error:
        return {"found": False, "version": None, "path": None, "devices": [], "error": str(error)}
    if not devices:
        return {"found": False, "version": None, "path": None, "devices": [], "error": "the driver sees no GPU"}
    return {"found": True, "version": None, "path": None, "devices": devices}


def _library(name: str, read_version: Callable[[ctypes.CDLL], str]) -> dict[str, Any]:
    try:
        version = read_version(loading.load(name))
    except (OSError, RuntimeError, AttributeError) as error:
        # not found, can't be loaded, or the version function is missing or failed
        return {"found": False, "version": None, "path": None, "error": str(error)}
    return {"found": True, "version": version, "path": loading._libraries[name][1]}


def _cuda_driver() -> dict[str, Any]:
    def read_version(cuda: ctypes.CDLL) -> str:
        # the newest CUDA version this driver can run, e.g. 12.4
        number = ctypes.c_int()
        _call(cuda.cuDriverGetVersion, ctypes.byref(number))
        return _cuda_version(number.value)

    info = _library("cuda_driver", read_version)
    # the driver's own version (e.g. 550.54.15) is known only to nvidia-smi
    driver_version = _search(r"(\S+)", _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]))
    return {**info, "version": driver_version, "max_cuda_version": info["version"]}


def _cuda_runtime_version(cudart: ctypes.CDLL) -> str:
    # not needed by ostrich, the driver does allocations and copies, shown for the benchmarks
    number = ctypes.c_int()
    _call(cudart.cudaRuntimeGetVersion, ctypes.byref(number))
    return _cuda_version(number.value)


def _property_version(get_property: Any) -> str:
    # cublasGetProperty and cublasLtGetProperty: 0 major, 1 minor, 2 patch
    parts = []
    for kind in range(3):
        value = ctypes.c_int()
        _call(get_property, kind, ctypes.byref(value))
        parts.append(str(value.value))
    return ".".join(parts)


def _cudnn_version(cudnn: ctypes.CDLL) -> str:
    # cuDNN 9 writes 9.1.0 as 90100
    cudnn.cudnnGetVersion.restype = ctypes.c_size_t
    number = cudnn.cudnnGetVersion()
    return f"{number // 10000}.{number % 10000 // 100}.{number % 100}"


def _nvrtc() -> dict[str, Any]:
    def read_version(nvrtc: ctypes.CDLL) -> str:
        major, minor = ctypes.c_int(), ctypes.c_int()
        _call(nvrtc.nvrtcVersion, ctypes.byref(major), ctypes.byref(minor))
        return f"{major.value}.{minor.value}"

    info = _library("nvrtc", read_version)
    info["supported_archs"] = []
    if info["found"]:
        # the GPU architectures this nvrtc compiles for, e.g. 80 for sm_80
        nvrtc = loading.load("nvrtc")
        count = ctypes.c_int()
        _call(nvrtc.nvrtcGetNumSupportedArchs, ctypes.byref(count))
        archs = (ctypes.c_int * count.value)()
        _call(nvrtc.nvrtcGetSupportedArchs, archs)
        info["supported_archs"] = list(archs)
    return info
