"""Finding and loading the CUDA libraries, Linux only: load("nvrtc") -> the library, loaded with ctypes"""

import ctypes
import glob
import os
import platform
import shutil
import sys

# the file names of each library, newest first: CUDA 13 and 12, cuDNN 9
_FILE_NAMES = {
    "cuda_driver": ["libcuda.so.1"],
    "cuda_runtime": ["libcudart.so.13", "libcudart.so.12"],
    "nvrtc": ["libnvrtc.so.13", "libnvrtc.so.12"],
    "cublaslt": ["libcublasLt.so.13", "libcublasLt.so.12"],
    "cublas": ["libcublas.so.13", "libcublas.so.12"],
    "cudnn": ["libcudnn.so.9"],
}

_libraries: dict[str, tuple[ctypes.CDLL, str]] = {}  # name -> (library, where it was found)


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


def _wheel_folders() -> list[str]:
    # the nvidia pip wheels (installed with torch, jax, ...) put their libraries in site-packages/nvidia/<name>/lib,
    # e.g. nvidia/cuda_nvrtc/lib or nvidia/cudnn/lib, the CUDA 13 wheels all in nvidia/cu13/lib
    folders: list[str] = []
    for entry in sys.path:
        folders += sorted(glob.glob(os.path.join(entry, "nvidia", "*", "lib")))
    return folders


def _load(name: str) -> tuple[ctypes.CDLL, str]:
    # where a library is looked for, in this order:
    #  1. the nvidia pip wheels: when torch is installed these are the copies it loads,
    #     so the process has one copy of each library, not torch's and a second one
    #  2. the system linker, for a name without a folder: LD_LIBRARY_PATH, its cache (ldconfig) and the system folders
    #  3. the CUDA toolkit, if its folder is not known to the linker
    # RTLD_GLOBAL: some libraries open their parts by name later (nvrtc its builtins, cudnn its engines),
    # they find them because they are already loaded
    if platform.system() != "Linux":
        raise OSError(f"CUDA libraries are looked for only on Linux, this is {platform.system()}")
    file_names = _FILE_NAMES[name]
    for folder in _wheel_folders():
        for file_name in file_names:
            path = os.path.join(folder, file_name)
            if os.path.isfile(path):
                return ctypes.CDLL(path, mode=os.RTLD_GLOBAL), path
    for file_name in file_names:
        try:
            return ctypes.CDLL(file_name, mode=os.RTLD_GLOBAL), file_name
        except OSError:
            pass
    cuda_home = _cuda_home()
    if cuda_home is not None:
        for file_name in file_names:
            path = os.path.join(cuda_home, "lib64", file_name)
            if os.path.isfile(path):
                return ctypes.CDLL(path, mode=os.RTLD_GLOBAL), path
    raise OSError(f"none of {', '.join(file_names)} found in the nvidia pip wheels, LD_LIBRARY_PATH, the system folders or the CUDA toolkit")


def load(name: str) -> ctypes.CDLL:
    # a CUDA library, loaded once, e.g. load("nvrtc"), raises OSError if it is not found
    if name not in _libraries:
        if name == "cublas":
            # cublas needs cublasLt, the wheels don't tell the linker where it is, so it is loaded first
            load("cublaslt")
        _libraries[name] = _load(name)
    return _libraries[name][0]
