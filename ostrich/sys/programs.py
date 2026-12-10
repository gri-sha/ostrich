"""Programs on the machine (nvcc, nvidia-smi, profilers, ...): found on the PATH or in the CUDA toolkit, the version from their output"""

import os
import re
import shutil
import subprocess
from typing import Any

from ostrich.sys.loading import _cuda_home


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


def _tool(program: str, version_pattern: str, version_flag: str = "--version") -> dict[str, Any]:
    path = shutil.which(program)
    cuda_home = _cuda_home()
    if path is None and cuda_home is not None and os.path.isfile(os.path.join(cuda_home, "bin", program)):
        path = os.path.join(cuda_home, "bin", program)
    if path is None:
        return {"found": False, "version": None, "path": None}
    version = _search(version_pattern, _run([path, version_flag]))
    return {"found": True, "version": version, "path": path}


def _nvcc() -> dict[str, Any]:
    info = _tool("nvcc", r"release ([\d.]+)")
    info["cuda_home"] = _cuda_home()
    return info
