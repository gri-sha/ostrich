"""The machine and python: ostrich itself, the os, python and the python packages"""

import importlib.metadata
import os
import platform
import sys
from typing import Any


def _ostrich() -> dict[str, Any]:
    return {
        "found": True,
        "version": importlib.metadata.version("ostrich"),
        # this file is in ostrich/sys/
        "path": os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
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


def _package(names: list[str]) -> dict[str, Any]:
    # a package can be published under several names, e.g. onnxruntime and onnxruntime-gpu
    for name in names:
        try:
            return {"found": True, "version": importlib.metadata.version(name), "path": None}
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"found": False, "version": None, "path": None}
