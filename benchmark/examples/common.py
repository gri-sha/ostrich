"""Helpers shared by the example notebooks: the model, an input, the reference output, the system info and a timing"""

import statistics
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

import ostrich as ostr

MODELS_FOLDER = Path(__file__).parent / "models"
OUT_FOLDER = Path(__file__).parent / "out"


def load_model(name):
    path = MODELS_FOLDER / f"{name}.onnx"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found, run: uv run python benchmark/examples/download_models.py")
    return onnx.load(path)


def print_onnx(model):
    # onnx's own text format, one line per node, without the values of the weights
    for node in model.graph.node:
        print(onnx.printer.to_text(node))


def sample_input(model, seed=0):
    # name -> random float32 array, the same in every notebook
    rng = np.random.default_rng(seed)
    inputs = {}
    for tensor in model.graph.input:
        shape = [dim.dim_value for dim in tensor.type.tensor_type.shape.dim]
        inputs[tensor.name] = rng.random(shape, dtype=np.float32)
    return inputs


def reference(model, inputs):
    # onnx runtime on the cpu without graph optimizations: every compiler is checked against it
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    return session.run(None, inputs)


def check(outputs, expected, rtol=1e-4, atol=1e-5):
    for output, wanted in zip(outputs, expected, strict=True):
        output = np.asarray(output)
        error = np.max(np.abs(output - wanted))
        result = "OK" if np.allclose(output, wanted, rtol=rtol, atol=atol) else "FAIL"
        print(f"max abs error {error:.2e} -> {result}")


def show_system(**frameworks):
    # frameworks: name=version of the compilers used in the notebook, e.g. torch=torch.__version__
    info = ostr.sys.info()
    for name in ["os", "python", "gpu", "cuda_driver", "nvrtc", "cuda_runtime", "cublas", "cublaslt", "cudnn", "nvcc"]:
        component = info[name]
        if not component["found"]:
            print(f"{name:14} not found")
        elif name == "gpu":
            for device in component["devices"]:
                print(f"{name:14} {device['name']} (compute capability {device['compute_capability']}, {device['memory']})")
        elif name == "os":
            print(f"{name:14} {component['name']} {component['version']} ({component['machine']})")
        else:
            print(f"{name:14} {component['version']}")
    for name, version in frameworks.items():
        print(f"{name:14} {version}")


def quick_time(run, sync=None, warmup=10, runs=100):
    # only indicative: the median of a few runs, measured on the cpu side
    for _ in range(warmup):
        run()
    if sync is not None:
        sync()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        run()
        if sync is not None:
            sync()
        times.append(time.perf_counter() - start)
    print(f"median {statistics.median(times) * 1000:.3f} ms over {runs} runs (indicative, not a benchmark)")
