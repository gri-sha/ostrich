# Benchmark

## `examples/`

One notebook per baseline, to try how each compiler is used and what it does to the graph:

| Notebook | Compiler |
|---|---|
| [`torch_compile.ipynb`](examples/torch_compile.ipynb) | `torch.compile` (TorchInductor), the ONNX model is converted with onnx2torch |
| [`xla.ipynb`](examples/xla.ipynb) | XLA through JAX, the ONNX model is converted with jaxonnxruntime |
| [`onnxruntime.ipynb`](examples/onnxruntime.ipynb) | ONNX Runtime, CUDA execution provider |
| [`tensorrt.ipynb`](examples/tensorrt.ipynb) | TensorRT |

Every notebook: system info, the model (mnist-12), the initial graph, compilation, the optimized graph,
a check against the reference output and an indicative timing.
The outputs saved in the notebooks are from the latest run on a GPU, they are not benchmark results.

Run them on a GPU machine:

```sh
uv sync --group bench-cu13          # or bench-cu12, depending on the CUDA version the driver supports
uv run python benchmark/examples/download_models.py
```

or on vast.ai with one command, see [`vast/`](vast/README.md).

## `vast/`

Scripts to run everything on rented vast.ai machines with the same environment.
