# `ostrich`

## What it is

A graph compiler for tensor computations. It compiles Python or ONNX file to CUDA in the following steps:

1. it represents operations as a computational graph,
2. it optimizes the graph,
3. it generates CUDA code.

**Note:** in Python all operations are lazy, an expression like `y = x @ w + b` computes nothing, it only builds the
graph, not yet optimized.

## Example

```python
import ostrich as ostr

x = ostr.rand((32, 128), label="x")
w = ostr.rand((128, 10), label="w")
b = ostr.rand((10,), label="b")

y = (x @ w + b).relu().softmax()  # builds the graph, computes nothing
y.label = "probs"
y.display(view=True)  # opens the graph in the system image viewer
```

More examples are in [`examples/`](examples).

## Install

```sh
uv add git+https://github.com/gri-sha/ostrich.git
```

**Note:** Rendering graphs needs the Graphviz `dot` program (`brew install graphviz` on macOS,
`apt install graphviz` on Linux).

