# `ostrich`
<p align="center"><img src="docs/_static/banner.svg" alt="ostrich" width="100%"></p>

## What it is

A graph compiler for tensor computations. It compiles Python or ONNX file to CUDA in the following steps:

1. it represents operations as a computational graph,
2. it optimizes the graph,
3. it generates CUDA code.

**Note:** All operations are lazy, an expression like `y = x @ w + b` computes nothing, it only builds the
graph.

## Example

```python
import ostrich as ostr

x = ostr.input((32, 128), label="x")  # no values
w = ostr.rand((128, 10), label="w")
b = ostr.rand((10,), label="b")

y = (x @ w + b).relu().softmax()  # builds the graph, computes nothing
y.label = "probs"
print(y.graph)              # the graph as text
y.graph.display(view=True)  # the graph as an image, needs graphviz (see Install)
```

An ONNX file gives the same kind of graph:

```python
graph = ostr.onnx.load("mnist-12.onnx")
print(graph)
```

More examples are in [`examples/`](examples).

## Install

```sh
uv add git+https://github.com/gri-sha/ostrich.git
```

To also draw graphs as images with `graph.display()`, install the Graphviz extra and the Graphviz `dot` program (`brew install graphviz` on macOS, `apt install graphviz` on Linux). Then:

```sh
uv add "ostrich[graphviz] @ git+https://github.com/gri-sha/ostrich.git"
```
