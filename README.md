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

## Documentation

From the repository root, install the dev dependencies (including Sphinx and Alabaster):

```sh
uv sync --locked --inexact
```

Build HTML from `docs/`, treating warnings as errors:

```sh
.venv/bin/sphinx-build -b html -W docs docs/build/html
```

Serve the generated HTML locally:

```sh
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs/build/html
```

Open [http://127.0.0.1:8000/](http://127.0.0.1:8000/) for the quickstart and API reference.

### GitHub Pages

When ready to publish, set **Settings → Pages → Source** to **GitHub Actions**.
Then run **Actions → Deploy docs → Run workflow** on `main`. The workflow runs
only when started manually.
