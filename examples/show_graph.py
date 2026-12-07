# opens the graph in a window, like plt.show() in matplotlib
# run with: uv run python examples/show_graph.py

import ostrich as ostr

x = ostr.rand((32, 128), label="x")
weight = ostr.rand((128, 64), label="weight")
bias = ostr.rand((64,), label="bias")

y = (x @ weight + bias).relu().softmax()
y.label = "probs"

# view=True renders a png and opens it in the system image viewer (Preview on macOS)
y.graph.display(direction="down", view=True)
