ostrich
=======

Ostrich is a tensor graph compiler project targeting CUDA. You can build a
lazy graph with Python tensor operations or import one from ONNX. The graph
can be inspected without running the computation.

Quickstart
----------

Install Ostrich in your Python project:

.. code-block:: sh

   uv add git+https://github.com/gri-sha/ostrich.git

Install Graphviz (``brew install graphviz`` on macOS, ``apt install graphviz``
on Debian or Ubuntu) to render the graph as an image.

.. code-block:: python

   import ostrich as ostr

   x = ostr.rand((2, 3), label="x")
   w = ostr.rand((3, 4), label="w")
   y = (x @ w).relu()
   y.display(path="graph.svg")

The expression builds a graph instead of computing ``y``. Open ``graph.svg``
to inspect the matrix multiplication and ReLU nodes.

.. toctree::
   :maxdepth: 1

   api

`Source repository <https://github.com/gri-sha/ostrich>`_
