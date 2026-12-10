Getting started
===============

What is it?
-----------

Ostrich is a ML compiler targeting CUDA. You can build a lazy graph with Python tensor operations or import one from ONNX. The graph can be inspected without running the computation. The source code is on `GitHub <https://github.com/gri-sha/ostrich>`_.

Install
~~~~~~~

Install Ostrich in your Python project:

.. code-block:: sh

   uv add git+https://github.com/gri-sha/ostrich.git

``print(graph)`` shows a graph as text and needs nothing else. To also draw graphs as images with ``graph.display()``, install Ostrich with its Graphviz extra and the Graphviz program (``brew install graphviz`` on macOS, ``apt install graphviz`` on Debian or Ubuntu):

.. code-block:: sh

   uv add "ostrich[graphviz] @ git+https://github.com/gri-sha/ostrich.git"

Python example
--------------

Save this as ``python_example.py`` and run ``uv run python python_example.py``:

.. code-block:: python

   import ostrich as ostr

   x = ostr.input((2, 3), label="x")
   w = ostr.rand((3, 4), label="w")
   y = (x @ w).relu()
   y.label = "y"

   graph = y.graph
   print(graph["O0"])

The operations build a graph instead of computing ``y``, so only shapes and dtypes are known. ``graph["O0"]`` is the graph compiled with no optimizations. The script prints it as text:

.. code-block:: text

   CompiledGraph 'o0': no optimizations
   inputs
     x   float32[2, 3]
   weights
     w   float32[3, 4]  (in memory)
   operations
     %0  float32[2, 4]  = matmul(x, w)
     y   float32[2, 4]  = relu(%0)
   outputs
     y

A tensor of the graph is one of three kinds:

- an input, made with ``ostr.input``: it has no values, they are given when the graph runs,
- a weight, made with ``ostr.rand``, ``ostr.zeros``, ``ostr.from_numpy``, ...: the graph holds its values,
- the output of an operation, written as ``= operation(inputs, parameters)``.

The lines follow the order of computation: each tensor comes after the tensors it depends on. A tensor without a label gets a number, like ``%0`` for the result of the matrix multiplication. The first line says which optimizations were applied, and a compiled version also lists what each one changed.

With the Graphviz extra installed, adding this line at the end of the script saves the graph as ``graph.svg``:

.. code-block:: python

   graph.display(path="graph.svg")

.. image:: images/graph.svg
   :alt: the graph of y: x and w go into a matrix multiplication, then a ReLU gives y

In a Jupyter notebook, ``y.graph.display()`` without ``path`` shows the graph in the notebook.

.. _onnx-example:

ONNX example
------------

Download a small model, the MNIST digit classifier of the ONNX model zoo:

.. code-block:: sh

   curl -LO https://github.com/onnx/models/raw/main/validated/vision/classification/mnist/model/mnist-12.onnx

Save this next to it as ``onnx_example.py`` and run ``uv run python onnx_example.py``:

.. code-block:: python

   import ostrich as ostr

   graph = ostr.onnx.load("mnist-12.onnx")

   print(graph.inputs())
   print(graph.outputs)
   print(len(graph.weights()), "weights,", len(graph.operations()), "operations")
   print(graph.tensor("Parameter5").host_buffer)

``ostr.onnx.load`` gives the same kind of graph as Python code, its tensors are labeled with their names in the file. ``graph.tensor(label)`` finds one by its label. The model takes one 28x28 grayscale image and gives 10 scores, one for each digit. The weights are not read yet: their host buffers only remember where the values are in the file, and read them on the first access. The script prints:

.. code-block:: text

   [Tensor(shape=(1, 1, 28, 28), dtype=float32, label='Input3')]
   (Tensor(shape=(1, 10), dtype=float32, label='Plus214_Output_0'),)
   6 weights, 12 operations
   HostBuffer(dtype=float32, size=200, file='mnist-12.onnx', offset=24463)

``print(graph)`` shows the whole model as text, each weight with the place of its values in the file. With the Graphviz extra installed, this line saves the model as ``mnist.svg``:

.. code-block:: python

   graph.display(path="mnist.svg")

.. image:: images/mnist.svg
   :alt: the graph of the MNIST model: two convolutions with ReLU and max pooling, then a matrix multiplication

When an input has a symbolic dimension, such as a batch size, give its shape: ``ostr.onnx.load("model.onnx", input_shapes={"input": [1, 3, 224, 224]})``.

