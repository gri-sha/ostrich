Memory management
=================

Host buffers
------------

A host buffer is a flat block of CPU memory with the values of a tensor. The GPU side has its own buffers, the values are copied there when the graph runs. A buffer knows its dtype and its number of values, but not its shape: the tensor that holds it has the shape.

Which tensors have a host buffer?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In general there are three types of tensors, we can determine it by looking at ``tensor.host_buffer`` and ``tensor.operation``, and only one of them has a host buffer before the computation: 

- an input has no operation and no host buffer: its values are given when the graph runs,
- a weight has no operation and a host buffer: the graph holds its values,
- the output of an operation has no host buffer: it is computed on the GPU.

After the computation, the output values are transferred to the CPU, so output tensors allocate the host buffer.

Is host buffer loaded or not?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A host buffer doesn't always hold its values in memory. Some buffers read or allocate them only on the first access, ``is_loaded()`` says if that has happened. These calls access the values and load the buffer: ``load()``, ``to_bytes()``, ``to_values()`` and ``address()``.

There are three cases:

.. list-table::
   :header-rows: 1

   * - Where the values come from
     - Made by
     - ``file``
     - ``is_loaded()``
   * - given in code
     - ``ostr.rand``, ``ostr.const``, ``ostr.from_python``, ``ostr.from_numpy``, ``ostr.from_torch``, ``HostBuffer.from_values``, ``HostBuffer.from_bytes``
     - ``None``
     - ``True`` right away
   * - a file
     - ``ostr.onnx.load``, ``HostBuffer.from_file``
     - the file
     - ``False`` until the first access
   * - zeros
     - ``ostr.zeros``, ``HostBuffer(dtype, size)``
     - ``None``
     - ``False`` until the first access

A buffer from a file only remembers the file, the offset of the values in it and their number. ``from_file`` already checks that the file is long enough, so a wrong file fails when the buffer is made and not later.

``print(graph)`` shows the case of each weight:

.. code-block:: python

   import ostrich as ostr

   x = ostr.input((2, 3), label="x")
   w = ostr.rand((3, 4), label="w")
   b = ostr.zeros((2, 4), label="b")
   y = (x @ w + b).relu()

   print(x.host_buffer)
   print(w.host_buffer, w.host_buffer.is_loaded())
   print(b.host_buffer, b.host_buffer.is_loaded())
   print(y.graph)

.. code-block:: text

   None
   HostBuffer(dtype=float32, size=12) True
   HostBuffer(dtype=float32, size=8) False
   inputs
     x   float32[2, 3]
   weights
     w   float32[3, 4]  (in memory)
     b   float32[2, 4]  (zeros)
   operations
     %0  float32[2, 4]  = matmul(x, w)
     %1  float32[2, 4]  = add(%0, b)
     %2  float32[2, 4]  = relu(%1)
   outputs
     %2

The weights of an ONNX model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``ostr.onnx.load`` doesn't read the weights, so a big model loads quickly and its graph can be inspected without the memory for the weights. Where a weight's buffer points to depends on how the file stores it:

- the values in one block inside the ``.onnx`` file (``raw_data``, the usual case): the buffer points to the ``.onnx`` file, at the offset of the block,
- the values in a separate file (external data): the buffer points to that file,
- the values written as a list of numbers: they are converted to bytes while the file is parsed, so the buffer is in memory and already loaded.

For the MNIST model of the :ref:`ONNX example <onnx-example>`, every weight is in the ``.onnx`` file and ``print(graph)`` shows each one as ``file mnist-12.onnx @ offset``.

The values don't change
~~~~~~~~~~~~~~~~~~~~~~~

Once a buffer is created its values are fixed. A graph and its compiled versions share the buffers, and rewrites like constant folding rely on the values staying the same. ``load()`` gives a read-only view of the bytes, writing into it raises ``TypeError``:

.. code-block:: python

   view = b.host_buffer.load()
   view[0] = 1  # TypeError: cannot modify read-only memory
