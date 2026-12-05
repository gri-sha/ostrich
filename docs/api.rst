API reference
=============

.. currentmodule:: ostrich

.. autoclass:: Tensor

   A tensor in a lazy computation graph. Tensor operations build new graph nodes.

   .. automethod:: display

      Render the graph leading to this tensor. Pass ``path`` to save the image.

.. autofunction:: rand

   Create a tensor with values sampled from the standard normal distribution.

.. autofunction:: load_onnx

   Import an ONNX file. The result exposes the ``graph`` and its named ``inputs``
   and ``outputs``. Pass ``input_shapes`` as a mapping from input names to shapes
   when an input has symbolic dimensions.
