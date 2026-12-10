"""a tiny model built with the onnx package, for the cases the downloaded models don't have:
negative ints (-1 in a reshape shape, axis=-1), weights in an external .data file, float16 and float64 weights,
a symbolic input dim and metadata_props
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build_small_model(folder: Path) -> Path:
    # saves small.onnx and its weights small.onnx.data in folder, returns the path of small.onnx
    weight = numpy_helper.from_array(np.arange(8, dtype=np.float32) / 7, name="W")
    shape = numpy_helper.from_array(np.array([-1, 4], dtype=np.int64), name="shape")
    half = numpy_helper.from_array(np.array([0.5, -1.25, 3.0], dtype=np.float16), name="half")
    double = numpy_helper.from_array(np.array([[1.0, -2.5], [1e-300, 7.0]], dtype=np.float64), name="double")

    nodes = [
        helper.make_node("Add", ["X", "W"], ["sum"], name="add"),
        helper.make_node("Reshape", ["sum", "shape"], ["reshaped"], name="reshape"),
        helper.make_node("Softmax", ["reshaped"], ["Y"], name="softmax", axis=-1),
    ]
    graph = helper.make_graph(
        nodes,
        "small",
        inputs=[helper.make_tensor_value_info("X", TensorProto.FLOAT, ["batch", 8])],
        outputs=[helper.make_tensor_value_info("Y", TensorProto.FLOAT, [None, 4])],
        initializer=[weight, shape, half, double],
        doc_string="a graph for the tests",
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], producer_name="ostrich tests")
    model.ir_version = 8
    helper.set_model_props(model, {"author": "tests", "purpose": "external data"})

    path = folder / "small.onnx"
    onnx.save_model(
        model,
        path,
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="small.onnx.data",
        size_threshold=0,
    )
    return path
