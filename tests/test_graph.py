"""the three kinds of tensors of a graph: inputs (no values), weights (values held by the graph), operation outputs"""

import pytest
from conftest import host_buffer

import ostrich as ostr


def _graph() -> tuple[ostr.Tensor, ostr.Tensor, ostr.Tensor, ostr.Tensor]:
    x = ostr.input((2, 3), label="x")
    w = ostr.rand((3, 4), label="w")
    b = ostr.zeros((4,), label="b")
    y = (x @ w + b).relu()
    y.label = "y"
    return x, w, b, y


def test_input_has_no_values():
    x = ostr.input((2, 3), label="x")
    assert x.shape == (2, 3)
    assert x.dtype == ostr.float32
    assert x.host_buffer is None
    assert x.operation is None


def test_kinds():
    x, w, b, y = _graph()
    graph = y.graph
    assert graph.inputs() == [x]
    # a host buffer that is not loaded yet (zeros) still holds values, so b is a weight
    assert not host_buffer(b).is_loaded()
    assert graph.weights() == [w, b]
    assert len(graph.operations()) == 3
    # every tensor is exactly one of the three kinds
    assert len(graph.inputs()) + len(graph.weights()) + len(graph.operations()) == len(graph.tensors)


def test_empty_buffer_is_a_weight():
    # a shape with a 0 gives a host buffer with no values, but it is still a host buffer
    empty = ostr.zeros((0, 3))
    graph = (empty * 2.0).graph
    assert graph.weights() == [empty]
    assert graph.inputs() == []


def test_tensor_by_label():
    x, w, _, y = _graph()
    graph = y.graph
    assert graph.tensor("x") is x
    assert graph.tensor("y") is y
    with pytest.raises(KeyError, match="no tensor labeled"):
        graph.tensor("z")


def test_tensor_label_must_be_unique():
    a = ostr.input((2,), label="same")
    b = ostr.input((2,), label="same")
    with pytest.raises(ValueError, match="2 tensors are labeled"):
        (a + b).graph.tensor("same")


def test_graph_needs_an_output():
    with pytest.raises(ValueError, match="at least one output"):
        ostr.ir.Graph([])


def test_declared_inputs_keep_their_order():
    a = ostr.input((2,), label="a")
    b = ostr.input((2,), label="b")
    unused = ostr.input((2,), label="unused")
    graph = ostr.ir.Graph([b - a], inputs=[a, b, unused])
    assert graph.inputs() == [a, b, unused]
    assert graph.tensor("unused") is unused
    # without inputs, they are the ones the outputs use, in the order they are found
    assert ostr.ir.Graph([b - a]).inputs() == [b, a]


def test_declared_inputs_are_checked():
    a = ostr.input((2,), label="a")
    b = ostr.input((2,), label="b")
    with pytest.raises(ValueError, match="non-input tensor"):
        ostr.ir.Graph([a + b], inputs=[a])
    with pytest.raises(ValueError, match="twice"):
        ostr.ir.Graph([a + b], inputs=[a, b, a])
    with pytest.raises(ValueError, match="initialized HostBuffer"):
        ostr.ir.Graph([a + b], inputs=[a, b, ostr.zeros((2,))])
    with pytest.raises(ValueError, match="output of an operation"):
        ostr.ir.Graph([a + b], inputs=[a, b, a - b])
