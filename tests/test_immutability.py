"""tensors, operations and graphs don't change after they are created, only labels can"""

import pytest

import ostrich as ostr


def _sum():
    x = ostr.zeros((2, 3), label="x")
    return x, x.sum(1)


@pytest.mark.parametrize("name", ["shape", "dtype", "prev", "operation", "host_buffer", "graph"])
def test_tensor_fields_are_read_only(name):
    x, y = _sum()
    for tensor in (x, y):
        with pytest.raises(AttributeError):
            setattr(tensor, name, getattr(tensor, name))


def test_tensor_label_can_change():
    x, _ = _sum()
    x.label = "renamed"
    assert x.label == "renamed"


def test_operation_frozen_once_used():
    _, y = _sum()
    with pytest.raises(AttributeError, match="part of a graph"):
        y.operation.axis = 0
    with pytest.raises(AttributeError, match="can't be deleted"):
        del y.operation.axis
    assert y.operation.axis == 1
    assert y.shape == (2,)
    y.operation.label = "renamed"
    assert y.operation.label == "renamed"


def test_operation_not_frozen_before_use():
    # the parameters are set in the constructor of each subclass, so freezing must wait until a tensor uses it
    from ostrich.ir import operation as op

    operation = op.Sum(axis=1)
    operation.axis = 0
    assert operation.axis == 0


def test_graph_fields_are_read_only():
    _, y = _sum()
    graph = y.graph
    assert isinstance(graph.outputs, tuple)
    assert isinstance(graph.tensors, tuple)
    with pytest.raises(AttributeError):
        graph.outputs = ()
    with pytest.raises(AttributeError):
        graph.tensors = ()


def test_graph_is_built_once():
    x, y = _sum()
    graph = y.graph
    assert y.graph is graph
    # a new operation on y creates a new tensor, the graph of y doesn't change
    z = y * 2.0
    assert y.graph is graph
    assert graph.tensors == (x, y)
    assert z.graph.tensors[:2] == (x, y)


def test_graph_unchanged_by_new_operation_on_input():
    # a new operation on x adds a branch next to y, it can't reach y's graph, which only walks back from y
    x, y = _sum()
    graph = y.graph
    w = x + 1.0
    assert y.graph is graph
    assert graph.tensors == (x, y)
    assert w not in graph.tensors
    assert w.graph.tensors == (x, w)


def test_rebuild_graph():
    x, y = _sum()
    old = y.graph
    new = y.rebuild_graph()
    assert new is not old
    assert y.graph is new
    assert new.tensors == old.tensors
    # also works when the graph was never built
    assert x.rebuild_graph().tensors == (x,)


@pytest.mark.parametrize("name", ["dtype", "size", "file", "offset"])
def test_host_buffer_fields_are_read_only(name):
    # a tensor checks its host buffer once, changing the host buffer afterwards would break that check
    x = ostr.zeros((2, 3))
    with pytest.raises(AttributeError):
        setattr(x.host_buffer, name, getattr(x.host_buffer, name))
    assert len(x.host_buffer) == 6


def test_host_buffer_must_match_shape_and_dtype():
    buffer = ostr.HostBuffer(ostr.float32, 6)
    with pytest.raises(ValueError, match="needs 4 values"):
        ostr.Tensor((2, 2), ostr.float32, host_buffer=buffer)
    with pytest.raises(ValueError, match="can't hold"):
        ostr.Tensor((2, 3), ostr.float64, host_buffer=buffer)


def test_from_python():
    assert ostr.from_python([[1.5, 2], [3, 4]]).dtype == ostr.float64
    assert ostr.from_python([[1.5, 2], [3, 4]]).shape == (2, 2)
    assert ostr.from_python(2.5, dtype=ostr.float32).host_buffer.to_values() == [2.5]
    with pytest.raises(TypeError, match="expected a number"):
        ostr.from_python([1.0, "a"])
    with pytest.raises(TypeError, match="expected a number"):
        ostr.from_python([True, False])


def test_operation_node_is_checked():
    from ostrich.ir import operation as op

    x = ostr.input((2,))
    with pytest.raises(ValueError, match="expects 1 inputs"):
        ostr.Tensor((2,), ostr.float32, operation=op.Relu())
    with pytest.raises(ValueError, match="relu gives float32"):
        ostr.Tensor((3,), ostr.float32, prev=[x], operation=op.Relu())
    with pytest.raises(ValueError, match="relu gives float32"):
        ostr.Tensor((2,), ostr.float64, prev=[x], operation=op.Relu())
    with pytest.raises(ValueError, match="no host buffer"):
        ostr.Tensor((2,), ostr.float32, prev=[x], operation=op.Relu(), host_buffer=ostr.HostBuffer(ostr.float32, 2))
    with pytest.raises(ValueError, match="can't have inputs"):
        ostr.Tensor((2,), ostr.float32, prev=[x])
    assert ostr.Tensor((2,), ostr.float32, prev=[x], operation=op.Relu()).shape == (2,)


def test_values_are_read_only():
    w = ostr.from_python([1.0, 2.0], dtype=ostr.float32)
    with pytest.raises(TypeError):
        w.host_buffer.load()[0] = 9
    assert w.host_buffer.to_values() == [1.0, 2.0]
    assert w.host_buffer.load().nbytes == 8
