"""shape inference: every operation computes the right output shape, or raises ValueError when the inputs don't fit"""

from collections.abc import Callable
from typing import Any

import pytest

import ostrich as ostr


def t(*shape: int) -> ostr.Tensor:
    # t(2, 3): a float32 tensor of shape (2, 3)
    # zeros are lazy, so these tensors allocate nothing
    return ostr.zeros(shape)


# ---------- valid shapes


@pytest.mark.parametrize(
    ("build", "expected"),
    [
        # elementwise, numpy broadcasting
        (lambda: t(2, 3) + t(2, 3), (2, 3)),
        (lambda: t(2, 3) + t(3), (2, 3)),
        (lambda: t(4, 1, 3) * t(2, 1), (4, 2, 3)),
        (lambda: t(2, 3) * 2.0, (2, 3)),
        # a size 1 takes the other size, so an empty dim stays empty, like numpy
        (lambda: t(0, 3) + t(1, 3), (0, 3)),
        (lambda: t(1, 3) + t(0, 1), (0, 3)),
        (lambda: t(2, 3).relu(), (2, 3)),
        # reductions, positive and negative axes
        (lambda: t(2, 3, 4).sum(0), (3, 4)),
        (lambda: t(2, 3, 4).sum(2), (2, 3)),
        (lambda: t(2, 3, 4).sum(-1), (2, 3)),
        (lambda: t(2, 3, 4).sum(-3), (3, 4)),
        (lambda: t(2, 3, 4).max(1, keepdims=True), (2, 1, 4)),
        (lambda: t(5).sum(0), ()),
        # matmul, with broadcast batch dims
        (lambda: t(2, 3) @ t(3, 4), (2, 4)),
        (lambda: t(8, 2, 3) @ t(3, 4), (8, 2, 4)),
        (lambda: t(8, 1, 2, 3) @ t(5, 3, 4), (8, 5, 2, 4)),
        (lambda: t(0, 2, 3) @ t(1, 3, 4), (0, 2, 4)),
        # convolution and pooling
        (lambda: ostr.conv2d(t(1, 3, 32, 32), t(16, 3, 3, 3)), (1, 16, 30, 30)),
        (lambda: ostr.conv2d(t(1, 3, 32, 32), t(16, 3, 3, 3), stride=2, padding=1), (1, 16, 16, 16)),
        (lambda: ostr.max_pool2d(t(1, 3, 32, 32), 2), (1, 3, 16, 16)),
        (lambda: ostr.avg_pool2d(t(1, 3, 32, 32), 3, stride=1, padding=1), (1, 3, 32, 32)),
        (lambda: ostr.batch_norm(t(1, 3, 8, 8), t(3), t(3), t(3), t(3)), (1, 3, 8, 8)),
        # layout
        (lambda: t(2, 3, 4).transpose((2, 0, 1)), (4, 2, 3)),
        (lambda: t(2, 3).transpose((1, 0)), (3, 2)),
        (lambda: t(2, 3).reshape((3, 2)), (3, 2)),
        (lambda: t(2, 3).reshape((6,)), (6,)),
        (lambda: t(2, 0).reshape((0, 5)), (0, 5)),
    ],
)
def test_valid_shapes(build: Callable[[], ostr.Tensor], expected: tuple[int, ...]):
    # build: makes the tensor whose shape is checked, a lambda so that a ValueError happens inside the test
    assert build().shape == expected


# ---------- invalid shapes, each must raise ValueError when the graph is built


@pytest.mark.parametrize(
    "build",
    [
        # sizes that don't fit together
        pytest.param(lambda: t(2, 3) + t(4), id="broadcast mismatch"),
        pytest.param(lambda: t(2, 3) @ t(4, 5), id="matmul K mismatch"),
        pytest.param(lambda: ostr.conv2d(t(1, 3, 8, 8), t(16, 4, 3, 3)), id="conv2d channel mismatch"),
        pytest.param(lambda: ostr.batch_norm(t(1, 3, 8, 8), t(4), t(3), t(3), t(3)), id="batch_norm parameter shape"),
        pytest.param(lambda: t(2, 3).reshape((4,)), id="reshape element count"),
        # axes and permutations out of range
        pytest.param(lambda: t(2, 3).sum(2), id="sum axis too large"),
        pytest.param(lambda: t(2, 3).max(-3), id="max axis too negative"),
        pytest.param(lambda: t(2, 3).transpose((0, 0)), id="transpose duplicate axes"),
        pytest.param(lambda: t(2, 3).transpose((0,)), id="transpose missing axis"),
        pytest.param(lambda: t(2, 3).transpose((0, 5)), id="transpose axis out of range"),
        # wrong rank of an input
        pytest.param(lambda: t().sum(0), id="sum of a scalar"),
        pytest.param(lambda: t(3) @ t(3, 4), id="matmul rank 1"),
        pytest.param(lambda: ostr.conv2d(t(3, 8, 8), t(16, 3, 3, 3)), id="conv2d rank 3"),
        pytest.param(lambda: ostr.max_pool2d(t(3, 8, 8), 2), id="pool rank 3"),
        pytest.param(lambda: ostr.batch_norm(t(3), t(3), t(3), t(3), t(3)), id="batch_norm rank 1"),
        # kernels that don't fit
        pytest.param(lambda: ostr.conv2d(t(1, 3, 2, 2), t(16, 3, 5, 5)), id="conv2d kernel larger than input"),
        pytest.param(lambda: ostr.max_pool2d(t(1, 3, 2, 2), 5), id="pool kernel larger than input"),
        pytest.param(lambda: ostr.conv2d(t(1, 3, 8, 8), t(16, 3, 3, 5)), id="conv2d non-square kernel"),
        # invalid sizes of tensors and windows
        pytest.param(lambda: ostr.zeros((-2, -3)), id="negative sizes"),
        pytest.param(lambda: t(2, 3).reshape((-2, -3)), id="reshape negative sizes"),
        pytest.param(lambda: ostr.input((2, -1)), id="negative size of an input"),
        pytest.param(lambda: ostr.max_pool2d(t(1, 1, 4, 4), 0, stride=1), id="pool kernel 0"),
        pytest.param(lambda: ostr.max_pool2d(t(1, 1, 4, 4), 2, stride=0), id="pool stride 0"),
        pytest.param(lambda: ostr.avg_pool2d(t(1, 1, 4, 4), 2, padding=-1), id="pool negative padding"),
        pytest.param(lambda: ostr.conv2d(t(1, 1, 4, 4), t(1, 1, 2, 2), stride=0), id="conv2d stride 0"),
        pytest.param(lambda: ostr.conv2d(t(1, 1, 4, 4), t(1, 1, 2, 2), padding=-1), id="conv2d negative padding"),
        pytest.param(lambda: ostr.conv2d(t(1, 1, 4, 4), t(1, 1, 0, 0)), id="conv2d kernel 0"),
    ],
)
def test_invalid_shapes(build: Callable[[], ostr.Tensor]):
    with pytest.raises(ValueError):
        build()


@pytest.mark.parametrize("shape", [(2.5,), (2, "3"), (True, 2)])
def test_sizes_must_be_integers(shape: Any):
    # Any: the shapes are wrong on purpose, the type checker would refuse them
    with pytest.raises(TypeError, match="must be integers"):
        ostr.zeros(shape)


def test_numpy_integer_sizes():
    np = pytest.importorskip("numpy")
    shape = ostr.zeros((np.int64(2), 3)).shape
    assert shape == (2, 3)
    assert type(shape[0]) is int
