"""from_numpy and from_torch: the ostrich tensor holds the same values, in row-major order, in memory it owns"""

import pytest
from conftest import host_buffer

import ostrich as ostr

DTYPES = ["float64", "float32", "float16"]

# values that every dtype stores exactly, so they can be compared with ==
VALUES = [[1.5, -2.0, 3.25], [0.0, 4.0, -0.5]]


def _values(tensor: ostr.Tensor) -> list[float]:
    return host_buffer(tensor).to_values()


# ---------- numpy


@pytest.mark.parametrize("name", DTYPES)
def test_from_numpy_dtypes(name: str):
    np = pytest.importorskip("numpy")
    array = np.array(VALUES, dtype=name)
    tensor = ostr.from_numpy(array)
    assert tensor.shape == (2, 3)
    assert tensor.dtype == ostr.DType(name)
    assert _values(tensor) == array.flatten().tolist()


def test_from_numpy_non_contiguous():
    # the transpose is a view with swapped strides, the tensor must still get its values in row-major order
    np = pytest.importorskip("numpy")
    array = np.arange(6.0).reshape(2, 3).T
    tensor = ostr.from_numpy(array)
    assert tensor.shape == (3, 2)
    assert _values(tensor) == [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]


def test_from_numpy_converts_dtype():
    np = pytest.importorskip("numpy")
    array = np.array(VALUES, dtype="float64")
    tensor = ostr.from_numpy(array, dtype=ostr.float32)
    assert tensor.dtype == ostr.float32
    assert host_buffer(tensor).nbytes() == 6 * 4
    assert _values(tensor) == array.flatten().tolist()


def test_from_numpy_copies():
    # changing the array afterwards must not change the tensor
    np = pytest.importorskip("numpy")
    array = np.array(VALUES)
    tensor = ostr.from_numpy(array)
    array[0, 0] = 100.0
    assert _values(tensor)[0] == 1.5


def test_from_numpy_scalar_and_empty():
    np = pytest.importorskip("numpy")
    scalar = ostr.from_numpy(np.array(2.5))
    assert scalar.shape == ()
    assert _values(scalar) == [2.5]
    empty = ostr.from_numpy(np.zeros((0, 3)))
    assert empty.shape == (0, 3)
    assert _values(empty) == []


# ---------- torch


@pytest.mark.parametrize("name", DTYPES)
def test_from_torch_dtypes(name: str):
    torch = pytest.importorskip("torch")
    source = torch.tensor(VALUES, dtype=getattr(torch, name))
    tensor = ostr.from_torch(source)
    assert tensor.shape == (2, 3)
    assert tensor.dtype == ostr.DType(name)
    assert _values(tensor) == source.flatten().tolist()


def test_from_torch_non_contiguous():
    torch = pytest.importorskip("torch")
    source = torch.arange(6.0).reshape(2, 3).t()
    tensor = ostr.from_torch(source)
    assert tensor.shape == (3, 2)
    assert _values(tensor) == [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]


def test_from_torch_converts_dtype():
    torch = pytest.importorskip("torch")
    source = torch.tensor(VALUES, dtype=torch.float64)
    tensor = ostr.from_torch(source, dtype=ostr.float32)
    assert tensor.dtype == ostr.float32
    assert host_buffer(tensor).nbytes() == 6 * 4
    assert _values(tensor) == source.flatten().tolist()


def test_from_torch_copies():
    torch = pytest.importorskip("torch")
    source = torch.tensor(VALUES)
    tensor = ostr.from_torch(source)
    source[0, 0] = 100.0
    assert _values(tensor)[0] == 1.5


def test_from_torch_requires_grad():
    torch = pytest.importorskip("torch")
    source = torch.tensor(VALUES, requires_grad=True)
    tensor = ostr.from_torch(source)
    assert _values(tensor) == source.detach().flatten().tolist()


def test_from_torch_scalar_and_empty():
    torch = pytest.importorskip("torch")
    scalar = ostr.from_torch(torch.tensor(2.5))
    assert scalar.shape == ()
    assert _values(scalar) == [2.5]
    empty = ostr.from_torch(torch.zeros(0, 3))
    assert empty.shape == (0, 3)
    assert _values(empty) == []


def test_from_torch_gpu():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    source = torch.tensor(VALUES, device="cuda")
    tensor = ostr.from_torch(source)
    assert _values(tensor) == source.cpu().flatten().tolist()


def test_from_python():
    assert ostr.from_python([[1.5, 2], [3, 4]]).dtype == ostr.float64
    assert ostr.from_python([[1.5, 2], [3, 4]]).shape == (2, 2)
    assert _values(ostr.from_python(2.5, dtype=ostr.float32)) == [2.5]
    with pytest.raises(TypeError, match="expected a number"):
        ostr.from_python([1.0, "a"])
    with pytest.raises(TypeError, match="expected a number"):
        ostr.from_python([True, False])
