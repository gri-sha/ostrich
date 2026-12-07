import operator
from collections.abc import Sequence

Shape = tuple[int, ...]


def check_shape(shape: Sequence[int]) -> Shape:
    # every size must be an integer >= 0, returns the shape as a tuple of python ints
    # operator.index accepts integers of any kind (e.g. numpy.int64) and rejects floats,
    # bool is an int in python, but True is not a size
    sizes = []
    for size in shape:
        if isinstance(size, bool):
            raise TypeError(f"shape {tuple(shape)} has the bool {size}, sizes must be integers")
        try:
            size = operator.index(size)
        except TypeError:
            raise TypeError(f"shape {tuple(shape)} has {size!r}, sizes must be integers") from None
        if size < 0:
            raise ValueError(f"shape {tuple(shape)} has the negative size {size}")
        sizes.append(size)
    return tuple(sizes)


def num_elements(shape: Sequence[int]) -> int:
    # checks the shape first: with negative sizes the product can look valid, (-2, -3) gives 6
    count = 1
    for size in check_shape(shape):
        count *= size
    return count


def broadcast_shapes(a: Shape, b: Shape) -> Shape:
    # numpy broadcasting rules:
    #  - first align by adding ones to the left
    #  - to broadcast sizes must be equal or one of must be 1
    ndim = max(len(a), len(b))
    a = (1,) * (ndim - len(a)) + a
    b = (1,) * (ndim - len(b)) + b
    result = []
    for size_a, size_b in zip(a, b, strict=True):
        # a size 1 takes the other size, not the larger one: 1 with 0 gives 0, an empty dimension stays empty
        if size_a == size_b or size_b == 1:
            result.append(size_a)
        elif size_a == 1:
            result.append(size_b)
        else:
            raise ValueError(f"shapes {a} and {b} can't be broadcast")
    return tuple(result)
