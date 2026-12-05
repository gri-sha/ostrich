Shape = tuple[int, ...]


def num_elements(shape: Shape) -> int:
    count = 1
    for size in shape:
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
        if (size_a != size_b) and (size_a != 1) and (size_b != 1):
            raise ValueError(f"shapes {a} and {b} can't be broadcast")
        result.append(max(size_a, size_b))
    return tuple(result)
