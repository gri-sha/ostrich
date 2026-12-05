from __future__ import annotations

from typing import TYPE_CHECKING

# tensor.py imports this file, so importing Tensor here for real would be a circular import
# the type checker sets TYPE_CHECKING to True, when the program runs it is False
if TYPE_CHECKING:
    from ostrich.core.tensor import Tensor


class Graph:
    def __init__(self, outputs: list[Tensor]) -> None:
        self.outputs = list(outputs)
        self.tensors = _topological_order(self.outputs)

    def inputs(self) -> list[Tensor]:
        return [tensor for tensor in self.tensors if tensor.operation is None]

    def operations(self) -> list[Tensor]:
        return [tensor for tensor in self.tensors if tensor.operation is not None]


def _topological_order(outputs: list[Tensor]) -> list[Tensor]:
    # every tensor comes after all the tensors it depends on
    # iterative depth first search, so that deep graphs don't hit the recursion limit
    order: list[Tensor] = []
    visited: set[int] = set()
    for output in outputs:
        stack = [(output, False)]
        while stack:
            tensor, inputs_done = stack.pop()
            if inputs_done:
                order.append(tensor)
                continue
            if id(tensor) in visited:
                continue
            visited.add(id(tensor))
            stack.append((tensor, True))
            for parent in reversed(tensor.prev):  # to keep the original order of operands
                if id(parent) not in visited:
                    stack.append((parent, False))
    return order
