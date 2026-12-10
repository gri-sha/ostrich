from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from ostrich.explain.text import _graph_text
from ostrich.ir.compiled_graph import LEVELS, CompiledGraph

if TYPE_CHECKING:
    import graphviz

    from ostrich.core.tensor import Tensor
    from ostrich.explain.render import Direction


# input tensors don't have an operation and their HostBuffer is None
class Graph:
    def __init__(self, outputs: Sequence[Tensor], inputs: Sequence[Tensor] | None = None) -> None:
        if not outputs:
            raise ValueError("a graph needs at least one output")
        self._outputs = tuple(outputs)
        tensors = _topological_order(self._outputs)  # traces the previous tensors for the outputs

        # check the inputs and traced tensors
        if inputs is not None:
            visited_inputs: set[int] = set()

            for tensor in inputs:
                if tensor.operation is not None:
                    raise ValueError(f"{tensor} is declared as an input, but it is an output of an operation.")
                if tensor.host_buffer is not None:
                    raise ValueError(f"{tensor} is declared as an input, but it has initialized HostBuffer.")
                if id(tensor) in visited_inputs:
                    raise ValueError(f"{tensor} is declared as an input twice")
                visited_inputs.add(id(tensor))

            for tensor in tensors:
                if tensor.operation is None and tensor.host_buffer is None and id(tensor) not in visited_inputs:
                    raise ValueError(f"A non-input tensor {tensor} doesn't have an operation and its HostBuffer is None.")

            # the inputs go first, they depend on nothing, so the order stays topological
            tensors = list(inputs) + [tensor for tensor in tensors if id(tensor) not in visited_inputs]

        self._tensors = tuple(tensors)

        # 2 dicts: labels -> {label: optimization tuple}, rewrites -> {optimization tuple: CompiledGraph}, it is so easier to access rewrites
        self.labels: dict[str, tuple[str, ...]] = {label.lower(): optimizations for label, optimizations in LEVELS.items()}
        self.rewrites: dict[tuple[str, ...], CompiledGraph] = {}

    @property
    def outputs(self) -> tuple[Tensor, ...]:
        return self._outputs

    @property
    def tensors(self) -> tuple[Tensor, ...]:
        return self._tensors

    # every tensor of a graph is one of three kinds:
    #  - input: no operation and no host buffer, its values are given when the graph runs, e.g. ostr.input(...)
    #  - weight: no operation and a host buffer, e.g. ostr.rand(...) or the weights of an onnx model
    #  - operation output: computed from other tensors (includes self._outputs)
    def inputs(self) -> list[Tensor]:
        return [tensor for tensor in self.tensors if tensor.operation is None and tensor.host_buffer is None]

    def weights(self) -> list[Tensor]:
        return [tensor for tensor in self.tensors if tensor.operation is None and tensor.host_buffer is not None]

    def operations(self) -> list[Tensor]:
        return [tensor for tensor in self.tensors if tensor.operation is not None]

    def tensor(self, label: str) -> Tensor:
        # graph["O2"] is taken by the compiled versions, so tensors are found by label with this method
        found = [tensor for tensor in self.tensors if tensor.label == label]
        if not found:
            raise KeyError(f"no tensor labeled {label!r}")
        if len(found) > 1:
            raise ValueError(f"{len(found)} tensors are labeled {label!r}")
        return found[0]

    def compile(self, optimizations: Sequence[str], name: str | None = None) -> CompiledGraph:
        # compiled once for each list of optimizations, then taken from self.rewrites
        key = tuple(optimizations)
        lowered = name.lower() if name is not None else None
        if lowered is not None and lowered in self.labels and self.labels[lowered] != key:
            raise ValueError(f"{name!r} already means {self.labels[lowered]}")
        if key not in self.rewrites:
            self.rewrites[key] = CompiledGraph(self, key)
        # registered only after compiling succeeded, so a failed compile doesn't take the name
        if name is not None and lowered is not None:
            self.labels[lowered] = key
        return self.rewrites[key]

    def version_names(self, optimizations: Sequence[str]) -> list[str]:
        # every name given to this list of optimizations, in lowercase, e.g. ["o1", "fuse only"]
        key = tuple(optimizations)
        return [name for name, named in self.labels.items() if named == key]

    def __getitem__(self, name: str) -> CompiledGraph:
        # graph["O2"]: the levels are compiled on the first access, custom names exist after compile(..., name=...)
        if name.lower() not in self.labels:
            raise KeyError(f"no version named {name!r}, known names: {list(self.labels)}")
        return self.compile(self.labels[name.lower()])

    def text(self) -> str:
        # one line per tensor, see ostrich.explain.text, print(graph) shows the same
        return _graph_text(self)

    def __str__(self) -> str:
        return self.text()

    def display(
        self,
        direction: Direction = "down",
        path: str | Path | None = None,
        format: str = "svg",
        show_shapes: bool = True,
        show_parameters: bool = True,
        show_inputs: bool = True,
        view: bool = False,
    ) -> graphviz.Digraph:
        # see ostrich.explain.render._render
        from ostrich.explain.render import _render

        return _render(self, direction, path, format, show_shapes, show_parameters, show_inputs, view)


def _topological_order(outputs: Sequence[Tensor]) -> list[Tensor]:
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
