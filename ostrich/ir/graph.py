from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from ostrich.explain.render import Direction, render
from ostrich.explain.text import graph_text
from ostrich.ir.compiled_graph import LEVELS, CompiledGraph

# tensor.py imports this file, so importing Tensor here for real would be a circular import
# the type checker sets TYPE_CHECKING to True, when the program runs it is False
# graphviz is optional, it is imported only when a graph is displayed
if TYPE_CHECKING:
    import graphviz

    from ostrich.core.tensor import Tensor


class Graph:
    # like its tensors, a graph doesn't change after it is created: outputs and tensors are read-only tuples
    def __init__(self, outputs: Sequence[Tensor], inputs: Sequence[Tensor] | None = None) -> None:
        # inputs is the signature of the graph, e.g. the inputs an onnx file declares:
        # kept in that order, even the ones no output uses,
        # without it the inputs are the ones the outputs use, in the order they are found
        if not outputs:
            raise ValueError("a graph needs at least one output")
        self._outputs = tuple(outputs)
        tensors = _topological_order(self._outputs)
        if inputs is not None:
            _check_inputs(inputs, tensors)
            # the declared inputs go first, they depend on nothing, so the order stays topological
            declared = {id(tensor) for tensor in inputs}
            tensors = list(inputs) + [tensor for tensor in tensors if id(tensor) not in declared]
        self._tensors = tuple(tensors)
        # compiled versions: names are labels, the cache is keyed by the optimizations,
        # so two names for the same list give the same compiled version
        # names are stored in lowercase, so "O1" and "o1" are the same name
        self.names: dict[str, tuple[str, ...]] = {name.lower(): optimizations for name, optimizations in LEVELS.items()}
        self.rewrites: dict[tuple[str, ...], CompiledGraph] = {}
        # each name as it was first written, only to show it: "O0", not "o0"
        self._spellings: dict[str, str] = {name.lower(): name for name in LEVELS}

    @property
    def outputs(self) -> tuple[Tensor, ...]:
        return self._outputs

    @property
    def tensors(self) -> tuple[Tensor, ...]:
        # every tensor of the graph, each one after the tensors it depends on
        return self._tensors

    # every tensor of a graph is one of three kinds:
    #  - input: no operation and no host buffer, its values are given when the graph runs, e.g. ostr.input(...)
    #  - weight: no operation and a host buffer, the graph holds its values, even if they are read from a file
    #    or allocated only on the first access, e.g. ostr.rand(...) or the weights of an onnx model
    #  - operation output: computed from other tensors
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
        if lowered is not None and lowered in self.names and self.names[lowered] != key:
            raise ValueError(f"{name!r} already means {self.names[lowered]}")
        if key not in self.rewrites:
            self.rewrites[key] = CompiledGraph(self, key)
        # registered only after compiling succeeded, so a failed compile doesn't take the name
        if name is not None and lowered is not None:
            self.names[lowered] = key
            self._spellings.setdefault(lowered, name)
        return self.rewrites[key]

    def version_names(self, optimizations: Sequence[str]) -> list[str]:
        # every name given to this list of optimizations, as written, e.g. ["O1", "fuse only"]
        key = tuple(optimizations)
        return [self._spellings[name] for name, named in self.names.items() if named == key]

    def __getitem__(self, name: str) -> CompiledGraph:
        # graph["O2"]: the levels are compiled on the first access, custom names exist after compile(..., name=...)
        if name.lower() not in self.names:
            raise KeyError(f"no version named {name!r}, known names: {list(self._spellings.values())}")
        return self.compile(self.names[name.lower()])

    def text(self) -> str:
        # one line per tensor, see ostrich.explain.text, print(graph) shows the same
        return graph_text(self)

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
        # see ostrich.explain.render.render
        return render(self, direction, path, format, show_shapes, show_parameters, show_inputs, view)


def _check_inputs(inputs: Sequence[Tensor], tensors: list[Tensor]) -> None:
    seen: set[int] = set()
    for tensor in inputs:
        if tensor.operation is not None or tensor.host_buffer is not None:
            raise ValueError(f"{tensor} is declared as an input, but it is a weight or the output of an operation")
        if id(tensor) in seen:
            raise ValueError(f"{tensor} is declared as an input twice")
        seen.add(id(tensor))
    for tensor in tensors:
        if tensor.operation is None and tensor.host_buffer is None and id(tensor) not in seen:
            raise ValueError(f"the outputs use the input {tensor}, but it is not declared")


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
