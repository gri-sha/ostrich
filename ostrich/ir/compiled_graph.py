from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

# graph.py imports this file to create the compiled versions, see the same import in ostrich/ir/graph.py
# graphviz is optional, it is imported only when a graph is displayed
# explain.render imports ostrich.ir, so Direction is imported only for the type checker
if TYPE_CHECKING:
    import graphviz

    from ostrich.explain.render import Direction
    from ostrich.ir.graph import Graph

# rewrites: optimization name -> function that takes a graph and returns the rewritten graph,
# it also appends to the list a description of every change it made, for the explanations
# empty for now, the first rewrites will be added here
REWRITES: dict[str, Callable[[Graph, list[str]], Graph]] = {}

# names every graph starts with, a level is a name for a list of optimizations, applied in this order
LEVELS: dict[str, tuple[str, ...]] = {
    "O0": (),
}


class CompiledGraph:
    # the result of compiling a graph with one list of optimizations:
    # the rewritten graph and, later, the plan to run it

    def __init__(self, source: Graph, optimizations: tuple[str, ...]) -> None:
        for optimization in optimizations:
            if optimization not in REWRITES:
                raise ValueError(f"unknown optimization {optimization!r}, known: {list(REWRITES)}")
        self.source = source  # the original graph
        self.optimizations = optimizations  # applied to source, in order
        self.log: dict[str, list[str]] = {}  # optimization -> what it changed

        # each rewrite returns a new graph, tensors it didn't change are shared with the previous one,
        # with no optimizations (O0) the graph is the original itself
        graph = source
        for optimization in optimizations:
            self.log[optimization] = []
            graph = REWRITES[optimization](graph, self.log[optimization])
        self.graph = graph

        self.plan = None  # kernels, buffers and launch order, filled once the runtime exists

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
        # displays the rewritten graph, see ostrich.explain.render._render
        return self.graph.display(direction, path, format, show_shapes, show_parameters, show_inputs, view)

    def text(self) -> str:
        # the names of this version, its optimizations and what each one changed, then the rewritten graph:
        #   CompiledGraph 'o1': fuse_elementwise
        #     fuse_elementwise: add + relu -> fused_add_relu (y)
        # a version compiled without a name: CompiledGraph: fuse_elementwise
        title = "CompiledGraph"
        names = self.source.version_names(self.optimizations)
        if names:
            title += " " + ", ".join(f"'{name}'" for name in names)
        header = [f"{title}: {', '.join(self.optimizations) or 'no optimizations'}"]
        for optimization, changes in self.log.items():
            header += [f"  {optimization}: {change}" for change in changes]
        return "\n".join(header) + "\n" + self.graph.text()

    def __str__(self) -> str:
        return self.text()

    def __repr__(self) -> str:
        return f"CompiledGraph(optimizations={self.optimizations}, tensors={len(self.graph.tensors)})"
