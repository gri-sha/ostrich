"""a graph as text, one line per tensor in the order they are computed, it needs nothing but python

inputs
  x   float32[2, 3]
weights
  w   float32[3, 4]  (in memory)
operations
  %0  float32[2, 4]  = matmul(x, w)
  y   float32[2, 4]  = relu(%0)
outputs
  y
"""

from __future__ import annotations

from typing import TYPE_CHECKING

# graph.py imports this file for Graph.text, see the same import in ostrich/ir/graph.py
if TYPE_CHECKING:
    from ostrich.core.host_buffer import HostBuffer
    from ostrich.core.tensor import Tensor
    from ostrich.ir.graph import Graph


def _graph_text(graph: Graph) -> str:
    names = _names(graph)
    name_width = max(len(name) for name in names.values())
    type_width = max(len(_type(tensor)) for tensor in graph.tensors)

    def line(tensor: Tensor, rest: str = "") -> str:
        return f"  {names[id(tensor)]:<{name_width}}  {_type(tensor):<{type_width}}  {rest}".rstrip()

    lines = ["inputs"]
    lines += [line(tensor) for tensor in graph.inputs()] or ["  (none)"]
    lines.append("weights")
    lines += [line(tensor, f"({_where(tensor.host_buffer)})") for tensor in graph.weights() if tensor.host_buffer is not None] or ["  (none)"]
    lines.append("operations")
    for tensor in graph.operations():
        if tensor.operation is None:
            continue
        # the tensor inputs in order, then the parameters
        arguments = [names[id(parent)] for parent in tensor.prev]
        arguments += [f"{key}={value}" for key, value in tensor.operation.parameters().items()]
        lines.append(line(tensor, f"= {tensor.operation.name}({', '.join(arguments)})"))
    if not graph.operations():
        lines.append("  (none)")
    lines.append("outputs")
    lines.append("  " + ", ".join(names[id(tensor)] for tensor in graph.outputs))
    return "\n".join(lines)


def _names(graph: Graph) -> dict[int, str]:
    # every tensor gets a name that points to it alone:
    #  - first the labels, with a suffix for a label that is already taken: w, w.1, w.2
    #  - then %0, %1, ... for the tensors without a label, skipping the names the labels took,
    #    so a tensor labeled "%0" and an unlabeled one never look the same
    names: dict[int, str] = {}
    taken: set[str] = set()
    for tensor in graph.tensors:
        if tensor.label:
            name = tensor.label
            count = 1
            while name in taken:
                name = f"{tensor.label}.{count}"
                count += 1
            taken.add(name)
            names[id(tensor)] = name
    number = 0
    for tensor in graph.tensors:
        if not tensor.label:
            while f"%{number}" in taken:
                number += 1
            names[id(tensor)] = f"%{number}"
            taken.add(f"%{number}")
    return names


def _type(tensor: Tensor) -> str:
    # float32[2, 3], a scalar is float32[]
    return f"{tensor.dtype.value}[{', '.join(str(size) for size in tensor.shape)}]"


def _where(buffer: HostBuffer) -> str:
    # where the values of a weight are: still in the file (lazy), in memory, or zeros allocated on the first access
    if buffer.file is not None:
        return f"file {buffer.file.name} @ {buffer.offset}"
    if buffer.is_loaded():
        return "in memory"
    return "zeros"
