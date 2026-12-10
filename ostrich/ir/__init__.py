"""operations and graphs: what the compiler works on"""

# imported here so that ostr.ir.Graph, ostr.ir.operation, ... can be used after import ostrich as ostr
from ostrich.ir import compiled_graph, graph, operation
from ostrich.ir.compiled_graph import CompiledGraph
from ostrich.ir.graph import Graph

__all__ = ["Graph", "CompiledGraph", "compiled_graph", "graph", "operation"]
