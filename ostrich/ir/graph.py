class Graph:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.tensors = _topological_order(self.outputs)

    def inputs(self):
        return [tensor for tensor in self.tensors if tensor.operation is None]

    def operations(self):
        return [tensor for tensor in self.tensors if tensor.operation is not None]


def _topological_order(outputs):
    # every tensor comes after all the tensors it depends on
    # iterative depth first search, so that deep graphs don't hit the recursion limit
    order = []
    visited = set()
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
            for parent in reversed(tensor.prev):
                if id(parent) not in visited:
                    stack.append((parent, False))
    return order
