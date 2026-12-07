from __future__ import annotations

import html
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from ostrich.explain import style
from ostrich.ir.operation import Operation
from ostrich.system import find

# graph.py imports this file for Graph.display, see the same import in ostrich/ir/graph.py
# graphviz is optional, render() imports it, print(graph) shows a graph as text without it
if TYPE_CHECKING:
    import graphviz

    from ostrich.core.tensor import Tensor
    from ostrich.ir.graph import Graph

Direction = Literal["down", "up", "right", "left"]

DIRECTIONS: dict[str, str] = {
    "down": "TB",
    "up": "BT",
    "right": "LR",
    "left": "RL",
}


def render(
    graph: Graph,
    direction: Direction = "down",
    path: str | Path | None = None,
    format: str = "svg",
    show_shapes: bool = True,
    show_parameters: bool = True,
    show_inputs: bool = True,
    view: bool = False,
) -> graphviz.Digraph:
    # returns a graphviz.Digraph (jupyter displays it)
    # path: also save it as an image, view: open it in the system image viewer
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {list(DIRECTIONS)}, got {direction!r}")
    if not find("graphviz")["found"]:
        raise RuntimeError("the graphviz package is not installed: uv add graphviz, or print(graph) to see the graph as text")
    import graphviz

    dot = graphviz.Digraph()
    dot.attr(
        rankdir=DIRECTIONS[direction],
        bgcolor=style.BACKGROUND,
        pad="0.1",
        nodesep="0.2",
        ranksep="0.25",
        splines="spline",
    )
    dot.attr("node", fontname=style.FONT, fontsize=str(style.FONT_SIZE), margin="0")
    dot.attr(
        "edge",
        color=style.EDGE_COLOR,
        arrowsize="0.6",
        penwidth="1.0",
        fontname=style.FONT,
        fontsize=str(style.FONT_SIZE),
        fontcolor=style.EDGE_LABEL_COLOR,
    )

    # node names follow the topological order, so the same graph always gives the same dot code
    names: dict[int, str] = {}
    for index, tensor in enumerate(graph.tensors):
        names[id(tensor)] = f"t{index}"
    output_ids = {id(tensor) for tensor in graph.outputs}

    for tensor in graph.tensors:
        name = names[id(tensor)]
        if tensor.operation is None:
            if show_inputs:
                _add_tensor_node(dot, name, tensor, "input", show_shapes, is_output=False)
            continue

        # the label of an output is shown on its output node, not twice
        show_label = id(tensor) not in output_ids
        _add_operation_node(dot, name, tensor, tensor.operation, show_shapes, show_parameters, show_label)
        input_names = tensor.operation.inputs
        for input_name, parent in zip(input_names, tensor.prev, strict=True):
            if parent.operation is None and not show_inputs:
                continue
            # label the edges only when the inputs play different roles, e.g. x and weight
            label = input_name if len(input_names) > 1 else ""
            dot.edge(names[id(parent)], name, label=label)

    # every output gets its own node after the operation that computes it
    for index, tensor in enumerate(graph.outputs):
        output_name = f"out{index}"
        _add_tensor_node(dot, output_name, tensor, "output", show_shapes, is_output=True)
        if tensor.operation is not None or show_inputs:
            dot.edge(names[id(tensor)], output_name)

    if path is not None:
        _save(dot, path, format)
    if view:
        file = _save(dot, Path(tempfile.mkdtemp()) / "graph", "png")
        graphviz.view(file)
    return dot


def _save(dot: graphviz.Digraph, path: str | Path, format: str) -> Path:
    if not find("graphviz_dot")["found"]:
        raise RuntimeError("the graphviz program is not installed: brew install graphviz (macOS), apt install graphviz (linux)")
    path = Path(path)
    if path.suffix != f".{format}":
        path = path.with_name(path.name + f".{format}")
    path.parent.mkdir(parents=True, exist_ok=True)

    # dpi only for pixel images: in svg it scales the whole drawing up
    if format == "png":
        dot = dot.copy()
        dot.attr(dpi=str(style.PNG_DPI))
    dot.render(outfile=path, format=format, cleanup=True)
    return path


# ---------- node labels, written as graphviz html-like labels


def _add_operation_node(
    dot: graphviz.Digraph, name: str, tensor: Tensor, operation: Operation, show_shapes: bool, show_parameters: bool, show_label: bool
) -> None:
    # operation is tensor.operation, passed separately because the caller already checked that it is not None
    fill = style.fill_color(operation)
    color = style.text_color(fill)

    # every line is a list of (text, bold) pieces
    title: list[tuple[str, bool]] = [(operation.name, True)]
    if tensor.label and show_label:
        title.append((" " + tensor.label, False))
    lines = [title]

    parameters = operation.parameters()
    if show_parameters and parameters:
        parameters_text = ", ".join(f"{key}={value}" for key, value in parameters.items())
        lines.append([(parameters_text, False)])
    if show_shapes:
        lines.append([(_shape_text(tensor), False)])

    # graphviz underestimates the width of small text, so the width is set explicitly
    width = style.text_width(_longest_line(lines))
    rows = ""
    for line in lines:
        content = "".join(_text(piece, color, bold) for piece, bold in line)
        rows += f'<TR><TD WIDTH="{width}">{content}</TD></TR>'

    # the outer cell pads the block of lines, the lines themselves have no spacing between them
    label = (
        f'<<TABLE BORDER="1" CELLBORDER="0" CELLSPACING="0" CELLPADDING="{style.NODE_PADDING}" '
        f'BGCOLOR="{fill}" COLOR="{style.border_color(fill)}"><TR><TD>'
        f'<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0" CELLPADDING="0">{rows}</TABLE>'
        f"</TD></TR></TABLE>>"
    )
    dot.node(name, label=label, shape="plain")


def _add_tensor_node(dot: graphviz.Digraph, name: str, tensor: Tensor, default_label: str, show_shapes: bool, is_output: bool) -> None:
    fill = style.OUTPUT_COLOR if is_output else style.INPUT_COLOR
    color = style.text_color(fill)
    lines = [[(tensor.label or default_label, True)]]
    if show_shapes:
        lines.append([(_shape_text(tensor), False)])

    rows = [_text(line[0][0], color, line[0][1]) for line in lines]
    # an ellipse needs about 1.4 times the width of the text inside it
    min_width = style.text_width(_longest_line(lines)) * 1.4 / 72
    dot.node(
        name,
        label="<" + "<BR/>".join(rows) + ">",
        shape="ellipse",
        style="filled",
        fillcolor=fill,
        color=style.border_color(fill),
        penwidth="1",
        width=f"{min_width:.2f}",
        height="0.3",
        margin="0.02,0.02",
    )


def _longest_line(lines: list[list[tuple[str, bool]]]) -> int:
    # number of characters in the longest line
    longest = 0
    for line in lines:
        length = sum(len(piece) for piece, _ in line)
        longest = max(longest, length)
    return longest


def _text(value: str, color: str, bold: bool = False) -> str:
    # every piece of text goes through here, so all of it has the same font
    # the size comes from the node's fontsize: POINT-SIZE here would round 7.5 down to 7
    content = _escape(value)
    if bold:
        content = f"<B>{content}</B>"
    return f'<FONT FACE="{style.FONT}" COLOR="{color}">{content}</FONT>'


def _shape_text(tensor: Tensor) -> str:
    shape = "×".join(str(size) for size in tensor.shape) or "scalar"
    return f"{shape} {tensor.dtype.value}"


def _escape(value: str) -> str:
    return html.escape(str(value))
