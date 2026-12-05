import math

from ostrich.ir import operation as op

# design rules:
#  - one hue per operation kind, shades of it for subtypes
#  - only pastel colors: light and soft fills, never strong saturated ones (e.g. #f4a3a3, not #e31a1c)
#  - text and border colors are derived from the fill, in the same hue:
#    light fill -> very dark text, dark fill -> very light text
#  - one monospace font, one size and one color (per node) for all the text,
#    the only accent is bold: the operation name and the tensor name are bold, the rest is regular


# fill color of the nodes, keys are operation classes
# a base class covers all its subclasses unless a subclass has its own entry,
# e.g. AddConst uses the ElementwiseConst color
OPERATION_COLORS: dict[type[op.Operation], str] = {
    # elementwise: blue
    op.ElementwiseBinary: "#8fbce6",
    op.BatchNorm: "#aacbec",
    op.ElementwiseConst: "#c6def3",
    op.ElementwiseUnary: "#e0edf9",
    # reduction: orange
    op.Sum: "#f9c48a",
    op.Max: "#fde0b8",
    # matmul: red
    op.Matmul: "#f4a3a3",
    # convolution: purple
    op.Conv2d: "#c3b1e1",
    # pooling: green
    op.MaxPool2d: "#9ed99a",
    op.AvgPool2d: "#d3efc9",
    # layout: gray
    op.Transpose: "#c8c8c8",
    op.Reshape: "#e2e2e2",
}

DEFAULT_COLOR = "#eeeeee"
INPUT_COLOR = "#ffffff"
OUTPUT_COLOR = "#fff2b3"

EDGE_COLOR = "#8a8a8a"
EDGE_LABEL_COLOR = "#6a6a6a"
BACKGROUND = "#ffffff"

FONT = "DejaVu Sans Mono, monospace"
# graphviz measures text in steps of 1 pixel (0.75 pt) per character, so the size must make
# CHAR_WIDTH * FONT_SIZE a multiple of 0.75 (sizes 6.25, 7.5, 8.75, 10, ...),
# otherwise the text is not centered in svg
FONT_SIZE = 7.5
CHAR_WIDTH = 0.6  # width of one character of a monospace font, as a fraction of the font size
NODE_PADDING = 3  # space between the text and the border of a node, in points

PNG_DPI = 200


def text_width(num_characters: int) -> int:
    # exact width in points, possible because the font is monospace
    return math.ceil(num_characters * CHAR_WIDTH * FONT_SIZE)


def fill_color(operation: op.Operation) -> str:
    # walks from the class itself up to its base classes and takes the first match
    for cls in type(operation).__mro__:
        color = OPERATION_COLORS.get(cls)
        if color is not None:
            return color
    return DEFAULT_COLOR


# ---------- colors derived from the fill


def text_color(fill: str) -> str:
    if _is_light(fill):
        return _mix(fill, "#000000", 0.78)
    return _mix(fill, "#ffffff", 0.88)


def border_color(fill: str) -> str:
    return _mix(fill, "#000000", 0.35)


def _is_light(color: str) -> bool:
    red, green, blue = _to_rgb(color)
    # perceived brightness, green looks brighter than red and blue
    return 0.299 * red + 0.587 * green + 0.114 * blue > 150


def _mix(color: str, other: str, amount: float) -> str:
    # amount = 0 gives color, amount = 1 gives other
    result = []
    for channel, other_channel in zip(_to_rgb(color), _to_rgb(other), strict=True):
        result.append(round(channel + (other_channel - channel) * amount))
    return "#" + "".join(f"{channel:02x}" for channel in result)


def _to_rgb(color: str) -> tuple[int, int, int]:
    return int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
