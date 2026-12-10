"""reading onnx files without the onnx package: the weights stay in the file until they are needed"""

from ostrich.onnx.importer import UnsupportedOpsError, load
from ostrich.onnx.proto import parse_model

__all__ = ["load", "parse_model", "UnsupportedOpsError"]
