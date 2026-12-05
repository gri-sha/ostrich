"""reading onnx files without the onnx package: the weights stay in the file until they are needed"""

from ostrich.onnx.importer import ImportedModel, UnsupportedOpsError, load_onnx
from ostrich.onnx.proto import parse_model

__all__ = ["load_onnx", "parse_model", "ImportedModel", "UnsupportedOpsError"]
