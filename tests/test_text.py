"""print(graph) and print(compiled): the graph as text, without graphviz"""

import subprocess
import sys

import pytest

import ostrich as ostr
from ostrich.ir import compiled_graph


def _example():
    x = ostr.input((2, 3), label="x")
    w = ostr.rand((3, 4), label="w")
    y = (x @ w).relu()
    y.label = "y"
    return y


def test_graph_text():
    assert str(_example().graph) == (
        "inputs\n"
        "  x   float32[2, 3]\n"
        "weights\n"
        "  w   float32[3, 4]  (in memory)\n"
        "operations\n"
        "  %0  float32[2, 4]  = matmul(x, w)\n"
        "  y   float32[2, 4]  = relu(%0)\n"
        "outputs\n"
        "  y"
    )


def test_compiled_header():
    graph = _example().graph
    text = str(graph["o0"])
    # the name as written in LEVELS, not as it was asked for
    assert text.startswith("compiled graph O0: no optimizations\ninputs\n")
    assert text.endswith(graph.text())
    assert graph["O0"].text() == text


def test_compiled_header_with_log(monkeypatch):
    def rewrite(graph, log):
        log.append("nothing changed")
        return ostr.Graph(graph.outputs)

    monkeypatch.setitem(compiled_graph.REWRITES, "first", rewrite)
    monkeypatch.setitem(compiled_graph.REWRITES, "second", rewrite)
    graph = _example().graph
    graph.compile(["first"], name="Mine")
    graph.compile(["first"], name="other")
    lines = graph["mine"].text().splitlines()
    assert lines[:2] == ["compiled graph Mine, other: first", "  first: nothing changed"]
    # a version compiled without a name
    lines = graph.compile(["first", "second"]).text().splitlines()
    assert lines[:3] == ["compiled graph: first, second", "  first: nothing changed", "  second: nothing changed"]


def test_parameters_and_unnamed():
    x = ostr.input((2, 3, 4))
    y = x.sum(1, keepdims=True).transpose((2, 1, 0))
    lines = str(y.graph).splitlines()
    assert lines[1] == "  %0  float32[2, 3, 4]"
    assert lines[5] == "  %1  float32[2, 1, 4]  = sum(%0, axis=1, keepdims=True)"
    assert lines[6] == "  %2  float32[4, 1, 2]  = transpose(%1, axes=(2, 1, 0))"


def test_duplicate_labels_get_a_suffix():
    a = ostr.input((2,), label="a")
    b = ostr.input((2,), label="a")
    lines = str((a + b).graph).splitlines()
    assert lines[1:3] == ["  a    float32[2]", "  a.1  float32[2]"]
    assert lines[6] == "  %0   float32[2]  = add(a, a.1)"


def test_generated_names_skip_labels():
    # a tensor labeled "%0" and an unlabeled one must not both print as %0
    a = ostr.input((2,), label="%0")
    b = ostr.input((2,))
    lines = str((a - b).graph).splitlines()
    assert lines[1:3] == ["  %0  float32[2]", "  %1  float32[2]"]
    assert lines[6] == "  %2  float32[2]  = sub(%0, %1)"


def test_graph_needs_an_output():
    with pytest.raises(ValueError, match="at least one output"):
        ostr.Graph([])


def test_empty_sections_and_scalar():
    x = ostr.input((), label="x")
    lines = str(x.graph).splitlines()
    assert lines == ["inputs", "  x  float32[]", "weights", "  (none)", "operations", "  (none)", "outputs", "  x"]


def test_weight_locations(tmp_path):
    zeros = ostr.zeros((2,), label="z")
    loaded = ostr.from_python([1.0, 2.0], label="m")
    path = tmp_path / "weights.bin"
    path.write_bytes(bytes(16))
    on_file = ostr.from_host_buffer((2,), ostr.HostBuffer.from_file(ostr.float64, path, 0, 16), label="f")
    text = str(ostr.Graph([zeros, loaded, on_file]))
    assert "z  float32[2]  (zeros)" in text
    assert "m  float64[2]  (in memory)" in text
    assert "f  float64[2]  (file weights.bin @ 0)" in text


def test_import_does_not_load_graphviz():
    # graphviz is optional: importing ostrich and printing a graph must work without it
    code = "import sys, ostrich as ostr; print(ostr.input((2,)).graph); assert 'graphviz' not in sys.modules"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_display_without_graphviz(monkeypatch):
    from ostrich.explain import render

    monkeypatch.setattr(render, "find", lambda name: {"found": False})
    with pytest.raises(RuntimeError, match="print\\(graph\\)"):
        _example().graph.display()
