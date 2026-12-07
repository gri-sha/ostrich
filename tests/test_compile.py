"""graph.compile and graph[name]: compiled versions are cached by their optimizations, names are case-insensitive labels"""

import pytest

import ostrich as ostr
from ostrich.ir import compiled_graph


@pytest.fixture
def fake_rewrites(monkeypatch):
    # no real rewrite exists yet: two that copy the graph and say what they did
    def copy(name):
        def rewrite(graph, log):
            log.append(f"{name}: nothing changed")
            return ostr.Graph(graph.outputs)

        return rewrite

    monkeypatch.setitem(compiled_graph.REWRITES, "first", copy("first"))
    monkeypatch.setitem(compiled_graph.REWRITES, "second", copy("second"))


def _graph():
    x = ostr.zeros((2, 3), label="x")
    return (x.sum(1) * 2.0).graph


def test_o0_is_the_original():
    graph = _graph()
    o0 = graph["O0"]
    assert isinstance(o0, ostr.CompiledGraph)
    assert o0.graph is graph
    assert o0.source is graph
    assert o0.optimizations == ()
    assert o0.log == {}


def test_names_are_case_insensitive():
    graph = _graph()
    assert graph["o0"] is graph["O0"]


def test_cached():
    graph = _graph()
    assert graph["O0"] is graph["O0"]
    assert graph.compile([]) is graph["O0"]
    assert list(graph.rewrites) == [()]


def test_named_version(fake_rewrites):
    graph = _graph()
    compiled = graph.compile(["first", "second"], name="Both")
    assert graph["both"] is compiled
    assert graph["BOTH"] is compiled
    assert compiled.optimizations == ("first", "second")
    assert compiled.source is graph
    assert compiled.graph is not graph
    # the log keeps the order the rewrites ran in
    assert list(compiled.log) == ["first", "second"]
    assert compiled.log["first"] == ["first: nothing changed"]


def test_two_names_one_version(fake_rewrites):
    graph = _graph()
    a = graph.compile(["first"], name="a")
    b = graph.compile(["first"], name="b")
    assert a is b
    assert graph["a"] is graph["b"]


def test_order_matters(fake_rewrites):
    graph = _graph()
    assert graph.compile(["first", "second"]) is not graph.compile(["second", "first"])


def test_name_cannot_change_meaning(fake_rewrites):
    graph = _graph()
    graph.compile(["first"], name="mine")
    graph.compile(["first"], name="MINE")
    with pytest.raises(ValueError, match="already means"):
        graph.compile(["second"], name="mine")
    with pytest.raises(ValueError, match="already means"):
        graph.compile(["first"], name="o0")


def test_unknown_name_and_optimization():
    graph = _graph()
    with pytest.raises(KeyError, match="no version named"):
        graph["fast"]
    with pytest.raises(ValueError, match="unknown optimization"):
        graph.compile(["fuse_everything"])
    # a failed compile caches nothing
    assert graph.rewrites == {}


def test_failed_compile_keeps_name_free(fake_rewrites):
    graph = _graph()
    with pytest.raises(ValueError, match="unknown optimization"):
        graph.compile(["frist"], name="mine")
    assert "mine" not in graph.names
    # the retry with the corrected list can use the same name
    assert graph.compile(["first"], name="mine") is graph["mine"]


def test_rebuild_graph_drops_versions(fake_rewrites):
    x = ostr.zeros((2, 3))
    y = x.sum(1)
    y.graph.compile(["first"], name="mine")
    graph = y.rebuild_graph()
    assert graph.rewrites == {}
    assert "mine" not in graph.names


def test_display():
    graph = _graph()
    assert type(graph.display()).__name__ == "Digraph"
    assert graph["O0"].display().source == graph.display().source
