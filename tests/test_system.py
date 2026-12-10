"""the checks of what is installed: CUDA libraries are found by loading them, on Linux only"""

import pytest

import ostrich as ostr


# a test that takes this fixture gets None, it only needs the empty caches
@pytest.fixture
def fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    # every check runs once and is cached, a test that changes the machine needs empty caches
    monkeypatch.setattr(ostr.sys, "_cache", {})
    monkeypatch.setattr(ostr.sys.loading, "_libraries", {})


def test_unknown_component():
    with pytest.raises(ValueError, match="unknown component"):
        ostr.sys.find("cudnn_frontend")


def test_not_linux(fresh: None, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(ostr.sys.platform, "system", lambda: "Darwin")
    with pytest.raises(OSError, match="only on Linux"):
        ostr.sys.load("nvrtc")
    nvrtc = ostr.sys.find("nvrtc")
    assert not nvrtc["found"]
    assert "only on Linux" in nvrtc["error"]
    assert ostr.sys.problems() == ["ostrich needs Linux and an NVIDIA GPU, this is Darwin"]


def test_library_not_found(fresh: None, monkeypatch: pytest.MonkeyPatch):
    # on Linux, a library that is nowhere: the error says where it was looked for
    monkeypatch.setattr(ostr.sys.platform, "system", lambda: "Linux")
    monkeypatch.setitem(ostr.sys.loading._FILE_NAMES, "nvrtc", ["libostrich-missing.so.1"])
    nvrtc = ostr.sys.find("nvrtc")
    assert not nvrtc["found"]
    assert "libostrich-missing.so.1" in nvrtc["error"]
    assert "pip wheels" in nvrtc["error"]


@pytest.mark.skipif(not ostr.sys.find("gpu")["found"], reason="needs an NVIDIA GPU")
def test_ready_on_a_gpu_machine():
    assert ostr.sys.problems() == []
    assert ostr.sys.find("nvrtc")["supported_archs"]
