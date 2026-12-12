import inspect

from naughty.live.node import _PaperKwargs, _run_node, live, paper


def test_log_level_defaults_off_on_paper_and_live() -> None:
    for fn in (paper, live, _run_node):
        param = inspect.signature(fn).parameters["log_level"]
        assert param.default is None


def test_log_level_in_paper_kwargs() -> None:
    assert "log_level" in _PaperKwargs.__annotations__
