import gc
import importlib
from types import SimpleNamespace
from typing import Any, cast
lazy from pathlib import Path

import pytest
from nautilus_trader.common import LoggerConfig, LogLevel

import naughty as nt


def _patch_live_node(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, tuple[Any, ...]]]:
    calls: list[tuple[str, tuple[Any, ...]]] = []
    node = SimpleNamespace(
        add_actor=lambda _actor: None,
        add_strategy=lambda _strat: None,
        handle=lambda: SimpleNamespace(stop=lambda: None),
        run=lambda: None,
        dispose=lambda: None,
    )

    class _FakeBuilder:
        def __getattr__(self, name: str) -> Any:
            def _record(*args: Any, **_kwargs: Any) -> _FakeBuilder:
                calls.append((name, args))
                return self

            return _record

        def build(self) -> Any:
            return node

    monkeypatch.setattr(
        importlib.import_module("naughty.live"),
        "LiveNode",
        SimpleNamespace(builder=lambda *_a, **_kw: _FakeBuilder()),
    )
    return calls


def _dummy_strategy() -> nt.Strategy:
    return nt.Strategy("log_level_probe").use(nt.Hyperliquid(hip3=False)).weights(nt.close * 0.0)


@pytest.mark.parametrize(
    ("runner", "extra_kwargs", "expected_level"),
    [
        (nt.paper, {}, None),
        (nt.paper, {"log_level": " warning "}, LogLevel.WARNING),
        (
            nt.live,
            {"private_key": "0x" + "44" * 32, "confirm_live": True, "log_level": "error"},
            LogLevel.ERROR,
        ),
        (nt.signal_feed, {"port": 0, "announce": False, "log_level": "off"}, LogLevel.OFF),
    ],
)
def test_log_level_wiring(
    monkeypatch: pytest.MonkeyPatch,
    runner: Any,
    extra_kwargs: dict[str, Any],
    expected_level: LogLevel | None,
) -> None:
    """log_level=None skips with_logging; explicit levels configure LoggerConfig across runners."""
    calls = _patch_live_node(monkeypatch)
    try:
        runner(_dummy_strategy(), timeframe="1m", symbol="BTC", **extra_kwargs)

        logging_cfgs = [args[0] for name, args in calls if name == "with_logging"]
        if expected_level is None:
            assert logging_cfgs == []
        else:
            assert len(logging_cfgs) == 1
            assert isinstance(logging_cfgs[0], LoggerConfig)
            assert logging_cfgs[0].stdout_level == expected_level
            assert logging_cfgs[0].print_config is False
    finally:
        calls.clear()
        gc.collect()


@pytest.mark.parametrize("bad", ["", "   ", "BOGUS", 123, True])
def test_log_level_rejects_invalid_values_eagerly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad: object,
) -> None:
    """Invalid log_level fails fast before creating state_dir or invoking LiveNode.builder."""
    strat = _dummy_strategy()
    calls = _patch_live_node(monkeypatch)
    state_dir = tmp_path / "should_not_exist"

    with pytest.raises(ValueError, match="log_level"):
        nt.paper(
            strat, timeframe="1m", symbol="BTC", state_dir=state_dir, log_level=cast("Any", bad)
        )
    with pytest.raises(ValueError, match="log_level"):
        nt.live(
            strat,
            timeframe="1m",
            symbol="BTC",
            confirm_live=True,
            state_dir=state_dir,
            log_level=cast("Any", bad),
        )

    assert not state_dir.exists()
    assert calls == []
