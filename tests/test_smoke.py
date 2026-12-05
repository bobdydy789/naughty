"""Initial bootstrap smoke test for naughty."""

from __future__ import annotations

import naughty as nt


def test_version() -> None:
    assert nt.__version__ == "0.1.0"
