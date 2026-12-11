"""Lightweight default constants shared across ``naughty.live`` and ``naughty.cli``.

Kept dependency-free so ``naughty.cli._build_parser()`` can reference CLI defaults without
eagerly triggering PEP 810 ``lazy`` imports of ``ops``, ``ledger``, or ``state``.
"""

from typing import Final

DEFAULT_OPS_HOST: Final[str] = "127.0.0.1"
DEFAULT_OPS_PORT: Final[int] = 8790
DEFAULT_OPS_POLL_SECS: Final[float] = 5.0
DEFAULT_OPS_MAX_BODY_BYTES: Final[int] = 65_536

DEFAULT_SQL_MAX_ROWS: Final[int] = 500
DEFAULT_SQL_TIMEOUT_MS: Final[int] = 2_000
DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS: Final[float] = 60.0

DEFAULT_EVENTS_MAX_BYTES: Final[int] = 10 * 1024 * 1024
DEFAULT_EVENTS_BACKUP_COUNT: Final[int] = 5
DEFAULT_WATCHDOG_SECS: Final[int] = 60

__all__ = [
    "DEFAULT_EQUITY_SNAPSHOT_INTERVAL_SECS",
    "DEFAULT_EVENTS_BACKUP_COUNT",
    "DEFAULT_EVENTS_MAX_BYTES",
    "DEFAULT_OPS_HOST",
    "DEFAULT_OPS_MAX_BODY_BYTES",
    "DEFAULT_OPS_POLL_SECS",
    "DEFAULT_OPS_PORT",
    "DEFAULT_SQL_MAX_ROWS",
    "DEFAULT_SQL_TIMEOUT_MS",
    "DEFAULT_WATCHDOG_SECS",
]
