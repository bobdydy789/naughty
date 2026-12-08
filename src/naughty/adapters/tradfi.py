"""TradFi data-only reference adapters (``ParquetTradFi``, ``YahooTradFi``, ``TradFi``).

Design invariants:
- ALWAYS data-only (``tradeable=False``): symbols provided by TradFi adapters are marked
  as non-tradeable ``reference_symbols`` so cross-venue strategies (e.g. ``TradFi -> HL``)
  can compute signals on ``^VIX``, ``^VXN``, ``NQ=F``, ``QQQ`` while executing strictly
  on crypto/perp venues.
- ZERO lookahead:
  * Daily bars (``date`` column) are stamped at ``16:00 America/New_York`` (US market
    close) in UTC nanoseconds, so any bar on trading day ``D+1`` (including weeknight
    sessions starting ``16:00 ET``) sees ONLY the closed prior US daily close.
  * Intraday bars (``ts_ny`` open timestamp in ``America/New_York``) are shifted by
    ``+bar_duration`` to exact causal bar close in UTC nanoseconds.
"""

import logging
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import polars as pl
lazy import httpx

from naughty.adapters._http import (
    PooledHttpClientMixin,
    RetryPolicy,
    atomic_write_file,
    request_with_retry,
)
from naughty.adapters.base import (
    NY_TZ,
    BaseAdapter,
    coerce_date,
    timeframe_to_ns,
)
from naughty.streams import AdapterCapabilities, AdapterDataBundle
lazy from naughty.strategy import StrategyPlan

logger = logging.getLogger("naughty.adapters.tradfi")

YAHOO_CHART_BASE_URL: Final[str] = "https://query1.finance.yahoo.com/v8/finance/chart"
_YAHOO_DEFAULT_HEADERS: Final[frozendict[str, str]] = frozendict(
    {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
        "Accept": "application/json",
    }
)

# Canonical filename stems for common TradFi parquet conventions (e.g. tradfi_2026/).
_SYMBOL_STEM_ALIASES: Final[frozendict[str, tuple[str, ...]]] = frozendict(
    {
        "^VIX": ("vix", "^vix"),
        "VIX": ("vix", "^vix"),
        "^VXN": ("vxn", "^vxn"),
        "VXN": ("vxn", "^vxn"),
        "NQ=F": ("nqf", "nq=f", "nq_f", "nq"),
        "ES=F": ("esf", "es=f", "es_f", "es"),
        "QQQ": ("qqq",),
        "SPY": ("spy",),
        "^NDX": ("ndx", "^ndx"),
        "NDX": ("ndx", "^ndx"),
        "^IRX": ("irx", "^irx"),
        "IRX": ("irx", "^irx"),
        "^GSPC": ("gspc", "spx", "^gspc"),
        "^TNX": ("tnx", "^tnx"),
    }
)


def _normalize_symbol_stem(symbol: str) -> str:
    return (
        symbol.strip()
        .lower()
        .replace("^", "")
        .replace("=f", "f")
        .replace("=", "_")
        .replace("/", "_")
        .replace(":", "_")
    )


def _candidate_stems(symbol: str) -> tuple[str, ...]:
    upper = symbol.strip().upper()
    aliases = list(_SYMBOL_STEM_ALIASES.get(upper, ()))
    norm = _normalize_symbol_stem(symbol)
    if norm not in aliases:
        aliases.append(norm)
    raw_low = symbol.strip().lower()
    if raw_low not in aliases:
        aliases.append(raw_low)
    return tuple(aliases)


def _date_to_close_ns(date_str: str, close_hour_et: int = 16) -> int:
    d = coerce_date(date_str)
    dt_ny = datetime(d.year, d.month, d.day, close_hour_et, 0, 0, tzinfo=NY_TZ)
    return round(dt_ny.astimezone(UTC).timestamp() * 1_000_000_000)


def _utc_midnight_sec(d: date) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=UTC).timestamp())


def _to_utc_ns_expr(col: str, dtype: pl.DataType) -> pl.Expr:
    if isinstance(dtype, pl.Datetime):
        return pl.col(col).dt.convert_time_zone("UTC").dt.cast_time_unit("ns").cast(pl.Int64)
    return pl.col(col).cast(pl.Int64)


def _standardize_tradfi_frame(
    raw_df: pl.DataFrame,
    *,
    tf: str,
    close_hour_et: int = 16,
) -> pl.DataFrame:
    """Convert raw TradFi parquet/Yahoo DataFrame into causal ``ts_event`` (Int64 ns UTC) OHLCV."""
    if raw_df.is_empty():
        return pl.DataFrame(
            schema={
                "ts_event": pl.Int64,
                "open": pl.Float64,
                "high": pl.Float64,
                "low": pl.Float64,
                "close": pl.Float64,
                "volume": pl.Float64,
            }
        )

    df = raw_df
    step_ns = timeframe_to_ns(tf)

    if "ts_event" in df.columns:
        df = df.with_columns(_to_utc_ns_expr("ts_event", df["ts_event"].dtype).alias("ts_event"))
    elif "ts_ny" in df.columns:
        # Intraday Yahoo/parquet convention: ts_ny is bar OPEN in America/New_York.
        # Shift by +step_ns so ts_event is the exact causal bar CLOSE in UTC ns!
        df = df.with_columns(
            (_to_utc_ns_expr("ts_ny", df["ts_ny"].dtype) + step_ns).alias("ts_event")
        )
    elif "timestamp" in df.columns:
        df = df.with_columns(_to_utc_ns_expr("timestamp", df["timestamp"].dtype).alias("ts_event"))
    elif "date" in df.columns:
        # Daily US close: stamp at 16:00 America/New_York -> UTC ns (strictly causal).
        date_col = df.get_column("date")
        date_dtype = date_col.dtype
        date_expr: pl.Expr | None = None
        if date_dtype == pl.Date:
            date_expr = pl.col("date")
        elif isinstance(date_dtype, pl.Datetime):
            date_expr = pl.col("date").dt.date()
        elif date_dtype in (pl.Utf8, pl.String):
            try:
                parsed_dates = (
                    date_col.str.strip_chars().str.slice(0, 10).str.to_date("%Y-%m-%d", strict=True)
                )
                df = df.with_columns(
                    parsed_dates.cast(pl.Datetime("ns"))
                    .dt.offset_by(f"{close_hour_et}h")
                    .dt.replace_time_zone("America/New_York")
                    .dt.convert_time_zone("UTC")
                    .cast(pl.Int64)
                    .alias("ts_event")
                )
            except pl.exceptions.InvalidOperationError:
                ts_vals = [_date_to_close_ns(str(d), close_hour_et) for d in date_col.to_list()]
                df = df.with_columns(pl.Series("ts_event", ts_vals, dtype=pl.Int64))
        else:
            ts_vals = [_date_to_close_ns(str(d), close_hour_et) for d in date_col.to_list()]
            df = df.with_columns(pl.Series("ts_event", ts_vals, dtype=pl.Int64))
        if date_expr is not None:
            df = df.with_columns(
                date_expr.cast(pl.Datetime("ns"))
                .dt.offset_by(f"{close_hour_et}h")
                .dt.replace_time_zone("America/New_York")
                .dt.convert_time_zone("UTC")
                .cast(pl.Int64)
                .alias("ts_event")
            )
    else:
        raise ValueError(
            "TradFi frame missing timestamp column (expected ts_event, ts_ny, timestamp, or date)"
            f"; got {df.columns}"
        )

    out_cols: list[pl.Expr] = [pl.col("ts_event").cast(pl.Int64)]
    for col in ("open", "high", "low", "close"):
        if col in df.columns:
            out_cols.append(pl.col(col).cast(pl.Float64).alias(col))
        elif "close" in df.columns:
            out_cols.append(pl.col("close").cast(pl.Float64).alias(col))
        else:
            raise ValueError(f"TradFi frame missing required column {col!r}")
    if "volume" in df.columns:
        out_cols.append(pl.col("volume").cast(pl.Float64).fill_null(0.0).alias("volume"))
    else:
        out_cols.append(pl.lit(0.0, dtype=pl.Float64).alias("volume"))

    return (
        df.select(out_cols)
        .filter(pl.col("close").is_not_null() & pl.col("close").is_finite())
        .sort("ts_event")
        .unique(subset=["ts_event"], keep="last", maintain_order=True)
    )


def _infer_tf_from_filename(path: Path, default_tf: str = "1d") -> str:
    stem = path.stem.lower()
    for suffix in ("_1m", "_3m", "_5m", "_15m", "_30m", "_1h", "_4h", "_1d", "_1w"):
        if stem.endswith(suffix):
            return suffix[1:]
    return default_tf


def _filter_date_range(
    df: pl.DataFrame,
    start: str | None,
    end: str | None,
    *,
    lookback_days: int = 10,
) -> pl.DataFrame:
    if df.is_empty() or (start is None and end is None):
        return df
    out = df
    if start is not None:
        # Include a small prior lookback buffer so prior-day daily closes exist on day 1.
        t0 = _utc_midnight_sec(coerce_date(start) - timedelta(days=lookback_days)) * 1_000_000_000
        out = out.filter(pl.col("ts_event") >= t0)
    if end is not None:
        t1 = _utc_midnight_sec(coerce_date(end) + timedelta(days=2)) * 1_000_000_000
        out = out.filter(pl.col("ts_event") <= t1)
    return out


class _TradFiBaseAdapter(BaseAdapter):
    """Shared base for data-only TradFi reference adapters (always ``tradeable=False``)."""

    _supports_live: bool = False
    _symbols: frozenset[str] | None = None

    def capabilities(self) -> AdapterCapabilities:
        return AdapterCapabilities(
            name=self._name,
            provides_ohlcv=True,
            provides_streams=frozenset(),
            resolutions=frozenset({"bar"}),
            supports_execution=False,
            supports_live=self._supports_live,
            tradeable=False,
            symbols=self._symbols,
        )

    @staticmethod
    def _build_tradfi_bundle(
        bars: dict[str, dict[str, pl.DataFrame]],
    ) -> AdapterDataBundle | None:
        if not bars:
            return None
        return AdapterDataBundle(
            bars=bars,
            instruments={sym: f"{_normalize_symbol_stem(sym).upper()}.TRADFI" for sym in bars},
            tradeable_symbols=frozenset(),
            reference_symbols=frozenset(bars),
        )


class ParquetTradFi(_TradFiBaseAdapter):
    """Local Parquet data-only reference adapter for TradFi (``^VIX``, ``^VXN``, ``NQ=F``, ``QQQ``).

    Always sets ``tradeable=False`` so TradFi reference symbols are routed strictly as
    read-only data feeds into ``CompiledTape`` and never traded on crypto venues.

    Args:
        dir_or_map: Either a directory containing parquet files (e.g. ``tradfi_2026/`` with
            ``vix_1d.parquet``, ``vxn_1d.parquet``, ``nqf_1h.parquet``, ``qqq_1h.parquet``)
            or an explicit mapping ``{symbol: path_or_df}`` (or ``{symbol: {tf: path_or_df}}``).
        symbols: Optional explicit subset of symbols this adapter serves.
        default_tf: Default timeframe when filename has no ``_<tf>`` suffix (default ``"1d"``).
        causal_daily_close_hour_et: US Eastern hour at which daily closes become known
            (default ``16``, i.e. ``16:00 America/New_York``).
    """

    _name = "parquet_tradfi"

    def __init__(
        self,
        dir_or_map: str | Path | Mapping[str, str | Path | pl.DataFrame | Mapping[str, Any]],
        *,
        symbols: Sequence[str] | None = None,
        default_tf: str = "1d",
        causal_daily_close_hour_et: int = 16,
    ) -> None:
        self._default_tf = default_tf.strip().lower()
        self._close_hour_et = int(causal_daily_close_hour_et)
        self._dir: Path | None = None
        self._explicit_map: dict[str, dict[str, Path | pl.DataFrame]] = {}
        self._discovered_files: dict[str, dict[str, Path]] = {}

        if isinstance(dir_or_map, (str, Path)):
            self._dir = Path(dir_or_map)
            if self._dir.is_dir():
                self._scan_directory(self._dir)
        elif isinstance(dir_or_map, Mapping):
            for sym, target in dir_or_map.items():
                if isinstance(target, Mapping):
                    self._explicit_map[sym] = {
                        str(tf).lower(): (v if isinstance(v, pl.DataFrame) else Path(v))
                        for tf, v in target.items()
                    }
                elif isinstance(target, pl.DataFrame):
                    self._explicit_map[sym] = {self._default_tf: target}
                else:
                    p = Path(target)
                    inferred = _infer_tf_from_filename(p, self._default_tf)
                    self._explicit_map[sym] = {inferred: p}
        else:
            raise TypeError(
                "ParquetTradFi expects a directory path or symbol mapping, "
                f"got {type(dir_or_map).__name__}"
            )

        if symbols is not None:
            self._symbols: frozenset[str] | None = frozenset(symbols)
        elif self._explicit_map:
            self._symbols = frozenset(self._explicit_map.keys())
        else:
            # Directory mode: dynamically match known aliases or any matching stem on disk.
            self._symbols = None

    def _scan_directory(self, directory: Path) -> None:
        for pq_path in sorted(directory.glob("*.parquet")):
            stem = pq_path.stem.lower()
            tf = _infer_tf_from_filename(pq_path, self._default_tf)
            base_stem = stem[: -(len(tf) + 1)] if stem.endswith(f"_{tf}") else stem
            self._discovered_files.setdefault(base_stem, {})[tf] = pq_path

    def __repr__(self) -> str:
        if self._dir is not None:
            return f"ParquetTradFi(dir={str(self._dir)!r}, default_tf={self._default_tf!r})"
        return f"ParquetTradFi(symbols={sorted(self._explicit_map)!r})"

    def _resolve_sources_for_symbol(self, symbol: str) -> dict[str, Path | pl.DataFrame]:
        if symbol in self._explicit_map:
            return self._explicit_map[symbol]
        for stem in _candidate_stems(symbol):
            if stem in self._discovered_files:
                return dict(self._discovered_files[stem])
        return {}

    def can_provide_symbol(self, symbol: str) -> bool:
        if self._symbols is not None and symbol not in self._symbols:
            return False
        return bool(self._resolve_sources_for_symbol(symbol))

    def load_backtest(
        self,
        plan: StrategyPlan | object | None,
        *,
        timeframe: str,
        symbols: Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> AdapterDataBundle | None:
        target_syms = (
            list(symbols)
            if symbols is not None
            else list(
                getattr(plan, "reference_symbols", ()) or getattr(plan, "referenced_symbols", ())
            )
        )
        if not target_syms and self._explicit_map:
            target_syms = list(self._explicit_map.keys())

        requested_tfs: set[str] = {timeframe.strip().lower()}
        plan_tfs = getattr(plan, "timeframes", None)
        if plan_tfs:
            requested_tfs.update(str(tf).strip().lower() for tf in plan_tfs)

        bars: dict[str, dict[str, pl.DataFrame]] = {}
        for sym in target_syms:
            sources = self._resolve_sources_for_symbol(sym)
            if not sources:
                continue

            # Pick requested TFs that exist; otherwise prefer default_tf ("1d") so daily
            # macro ratios (^VIX/^VXN) stay on identical frequency unless .tf("1h") is used.
            chosen_tfs = [tf for tf in sources if tf in requested_tfs]
            if not chosen_tfs:
                for cand in (self._default_tf, "1d", "1h"):
                    if cand in sources:
                        chosen_tfs = [cand]
                        break
                else:
                    chosen_tfs = [sorted(sources, key=timeframe_to_ns)[0]]

            sym_frames: dict[str, pl.DataFrame] = {}
            for tf in chosen_tfs:
                src = sources[tf]
                raw = src if isinstance(src, pl.DataFrame) else pl.read_parquet(src)
                std = _standardize_tradfi_frame(raw, tf=tf, close_hour_et=self._close_hour_et)
                std = _filter_date_range(std, start, end)
                if not std.is_empty():
                    sym_frames[tf] = std

            if sym_frames:
                bars[sym] = sym_frames

        return self._build_tradfi_bundle(bars)


def _parse_yahoo_chart_polars(payload: Mapping[str, Any], *, interval: str) -> pl.DataFrame:
    """Parse Yahoo Finance ``/v8/finance/chart`` JSON into a raw Polars DataFrame."""
    chart = payload.get("chart") or {}
    results = chart.get("result") or []
    if not results:
        return pl.DataFrame()
    res0 = results[0]
    timestamps = res0.get("timestamp") or []
    indicators = res0.get("indicators") or {}
    quotes = indicators.get("quote") or []
    if not timestamps or not quotes:
        return pl.DataFrame()

    quote = quotes[0]
    iv = interval.strip().lower()
    time_col: tuple[str, list[str] | list[int]]
    if iv == "1d":
        time_col = (
            "date",
            [
                datetime.fromtimestamp(int(ts), tz=UTC).astimezone(NY_TZ).date().isoformat()
                for ts in timestamps
            ],
        )
    else:
        step_ns = timeframe_to_ns(iv)
        time_col = ("ts_event", [int(ts) * 1_000_000_000 + step_ns for ts in timestamps])
    raw = pl.DataFrame(
        {
            time_col[0]: time_col[1],
            **{k: quote.get(k) for k in ("open", "high", "low", "close", "volume")},
        }
    )
    return _standardize_tradfi_frame(raw, tf=iv)


class YahooTradFi(PooledHttpClientMixin, _TradFiBaseAdapter):
    """Yahoo Finance data-only reference adapter for TradFi (``^VIX``, ``^VXN``, ``NQ=F``, ``QQQ``).

    Always sets ``tradeable=False``. Supports pooled HTTP connections with bounded retries,
    atomic local Parquet caching (``cache_dir``), context-manager cleanup, and live/paper
    polling via ``fetch_latest()``.
    """

    _name = "yahoo_tradfi"
    _supports_live = True

    def __init__(
        self,
        symbols: Sequence[str],
        *,
        cache_dir: str | Path | None = None,
        interval: str = "1d",
        lookback_days: int = 30,
        timeout: float = 20.0,
        transport: httpx.BaseTransport | None = None,
        retries: int = 3,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        if not symbols:
            raise ValueError("YahooTradFi requires at least one symbol (e.g. ['^VIX', '^VXN'])")
        self._symbols_tuple = tuple(symbols)
        self._symbols = frozenset(self._symbols_tuple)
        self._cache_dir = Path(cache_dir) if cache_dir is not None else None
        self._interval = interval.strip().lower()
        self._lookback_days = max(1, int(lookback_days))
        self._timeout = float(timeout)
        self._retry_policy = RetryPolicy(
            retries=max(1, int(retries)),
            status_backoff_factor=0.15,
            transport_backoff_factor=0.15,
            exponential=True,
            jitter=0.1,
            min_delay=0.05,
            max_delay=5.0,
        )
        self._sleeper = sleeper
        self._init_http_pool(
            timeout=self._timeout,
            headers=_YAHOO_DEFAULT_HEADERS,
            transport=transport,
        )

    def __repr__(self) -> str:
        return (
            f"YahooTradFi(symbols={list(self._symbols_tuple)!r}, "
            f"interval={self._interval!r}, cache_dir={str(self._cache_dir)!r})"
        )

    def _cache_path(self, symbol: str, interval: str) -> Path | None:
        if self._cache_dir is None:
            return None
        stem = _normalize_symbol_stem(symbol)
        return self._cache_dir / f"{stem}_{interval}.parquet"

    def fetch_symbol(
        self,
        symbol: str,
        start_date: date | str,
        end_date: date | str,
        *,
        interval: str | None = None,
    ) -> pl.DataFrame:
        """Fetch causal OHLCV bars for ``symbol`` from Yahoo Finance (with optional cache)."""
        iv = (interval or self._interval).strip().lower()
        cache_file = self._cache_path(symbol, iv)
        if cache_file is not None and cache_file.is_file():
            cached = pl.read_parquet(cache_file)
            std = _standardize_tradfi_frame(cached, tf=iv)
            filtered = _filter_date_range(
                std, str(coerce_date(start_date)), str(coerce_date(end_date))
            )
            if not filtered.is_empty():
                return filtered

        t1 = _utc_midnight_sec(coerce_date(start_date) - timedelta(days=10))
        t2 = _utc_midnight_sec(coerce_date(end_date) + timedelta(days=2))
        quoted = urllib.parse.quote(symbol, safe="")
        url = f"{YAHOO_CHART_BASE_URL}/{quoted}"
        params = {"period1": t1, "period2": t2, "interval": iv, "includePrePost": "false"}
        client = self._get_http_client(self._timeout)
        resp = request_with_retry(
            client,
            "GET",
            url,
            policy=self._retry_policy,
            sleeper=self._sleeper,
            service_label="YahooTradFi",
            params=params,
        )
        df = _parse_yahoo_chart_polars(resp.json(), interval=iv)

        if cache_file is not None and not df.is_empty():
            atomic_write_file(cache_file, df.write_parquet)

        return df

    def fetch_latest(self) -> dict[str, dict[str, float]]:
        """Fetch the latest closed bar values for each configured symbol (for live/paper)."""
        today = datetime.now(tz=NY_TZ).date()
        start_d = today - timedelta(days=max(10, self._lookback_days))
        out: dict[str, dict[str, float]] = {}
        for sym in self._symbols_tuple:
            try:
                df = self.fetch_symbol(sym, start_d, today)
                if not df.is_empty():
                    last = df.row(-1, named=True)
                    out[sym] = {
                        k: float(last[k])
                        for k in ("open", "high", "low", "close", "volume", "ts_event")
                    }
            except Exception as exc:
                logger.warning("YahooTradFi.fetch_latest failed for %s: %s", sym, exc)
                continue
        return out

    def load_backtest(
        self,
        plan: StrategyPlan | object | None,
        *,
        timeframe: str,
        symbols: Sequence[str] | None = None,
        start: str | None = None,
        end: str | None = None,
    ) -> AdapterDataBundle | None:
        del plan, timeframe
        target_syms = (
            [s for s in symbols if self._symbols is not None and s in self._symbols]
            if symbols is not None
            else list(self._symbols_tuple)
        )
        if not target_syms:
            return None

        today = datetime.now(tz=NY_TZ).date()
        start_d = (
            coerce_date(start)
            if start is not None
            else (today - timedelta(days=self._lookback_days))
        )
        end_d = coerce_date(end) if end is not None else today

        bars: dict[str, dict[str, pl.DataFrame]] = {}
        for sym in target_syms:
            df = self.fetch_symbol(sym, start_d, end_d)
            if not df.is_empty():
                bars[sym] = {self._interval: df}

        return self._build_tradfi_bundle(bars)


def TradFi(
    dir_or_map: str | Path | Mapping[str, Any] | None = None,
    *,
    symbols: Sequence[str] | None = None,
    cache_dir: str | Path | None = None,
    interval: str = "1d",
    default_tf: str = "1d",
    lookback_days: int = 30,
) -> ParquetTradFi | YahooTradFi:
    """Smart factory returning ``ParquetTradFi`` (local files) or ``YahooTradFi`` (live/HTTP).

    Examples:
        - ``nt.TradFi("/path/to/tradfi_2026")`` -> ``ParquetTradFi``
        - ``nt.TradFi({"^VIX": "vix_1d.parquet"})`` -> ``ParquetTradFi``
        - ``nt.TradFi(symbols=["^VIX", "^VXN"], cache_dir=".cache")`` -> ``YahooTradFi``
    """
    if dir_or_map is not None:
        return ParquetTradFi(dir_or_map, symbols=symbols, default_tf=default_tf)
    if symbols is not None:
        return YahooTradFi(
            symbols,
            cache_dir=cache_dir,
            interval=interval,
            lookback_days=lookback_days,
        )
    raise ValueError(
        "TradFi() requires either dir_or_map (local parquet dir/map) or symbols=['^VIX', ...]"
    )


__all__ = [
    "YAHOO_CHART_BASE_URL",
    "ParquetTradFi",
    "TradFi",
    "YahooTradFi",
]
