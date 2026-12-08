"""Local Parquet / legacy NQ cache discovery and session loading for 0xArchive."""

import json
import math
import os
import re
import urllib.parse
from datetime import UTC, date, datetime, timedelta
from typing import Final
lazy from collections.abc import Iterable, Mapping, Sequence
lazy from pathlib import Path

import numpy as np
import polars as pl

from naughty.adapters._http import atomic_write_file
from naughty.adapters.base import coerce_date, weeknight_session_close_ms
from naughty.adapters.hyperliquid import canonical_hl_coin

LEGACY_BOOK_SCALE: Final[float] = 1000.0
CONSOLIDATED_1H_BARS_FILE: Final[str] = "hl_1h_all.parquet"
CONSOLIDATED_FUNDING_FILE: Final[str] = "hl_funding_all.parquet"
CONSOLIDATED_OI_IMPACT_FILE: Final[str] = "hl_oi_impact_1h.parquet"
_HOUR_NS: Final[int] = 3_600_000_000_000
_MIN_NS: Final[int] = 60_000_000_000
_CACHE_COVERAGE_KEY: Final[str] = "naughty_stream_coverage"
_OHLCV_COVERAGE_KEY: Final[str] = "__ohlcv__"
_BASE_BAR_COLS: Final[frozenset[str]] = frozenset(
    {"ts_event", "open", "high", "low", "close", "volume"}
)
_CONSOLIDATED_OI_STREAMS: Final[frozenset[str]] = frozenset(
    {
        "oi",
        "oi_one_side_usd",
        "mark_px",
        "oracle_px",
        "mid_px",
        "impact_bid",
        "impact_ask",
        "impact_spread_bps",
        "spread",
        "premium",
    }
)
_DATE_RE: Final[re.Pattern[str]] = re.compile(r"(\d{8})")
_FLOW_COLUMN_SPECS: Final[tuple[tuple[str, tuple[str, ...]], ...]] = (
    ("buy_vol", ("buy_vol", "buy")),
    ("sell_vol", ("sell_vol", "sell")),
)
_DERIV_COLUMN_SPECS: Final[tuple[tuple[str, tuple[str, ...]], ...]] = (
    ("oi", ("oi", "open_interest")),
    ("premium", ("premium",)),
    ("funding", ("funding", "fr", "funding_rate")),
    ("oracle_px", ("oracle_px", "oracle", "oracle_price")),
    ("mark_px", ("mark_px", "mark", "mark_price")),
    ("liq_buy_usd", ("liq_buy_usd",)),
    ("liq_sell_usd", ("liq_sell_usd",)),
    ("force_cancels", ("force_cancels", "orders_force_canceled")),
)
_DERIV_STREAMS: Final[frozenset[str]] = frozenset(name for name, _ in _DERIV_COLUMN_SPECS)


def _parse_ymd_token(token: str) -> date | None:
    if len(token) != 8 or not token.isdigit():
        return None
    try:
        return date(int(token[:4]), int(token[4:6]), int(token[6:8]))
    except ValueError:
        return None


def _extract_date_from_name(path: Path) -> date | None:
    if path.name.startswith("."):
        return None
    for token in reversed(_DATE_RE.findall(path.stem)):
        if (parsed := _parse_ymd_token(token)) is not None:
            return parsed
    return None


def _is_prefix_dated_parquet(path: Path, prefix: str) -> bool:
    """Return ``True`` iff ``path`` is ``<prefix>_YYYYMMDD.parquet`` (no prefix collisions)."""
    if path.name.startswith(".") or not path.stem.startswith(tag := f"{prefix}_"):
        return False
    return _parse_ymd_token(path.stem[len(tag) :]) is not None


def _is_legacy_xyz100(symbol: str | None) -> bool:
    if symbol is None:
        return True
    return canonical_hl_coin(symbol).upper() in ("XYZ:XYZ100", "XYZ100")


def _symbol_file_prefixes(symbol: str) -> tuple[str, ...]:
    """Return ordered filename/subdir stem candidates for a Hyperliquid coin."""
    coin = canonical_hl_coin(symbol)
    cands: list[str] = []
    if ":" in coin:
        after_colon = coin.split(":", 1)[1]
        cands.extend((after_colon, after_colon.upper(), coin.replace(":", "_"), coin))
    cands.extend((coin, coin.upper()))
    return tuple(dict.fromkeys(c for c in cands if c))


def _has_prefix_dated_files(directory: Path, prefix: str) -> bool:
    return any(_is_prefix_dated_parquet(p, prefix) for p in directory.glob(f"{prefix}_*.parquet"))


def _match_symbol_glob(directory: Path, symbol: str | None) -> tuple[str, float] | None:
    """Resolve ``(glob_pattern, book_scale)`` strictly scoped to ``symbol``."""
    if not directory.is_dir():
        return None
    prefixes = _symbol_file_prefixes(symbol) if symbol is not None else ("XYZ100",)
    for prefix in prefixes:
        if _has_prefix_dated_files(directory, prefix):
            return f"{prefix}_*.parquet", 1.0
    if _is_legacy_xyz100(symbol) and _has_prefix_dated_files(directory, "NQ"):
        return "NQ_*.parquet", LEGACY_BOOK_SCALE
    return None


def _has_visible_parquet(directory: Path) -> bool:
    return directory.is_dir() and any(
        not p.name.startswith(".") for p in directory.glob("*.parquet")
    )


def _resolve_symbol_subdir(
    root: Path,
    symbol: str | None,
    *,
    deriv_dir: Path | None,
) -> tuple[Path, Path | None, str, float] | None:
    """Check per-symbol subdirectory layouts (``root/<sym>/`` or ``root/<sym>/bars_1m/``)."""
    if symbol is None or not root.is_dir():
        return None
    for prefix in _symbol_file_prefixes(symbol):
        sym_dir = root / prefix
        if not sym_dir.is_dir():
            continue
        bars_sub = sym_dir / "bars_1m"
        if _has_visible_parquet(bars_sub):
            return bars_sub, deriv_dir or (sym_dir / "deriv"), "*.parquet", 1.0
        if _has_visible_parquet(sym_dir):
            return sym_dir, deriv_dir, "*.parquet", 1.0
    return None


def _resolve_local_dirs(
    cache_dir: Path | None,
    legacy_nq_dir: Path | None,
    bars_dir: Path | None,
    deriv_dir: Path | None,
    *,
    symbol: str | None = None,
) -> tuple[Path | None, Path | None, str, float, bool]:
    """Resolve ``(bars_dir, deriv_dir, glob_pattern, book_scale, is_symbol_scoped_deriv)``.

    Strictly enforces symbol isolation: non-XYZ100 symbols will NEVER silently load
    ``XYZ100_*.parquet`` or legacy ``NQ_*.parquet`` files.
    """
    if bars_dir is not None:
        if (sub := _resolve_symbol_subdir(bars_dir, symbol, deriv_dir=deriv_dir)) is not None:
            return (*sub, True)
        if (matched := _match_symbol_glob(bars_dir, symbol)) is not None:
            return bars_dir, deriv_dir, matched[0], matched[1], False
        return None, deriv_dir, "", 1.0, False

    if legacy_nq_dir is not None:
        if not _is_legacy_xyz100(symbol):
            return None, deriv_dir, "", 1.0, False
        base = legacy_nq_dir
        b_dir = (
            base if _has_prefix_dated_files(base, "NQ") else (base / "bars_hl_weeknight_full2026")
        )
        d_dir = deriv_dir
        if d_dir is None:
            for root_cand in (base, base.parent):
                if (cand := root_cand / "hl_xyz100_deriv_full2026").is_dir():
                    d_dir = cand
                    break
        return b_dir, d_dir, "NQ_*.parquet", LEGACY_BOOK_SCALE, False

    if cache_dir is not None:
        # 1. Per-symbol subdirectory inside cache_dir (e.g. cache_dir/BTC/bars_1m or cache_dir/BTC)
        if (sub := _resolve_symbol_subdir(cache_dir, symbol, deriv_dir=deriv_dir)) is not None:
            return (*sub, True)
        # 2. Native layout (bars_1m/ + deriv/), with optional bars_1m/<sym>/ subdir
        bars_1m = cache_dir / "bars_1m"
        if bars_1m.is_dir():
            if (sub := _resolve_symbol_subdir(bars_1m, symbol, deriv_dir=deriv_dir)) is not None:
                return (*sub, True)
            if (matched := _match_symbol_glob(bars_1m, symbol)) is not None:
                return bars_1m, deriv_dir or (cache_dir / "deriv"), matched[0], matched[1], False
        # 3. Legacy layout inside cache_dir (strictly for xyz:XYZ100 / unscoped)
        legacy_bars = cache_dir / "bars_hl_weeknight_full2026"
        if _is_legacy_xyz100(symbol) and legacy_bars.is_dir():
            return (
                legacy_bars,
                deriv_dir or (cache_dir / "hl_xyz100_deriv_full2026"),
                "NQ_*.parquet",
                LEGACY_BOOK_SCALE,
                False,
            )
        # 4. Flat cache_dir containing <SYMBOL>_YYYYMMDD.parquet
        if (matched := _match_symbol_glob(cache_dir, symbol)) is not None:
            return cache_dir, deriv_dir, matched[0], matched[1], False

    return None, deriv_dir, "", 1.0, False


def _resolve_deriv_path(
    d_dir: Path | None,
    s_date: date,
    *,
    symbol: str | None,
    is_symbol_scoped_dir: bool,
) -> Path | None:
    if d_dir is None or not d_dir.is_dir():
        return None
    ymd = f"{s_date:%Y%m%d}"
    if symbol is not None and not is_symbol_scoped_dir:
        for prefix in _symbol_file_prefixes(symbol):
            for cand in (
                d_dir / f"deriv_{prefix}_{ymd}.parquet",
                d_dir / f"{prefix}_deriv_{ymd}.parquet",
                d_dir / prefix / f"deriv_{ymd}.parquet",
            ):
                if cand.is_file():
                    return cand
        if not _is_legacy_xyz100(symbol):
            return None
    generic = d_dir / f"deriv_{ymd}.parquet"
    return generic if generic.is_file() else None


def _pick_spec_cols(
    specs: tuple[tuple[str, tuple[str, ...]], ...],
    available: set[str],
    needed: list[str],
    *,
    requested_streams: frozenset[str],
    skip: set[str] | frozenset[str] = frozenset(),
) -> list[tuple[str, str]]:
    picked: list[tuple[str, str]] = []
    for target, candidates in specs:
        if target in skip or (requested_streams and target not in requested_streams):
            continue
        for cand in candidates:
            if cand in available:
                picked.append((target, cand))
                if cand not in needed:
                    needed.append(cand)
                break
    return picked


def _load_one_session_polars(
    bar_path: Path,
    deriv_path: Path | None,
    *,
    session_date: date,
    book_scale: float,
    want_deriv: bool,
    requested_streams: frozenset[str],
) -> pl.DataFrame:
    """Load one session's 1m bar parquet (+ optional deriv) into a canonical Polars frame."""

    def _want(stream: str) -> bool:
        return not requested_streams or stream in requested_streams

    bar_col_set = set(pl.read_parquet_schema(bar_path))
    base_bar_candidates = (
        "ts_close_ms",
        "ts_event",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "spread",
    )
    needed_bar_cols = [c for c in base_bar_candidates if c in bar_col_set]
    need_book = ("bid_sz" in bar_col_set and "ask_sz" in bar_col_set) and (
        _want("bid_sz") or _want("ask_sz") or _want("l1_depth_usd")
    )
    if need_book:
        needed_bar_cols.extend(("bid_sz", "ask_sz"))
    flow_srcs = _pick_spec_cols(
        _FLOW_COLUMN_SPECS, bar_col_set, needed_bar_cols, requested_streams=requested_streams
    )

    bar_has_ts = "ts_close_ms" in bar_col_set or "ts_event" in bar_col_set
    needed_deriv_cols: list[str] = []
    deriv_srcs: list[tuple[str, str]] = []
    if deriv_path is not None and deriv_path.is_file() and (want_deriv or not bar_has_ts):
        deriv_col_set = set(pl.read_parquet_schema(deriv_path))
        if "in_session" in deriv_col_set:
            needed_deriv_cols.append("in_session")
        if "close_ms" in deriv_col_set:
            needed_deriv_cols.append("close_ms")
        elif "ts_event" in deriv_col_set:
            needed_deriv_cols.append("ts_event")
        if want_deriv:
            deriv_srcs = _pick_spec_cols(
                _DERIV_COLUMN_SPECS,
                deriv_col_set,
                needed_deriv_cols,
                requested_streams=requested_streams,
            )

    bar_deriv_srcs = (
        _pick_spec_cols(
            _DERIV_COLUMN_SPECS,
            bar_col_set,
            needed_bar_cols,
            requested_streams=requested_streams,
            skip={target for target, _ in deriv_srcs},
        )
        if want_deriv
        else []
    )

    bdf = pl.read_parquet(bar_path, columns=needed_bar_cols)
    n = bdf.height
    if n == 0:
        return pl.DataFrame()

    ts_expr: pl.Expr | None = None
    ts_series: pl.Series | None = None
    ddf_in: pl.DataFrame | None = None
    d_ts_series: pl.Series | None = None

    if needed_deriv_cols and deriv_path is not None:
        raw_d = pl.read_parquet(deriv_path, columns=needed_deriv_cols)
        ddf_in = (
            raw_d.filter(pl.col("in_session")) if "in_session" in raw_d.columns else raw_d.tail(n)
        )
        if "close_ms" in ddf_in.columns:
            d_ts_series = (ddf_in["close_ms"].cast(pl.Int64) * 1_000_000).alias("ts_event")
        elif "ts_event" in ddf_in.columns:
            d_ts_series = ddf_in["ts_event"].cast(pl.Int64).alias("ts_event")
        if not bar_has_ts and ddf_in.height == n and "close_ms" in ddf_in.columns:
            ts_series = d_ts_series

    if ts_series is None:
        if "ts_close_ms" in bar_col_set:
            ts_expr = (pl.col("ts_close_ms").cast(pl.Int64) * 1_000_000).alias("ts_event")
        elif "ts_event" in bar_col_set:
            ts_expr = pl.col("ts_event").cast(pl.Int64).alias("ts_event")
        else:
            ts_series = pl.Series(
                "ts_event",
                weeknight_session_close_ms(session_date, n_minutes=n) * 1_000_000,
                dtype=pl.Int64,
            )

    close_expr = pl.col("close").cast(pl.Float64)
    open_expr = (
        pl.col("open").cast(pl.Float64).alias("open")
        if "open" in bar_col_set
        else close_expr.shift(1).fill_null(close_expr).alias("open")
    )

    select_exprs: list[pl.Expr] = [*([ts_expr] if ts_expr is not None else [])]
    select_exprs.extend(
        (
            open_expr,
            pl.col("high").cast(pl.Float64).alias("high"),
            pl.col("low").cast(pl.Float64).alias("low"),
            close_expr.alias("close"),
            pl.col("volume").cast(pl.Float64).alias("volume"),
        )
    )
    if "spread" in bar_col_set:
        select_exprs.append(pl.col("spread").cast(pl.Float64).alias("spread"))

    if need_book:
        inv_scale = 1.0 / book_scale
        bid_expr = pl.col("bid_sz").cast(pl.Float64) * inv_scale
        ask_expr = pl.col("ask_sz").cast(pl.Float64) * inv_scale
        if _want("bid_sz"):
            select_exprs.append(bid_expr.alias("bid_sz"))
        if _want("ask_sz"):
            select_exprs.append(ask_expr.alias("ask_sz"))
        if _want("l1_depth_usd"):
            select_exprs.append(((bid_expr + ask_expr) * close_expr).alias("l1_depth_usd"))

    for target, cand in (*flow_srcs, *bar_deriv_srcs):
        select_exprs.append(pl.col(cand).cast(pl.Float64).alias(target))

    out = bdf.select(select_exprs)
    if ts_series is not None:
        out = out.insert_column(0, ts_series)

    if want_deriv and ddf_in is not None and not ddf_in.is_empty() and deriv_srcs:
        same_grid = ddf_in.height == n and (
            d_ts_series is None
            or bool(np.array_equal(d_ts_series.to_numpy(), out["ts_event"].to_numpy()))
        )
        if same_grid:
            out = out.with_columns(
                [
                    ddf_in[cand].cast(pl.Float64).fill_null(math.nan).alias(target_name)
                    for target_name, cand in deriv_srcs
                ]
            )
        elif d_ts_series is not None:
            d_frame = (
                pl.DataFrame(
                    [
                        d_ts_series,
                        *(
                            ddf_in[cand].cast(pl.Float64).alias(target_name)
                            for target_name, cand in deriv_srcs
                        ),
                    ]
                )
                .sort("ts_event", maintain_order=True)
                .unique(subset=["ts_event"], keep="last", maintain_order=True)
            )
            out = out.join(d_frame, on="ts_event", how="left").with_columns(
                [pl.col(target_name).fill_null(math.nan) for target_name, _ in deriv_srcs]
            )

    return out.filter(pl.col("close").is_finite() & (pl.col("close") > 0.0))


def load_local_1m_sessions(
    *,
    cache_dir: Path | None,
    legacy_nq_dir: Path | None,
    bars_dir: Path | None,
    deriv_dir: Path | None,
    required_streams: frozenset[str],
    symbol: str | None = None,
    start: str | None = None,
    end: str | None = None,
) -> pl.DataFrame | None:
    """Load and concatenate local 1m Parquet sessions strictly scoped to ``symbol``."""
    b_dir, d_dir, glob_pat, book_scale, is_sym_scoped = _resolve_local_dirs(
        cache_dir,
        legacy_nq_dir,
        bars_dir,
        deriv_dir,
        symbol=symbol,
    )
    if b_dir is None or not glob_pat or not b_dir.is_dir():
        return None

    prefix_guard = glob_pat[: -len("_*.parquet")] if glob_pat.endswith("_*.parquet") else None
    raw_files = sorted(b_dir.glob(glob_pat))
    files = [
        p
        for p in raw_files
        if (
            _is_prefix_dated_parquet(p, prefix_guard)
            if prefix_guard is not None
            else not p.name.startswith(".")
        )
    ]
    if not files:
        return None

    d_start = coerce_date(start) if start is not None else None
    d_end = coerce_date(end) if end is not None else None
    if d_start is not None and d_end is not None and d_start > d_end:
        return None
    want_deriv = bool(required_streams & _DERIV_STREAMS) or not required_streams

    frames: list[pl.DataFrame] = []
    for bar_path in files:
        s_date = _extract_date_from_name(bar_path)
        if s_date is None or (d_start and s_date < d_start) or (d_end and s_date > d_end):
            continue
        deriv_path = _resolve_deriv_path(
            d_dir,
            s_date,
            symbol=symbol,
            is_symbol_scoped_dir=is_sym_scoped,
        )
        frame = _load_one_session_polars(
            bar_path,
            deriv_path,
            session_date=s_date,
            book_scale=book_scale,
            want_deriv=want_deriv,
            requested_streams=required_streams,
        )
        if not frame.is_empty():
            frames.append(frame)

    if not frames:
        return None
    combined = frames[0] if len(frames) == 1 else pl.concat(frames, how="diagonal_relaxed")
    float_cols = [col for col, dt in combined.schema.items() if dt.is_float()]
    if float_cols:
        combined = combined.with_columns([pl.col(col).fill_null(math.nan) for col in float_cols])
    if combined.height > 1:
        if not combined["ts_event"].is_sorted():
            combined = combined.sort("ts_event", maintain_order=True)
        if combined["ts_event"].n_unique() < combined.height:
            combined = combined.unique(subset=["ts_event"], keep="last", maintain_order=True)
    return combined


def atomic_write_parquet(
    path: Path,
    df: pl.DataFrame,
    *,
    metadata: Mapping[str, str] | None = None,
) -> None:
    """Atomically write ``df`` to ``path`` via unique temp sibling + ``fsync`` + ``replace``."""
    meta = dict(metadata) if metadata is not None else None

    def _write(tmp: Path) -> None:
        with tmp.open("wb") as fh:
            df.write_parquet(fh, metadata=meta)
            fh.flush()
            os.fsync(fh.fileno())

    atomic_write_file(path, _write)


def _merge_intervals(
    intervals: Iterable[tuple[int, int]],
    *,
    step_ns: int,
) -> list[tuple[int, int]]:
    valid = sorted((int(lo), int(hi)) for lo, hi in intervals if int(lo) <= int(hi))
    if not valid:
        return []
    merged: list[tuple[int, int]] = [valid[0]]
    for lo, hi in valid[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi + step_ns:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return merged


def _intersect_interval_lists(
    a: Sequence[tuple[int, int]],
    b: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if lo <= hi:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def _parse_coverage_metadata(path: Path) -> dict[str, list[tuple[int, int]]]:
    try:
        raw_meta = pl.read_parquet_metadata(path)
        encoded = raw_meta.get(_CACHE_COVERAGE_KEY)
        loaded = json.loads(encoded) if encoded else None
    except Exception:
        return {}
    if not isinstance(loaded, dict):
        return {}
    parsed: dict[str, list[tuple[int, int]]] = {}
    for k, raw_spans in loaded.items():
        if not isinstance(raw_spans, list):
            continue
        spans = [
            (int(span[0]), int(span[1]))
            for span in raw_spans
            if isinstance(span, list) and len(span) == 2 and int(span[0]) <= int(span[1])
        ]
        if spans:
            parsed[str(k)] = sorted(spans)
    return parsed


def _cache_symbol_filename(symbol: str) -> str:
    return urllib.parse.quote(canonical_hl_coin(symbol), safe="")


def symbol_bar_cache_path(cache_dir: Path, symbol: str, *, interval: str) -> Path:
    """Return the per-symbol persistent Parquet cache path for REST-fetched bars."""
    iv = interval.strip().lower()
    return cache_dir / f"bars_{iv}_cache" / f"{_cache_symbol_filename(symbol)}.parquet"


def read_symbol_bar_cache_with_coverage(
    cache_dir: Path | None,
    symbol: str,
    *,
    interval: str,
) -> tuple[pl.DataFrame | None, dict[str, list[tuple[int, int]]]]:
    """Read a per-symbol persistent bar Parquet cache and its per-stream coverage map."""
    if cache_dir is None:
        return None, {}
    path = symbol_bar_cache_path(cache_dir, symbol, interval=interval)
    if not path.is_file():
        return None, {}
    try:
        df = pl.read_parquet(path)
    except Exception:
        return None, {}
    if df.is_empty() or "ts_event" not in df.columns:
        return None, {}
    if not df["ts_event"].is_sorted():
        df = df.sort("ts_event", maintain_order=True)
    if df["ts_event"].n_unique() < df.height:
        df = df.unique(subset=["ts_event"], keep="last", maintain_order=True)
    return df, _parse_coverage_metadata(path)


def read_symbol_bar_cache(
    cache_dir: Path | None,
    symbol: str,
    *,
    interval: str,
) -> pl.DataFrame | None:
    """Read a per-symbol persistent bar Parquet cache if present and non-empty."""
    df, _ = read_symbol_bar_cache_with_coverage(cache_dir, symbol, interval=interval)
    return df


def plan_symbol_cache_fetch(
    cached: pl.DataFrame | None,
    coverage: Mapping[str, list[tuple[int, int]]],
    *,
    req_lo_ns: int,
    req_hi_ns: int,
    bar_ms: int,
    required_cols: set[str],
) -> tuple[int, int] | None:
    """Return ``None`` on a 100% cache hit, or ``(fetch_start_ms, fetch_end_ms)`` on a miss."""
    bar_ns = bar_ms * 1_000_000
    start_aligned = (req_lo_ns // 1_000_000) - bar_ms
    end_aligned = req_hi_ns // 1_000_000
    if cached is None or cached.is_empty() or not required_cols.issubset(set(cached.columns)):
        return start_aligned, end_aligned

    keys = (_OHLCV_COVERAGE_KEY, *sorted(required_cols))
    if all(k in coverage for k in keys):
        common: list[tuple[int, int]] = list(coverage[keys[0]])
        for k in keys[1:]:
            common = _intersect_interval_lists(common, coverage[k])
            if not common:
                return start_aligned, end_aligned
    else:
        # Fallback for Parquet files written without coverage metadata: require contiguous slice
        # and guard against NaN-padded columns that are finite elsewhere in the cache.
        sliced = cached.filter(
            (pl.col("ts_event") >= req_lo_ns) & (pl.col("ts_event") <= req_hi_ns)
        )
        if sliced.is_empty():
            return start_aligned, end_aligned
        for col in required_cols:
            if int(sliced[col].is_finite().sum()) == 0 and int(cached[col].is_finite().sum()) > 0:
                return start_aligned, end_aligned
        s_min = int(sliced["ts_event"][0])
        s_max = int(sliced["ts_event"][-1])
        if sliced.height != ((s_max - s_min) // bar_ns) + 1:
            return start_aligned, end_aligned
        common = [(s_min, s_max)]

    for lo, hi in common:
        if lo <= req_lo_ns and hi >= req_hi_ns:
            return None
    for lo, hi in common:
        if lo <= req_lo_ns <= hi < req_hi_ns:
            return hi // 1_000_000, end_aligned
    for lo, hi in common:
        if req_lo_ns < lo <= req_hi_ns <= hi:
            head_end_ms = (lo // 1_000_000) - bar_ms
            if head_end_ms > start_aligned:
                return start_aligned, head_end_ms
    return start_aligned, end_aligned


def merge_cached_bars(existing: pl.DataFrame | None, fresh: pl.DataFrame) -> pl.DataFrame:
    """Losslessly merge ``fresh`` bars into ``existing`` by ``ts_event`` (fresh finite wins)."""
    if fresh.is_empty():
        return existing if existing is not None else fresh
    clean_fresh = fresh.sort("ts_event", maintain_order=True).unique(
        subset=["ts_event"], keep="last", maintain_order=True
    )
    if existing is None or existing.is_empty():
        return clean_fresh
    clean_existing = existing.sort("ts_event", maintain_order=True).unique(
        subset=["ts_event"], keep="last", maintain_order=True
    )

    existing_cols = set(clean_existing.columns)
    fresh_cols = set(clean_fresh.columns)
    suffix = "_naughty_fresh"
    joined = clean_existing.join(
        clean_fresh,
        on="ts_event",
        how="full",
        coalesce=True,
        suffix=suffix,
    )

    ordered_cols = list(dict.fromkeys(["ts_event", *clean_existing.columns, *clean_fresh.columns]))
    select_exprs: list[pl.Expr] = [pl.col("ts_event").cast(pl.Int64)]
    for col in ordered_cols:
        if col == "ts_event":
            continue
        if col in existing_cols and col in fresh_cols:
            old_c = pl.col(col).cast(pl.Float64)
            new_c = pl.col(f"{col}{suffix}").cast(pl.Float64)
            select_exprs.append(
                pl.when(new_c.is_finite())
                .then(new_c)
                .otherwise(old_c)
                .fill_null(math.nan)
                .alias(col)
            )
        else:
            select_exprs.append(pl.col(col).cast(pl.Float64).fill_null(math.nan).alias(col))

    return joined.select(select_exprs).sort("ts_event", maintain_order=True)


def write_symbol_bar_cache(
    cache_dir: Path,
    symbol: str,
    df: pl.DataFrame,
    *,
    interval: str,
    covered_streams: frozenset[str] = frozenset(),
) -> pl.DataFrame:
    """Merge ``df`` into the per-symbol Parquet cache and persist atomically with coverage."""
    existing, cov_map = read_symbol_bar_cache_with_coverage(cache_dir, symbol, interval=interval)
    merged = merge_cached_bars(existing, df)
    if not merged.is_empty() and not df.is_empty():
        step_ns = _HOUR_NS if interval.strip().lower() == "1h" else _MIN_NS
        df_sorted = df if df["ts_event"].is_sorted() else df.sort("ts_event", maintain_order=True)
        span = (int(df_sorted["ts_event"][0]), int(df_sorted["ts_event"][-1]))
        fresh_aux = (set(df.columns) - _BASE_BAR_COLS) | set(covered_streams)
        updated_cov: dict[str, list[tuple[int, int]]] = {k: list(v) for k, v in cov_map.items()}
        for key in (_OHLCV_COVERAGE_KEY, *sorted(fresh_aux)):
            updated_cov[key] = _merge_intervals([*updated_cov.get(key, ()), span], step_ns=step_ns)
        meta = {
            _CACHE_COVERAGE_KEY: json.dumps(
                {k: [[lo, hi] for lo, hi in spans] for k, spans in sorted(updated_cov.items())},
                separators=(",", ":"),
            )
        }
        atomic_write_parquet(
            symbol_bar_cache_path(cache_dir, symbol, interval=interval), merged, metadata=meta
        )
    return merged


def has_consolidated_1h_cache(cache_dir: Path | None) -> bool:
    """Return ``True`` when ``cache_dir`` contains a consolidated ``hl_1h_all.parquet`` archive."""
    return cache_dir is not None and (cache_dir / CONSOLIDATED_1H_BARS_FILE).is_file()


def discover_consolidated_1h_symbols(cache_dir: Path | None) -> list[str]:
    """Return sorted unique symbols present in a consolidated ``hl_1h_all.parquet`` archive."""
    if cache_dir is None or not (bars_path := cache_dir / CONSOLIDATED_1H_BARS_FILE).is_file():
        return []
    schema = pl.read_parquet_schema(bars_path)
    sym_col = "sym" if "sym" in schema else ("symbol" if "symbol" in schema else None)
    if sym_col is None:
        return []
    raw_syms = (
        pl.scan_parquet(bars_path)
        .select(pl.col(sym_col).cast(pl.String).drop_nulls().unique().sort())
        .collect()[sym_col]
        .to_list()
    )
    return [s for s in raw_syms if s]


def _ts_col_to_utc_ns(dt: pl.DataType, col: str) -> pl.Expr:
    c = pl.col(col)
    if isinstance(dt, pl.Datetime):
        utc = (
            c.dt.convert_time_zone("UTC")
            if dt.time_zone is not None
            else c.dt.replace_time_zone("UTC")
        )
        return utc.dt.epoch("ns").cast(pl.Int64)
    if dt.is_integer():
        ci = c.cast(pl.Int64)
        return (
            pl.when(ci.abs() >= 10_000_000_000_000_000)
            .then(ci)
            .when(ci.abs() >= 10_000_000_000_000)
            .then(ci * 1_000)
            .when(ci.abs() >= 10_000_000_000)
            .then(ci * 1_000_000)
            .otherwise(ci * 1_000_000_000)
        )
    return (
        c.cast(pl.String)
        .str.to_datetime(time_unit="ns", time_zone="UTC", strict=False)
        .dt.epoch("ns")
        .cast(pl.Int64)
    )


def _parse_utc_bound_ns(raw: str | date | datetime, *, is_end: bool) -> int:
    """Parse UTC date/datetime bound to close-aligned nanoseconds for 1h bars."""
    if isinstance(raw, datetime):
        dt = raw.astimezone(UTC) if raw.tzinfo is not None else raw.replace(tzinfo=UTC)
        return round(dt.timestamp() * 1_000_000_000)

    day_only: date | None = None
    if isinstance(raw, date):
        day_only = raw
    else:
        text = raw.strip()
        if (len(text) == 10 and text[4] == "-" and text[7] == "-") or (
            len(text) == 8 and text.isdigit()
        ):
            day_only = coerce_date(text)
        else:
            if text.endswith("Z"):
                text = text[:-1] + "+00:00"
            dt = datetime.fromisoformat(text)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC)
            return round(dt.astimezone(UTC).timestamp() * 1_000_000_000)

    base = datetime(day_only.year, day_only.month, day_only.day, tzinfo=UTC)
    shifted = base + (timedelta(days=1) if is_end else timedelta(hours=1))
    return round(shifted.timestamp() * 1_000_000_000)


def _pick_first_col(schema: dict[str, pl.DataType], *candidates: str) -> str | None:
    for cand in candidates:
        if cand in schema:
            return cand
    return None


def load_consolidated_1h_cache(
    cache_dir: Path | None,
    *,
    symbols: Sequence[str] | None = None,
    required_streams: frozenset[str] = frozenset(),
    start: str | date | datetime | None = None,
    end: str | date | datetime | None = None,
    trailing_hours: int | None = None,
) -> dict[str, pl.DataFrame]:
    """Load causally close-aligned 1h frames from multi-symbol consolidated Parquet archives.

    Reads ``hl_1h_all.parquet`` plus optional ``hl_funding_all.parquet`` and
    ``hl_oi_impact_1h.parquet`` under ``cache_dir``:
    - Bars & OI/impact ``t`` (open timestamp) are shifted strictly by ``+1h`` to bar close
      ``ts_event`` (UTC nanoseconds) for zero lookahead.
    - Funding ``t`` (settlement timestamp) is deduplicated last-write-wins on ``(sym, ts_event)``
      and left-joined directly onto ``ts_event``.
    - Derives ``quote_vol``, ``mid_px``, ``impact_bid``, ``impact_ask``, ``impact_spread_bps``
      (plus standard OHLCV/OI/funding/spread columns).
    """
    if cache_dir is None or not (bars_path := cache_dir / CONSOLIDATED_1H_BARS_FILE).is_file():
        return {}

    def _want(stream: str) -> bool:
        return not required_streams or stream in required_streams

    bars_schema = dict(pl.read_parquet_schema(bars_path))
    sym_col = _pick_first_col(bars_schema, "sym", "symbol")
    ts_col = _pick_first_col(bars_schema, "t", "timestamp", "ts_event")
    if sym_col is None or ts_col is None or "close" not in bars_schema:
        return {}

    coin_to_requested: dict[str, list[str]] | None = None
    allow_coins: list[str] | None = None
    if symbols is not None:
        coin_to_requested = {}
        for s in symbols:
            coin = canonical_hl_coin(s)
            coin_to_requested.setdefault(coin, [])
            if s not in coin_to_requested[coin]:
                coin_to_requested[coin].append(s)
        allow_coins = sorted(coin_to_requested)
        if not allow_coins:
            return {}

    start_ns = _parse_utc_bound_ns(start, is_end=False) if start is not None else None
    end_ns = _parse_utc_bound_ns(end, is_end=True) if end is not None else None
    if start_ns is not None and end_ns is not None and start_ns > end_ns:
        return {}

    qv_col = _pick_first_col(bars_schema, "quote_vol", "quote_volume", "qv")
    vol_col = _pick_first_col(bars_schema, "volume", "v")
    read_cols = [
        sym_col,
        ts_col,
        "close",
        *(c for c in ("open", "high", "low") if c in bars_schema),
        *([vol_col] if vol_col is not None else ()),
        *([qv_col] if qv_col is not None else ()),
    ]
    lf_bars = pl.scan_parquet(bars_path).select(list(dict.fromkeys(read_cols)))
    if allow_coins is not None:
        lf_bars = lf_bars.filter(pl.col(sym_col).is_in(allow_coins))

    raw_ts_ns = _ts_col_to_utc_ns(bars_schema[ts_col], ts_col)
    ts_close_ns = raw_ts_ns if ts_col == "ts_event" else (raw_ts_ns + _HOUR_NS)
    close_expr = pl.col("close").cast(pl.Float64, strict=False)
    open_expr = (
        pl.when((o := pl.col("open").cast(pl.Float64, strict=False)).is_finite() & (o > 0.0))
        .then(o)
        .otherwise(close_expr)
        if "open" in bars_schema
        else close_expr
    )
    high_expr = (
        pl.when((h := pl.col("high").cast(pl.Float64, strict=False)).is_finite() & (h > 0.0))
        .then(pl.max_horizontal(h, open_expr, close_expr))
        .otherwise(pl.max_horizontal(open_expr, close_expr))
        if "high" in bars_schema
        else close_expr
    )
    low_expr = (
        pl.when((lo := pl.col("low").cast(pl.Float64, strict=False)).is_finite() & (lo > 0.0))
        .then(pl.min_horizontal(lo, open_expr, close_expr))
        .otherwise(pl.min_horizontal(open_expr, close_expr))
        if "low" in bars_schema
        else close_expr
    )

    if qv_col is not None:
        qv_raw = pl.col(qv_col).cast(pl.Float64, strict=False)
        qv_expr = pl.when(qv_raw.is_finite() & (qv_raw >= 0.0)).then(qv_raw).otherwise(0.0)
    elif vol_col is not None:
        v_raw = pl.col(vol_col).cast(pl.Float64, strict=False)
        qv_expr = (
            pl.when(v_raw.is_finite() & (v_raw >= 0.0)).then(v_raw * close_expr).otherwise(0.0)
        )
    else:
        qv_expr = pl.lit(0.0, dtype=pl.Float64)

    if vol_col is not None:
        v_raw = pl.col(vol_col).cast(pl.Float64, strict=False)
        vol_expr = pl.when(v_raw.is_finite() & (v_raw >= 0.0)).then(v_raw).otherwise(0.0)
    else:
        vol_expr = qv_expr / close_expr

    lf_bars = lf_bars.select(
        pl.col(sym_col).cast(pl.String).alias("_sym"),
        ts_close_ns.alias("ts_event"),
        open_expr.alias("open"),
        high_expr.alias("high"),
        low_expr.alias("low"),
        close_expr.alias("close"),
        vol_expr.alias("volume"),
        qv_expr.alias("quote_vol"),
    ).filter(
        pl.col("_sym").is_not_null()
        & pl.col("ts_event").is_not_null()
        & pl.col("close").is_finite()
        & (pl.col("close") > 0.0)
    )
    if start_ns is not None:
        lf_bars = lf_bars.filter(pl.col("ts_event") >= start_ns)
    if end_ns is not None:
        lf_bars = lf_bars.filter(pl.col("ts_event") <= end_ns)

    bars_df = (
        lf_bars.collect()
        .unique(subset=["_sym", "ts_event"], keep="last", maintain_order=True)
        .sort(["_sym", "ts_event"])
    )
    if bars_df.is_empty():
        return {}

    if trailing_hours is not None and trailing_hours > 0:
        max_ts_raw = bars_df["ts_event"].max()
        if isinstance(max_ts_raw, int):
            cutoff_ns = max_ts_raw - (int(trailing_hours) - 1) * _HOUR_NS
            bars_df = bars_df.filter(pl.col("ts_event") >= cutoff_ns)
            if bars_df.is_empty():
                return {}

    min_ts_raw = bars_df["ts_event"].min()
    max_ts_raw = bars_df["ts_event"].max()
    min_ts_i = int(min_ts_raw) if isinstance(min_ts_raw, int) else None
    max_ts_i = int(max_ts_raw) if isinstance(max_ts_raw, int) else None

    keep_aux: list[str] = []
    if _want("quote_vol"):
        keep_aux.append("quote_vol")

    fund_path = cache_dir / CONSOLIDATED_FUNDING_FILE
    if fund_path.is_file():
        f_schema = dict(pl.read_parquet_schema(fund_path))
        f_sym = _pick_first_col(f_schema, "sym", "symbol")
        f_ts = _pick_first_col(f_schema, "t", "timestamp", "ts_event")
        f_rate = _pick_first_col(f_schema, "rate", "funding", "funding_rate")
        if f_sym is not None and f_ts is not None and f_rate is not None:
            f_cols = [f_sym, f_ts, f_rate]
            has_f_prem = "premium" in f_schema and _want("premium")
            if has_f_prem:
                f_cols.append("premium")
            lf_fund = pl.scan_parquet(fund_path).select(f_cols)
            if allow_coins is not None:
                lf_fund = lf_fund.filter(pl.col(f_sym).is_in(allow_coins))
            f_exprs: list[pl.Expr] = [
                pl.col(f_sym).cast(pl.String).alias("_sym"),
                _ts_col_to_utc_ns(f_schema[f_ts], f_ts).alias("ts_event"),
                pl.col(f_rate).cast(pl.Float64, strict=False).alias("funding"),
            ]
            if has_f_prem:
                f_exprs.append(pl.col("premium").cast(pl.Float64, strict=False).alias("premium"))
            lf_fund = lf_fund.select(f_exprs).filter(
                pl.col("_sym").is_not_null()
                & pl.col("ts_event").is_not_null()
                & pl.col("funding").is_finite()
            )
            if min_ts_i is not None:
                lf_fund = lf_fund.filter(pl.col("ts_event") >= min_ts_i)
            if max_ts_i is not None:
                lf_fund = lf_fund.filter(pl.col("ts_event") <= max_ts_i)
            fund_df = lf_fund.collect().unique(
                subset=["_sym", "ts_event"], keep="last", maintain_order=True
            )
            bars_df = bars_df.join(fund_df, on=["_sym", "ts_event"], how="left").with_columns(
                pl.col("funding").fill_null(0.0),
                *([pl.col("premium").fill_null(math.nan)] if has_f_prem else []),
            )
            keep_aux.append("funding")
            if has_f_prem:
                keep_aux.append("premium")

    oi_path = cache_dir / CONSOLIDATED_OI_IMPACT_FILE
    if oi_path.is_file() and (
        not required_streams or bool(required_streams & _CONSOLIDATED_OI_STREAMS)
    ):
        o_schema = dict(pl.read_parquet_schema(oi_path))
        o_sym = _pick_first_col(o_schema, "sym", "symbol")
        o_ts = _pick_first_col(o_schema, "t", "timestamp", "ts_event")
        if o_sym is not None and o_ts is not None:
            oi_col = _pick_first_col(o_schema, "oi", "open_interest")
            mk_col = _pick_first_col(o_schema, "mark_px", "mark_price", "mark")
            or_col = _pick_first_col(o_schema, "oracle_px", "oracle_price", "oracle")
            mid_col = _pick_first_col(o_schema, "mid_px", "mid_price", "mid")
            ib_col = _pick_first_col(o_schema, "impact_bid", "impact_bid_price")
            ia_col = _pick_first_col(o_schema, "impact_ask", "impact_ask_price")

            o_read = [
                c
                for c in (o_sym, o_ts, oi_col, mk_col, or_col, mid_col, ib_col, ia_col)
                if c is not None
            ]
            lf_oi = pl.scan_parquet(oi_path).select(list(dict.fromkeys(o_read)))
            if allow_coins is not None:
                lf_oi = lf_oi.filter(pl.col(o_sym).is_in(allow_coins))
            o_raw_ns = _ts_col_to_utc_ns(o_schema[o_ts], o_ts)
            o_close_ns = o_raw_ns if o_ts == "ts_event" else (o_raw_ns + _HOUR_NS)

            def _f64_or_nan(col_name: str | None) -> pl.Expr:
                if col_name is None:
                    return pl.lit(math.nan, dtype=pl.Float64)
                c = pl.col(col_name).cast(pl.Float64, strict=False)
                return pl.when(c.is_finite()).then(c).otherwise(math.nan)

            oi_e = _f64_or_nan(oi_col)
            mk_e = _f64_or_nan(mk_col)
            or_e = _f64_or_nan(or_col)
            mid_e = _f64_or_nan(mid_col)
            ib_e = _f64_or_nan(ib_col)
            ia_e = _f64_or_nan(ia_col)
            valid_impact = ib_e.is_finite() & ia_e.is_finite() & (ib_e > 0.0) & (ia_e >= ib_e)
            ref_e = (
                pl.when(mid_e.is_finite() & (mid_e > 0.0))
                .then(mid_e)
                .when(mk_e.is_finite() & (mk_e > 0.0))
                .then(mk_e)
                .otherwise(0.5 * (ib_e + ia_e))
            )

            oi_select: list[pl.Expr] = [
                pl.col(o_sym).cast(pl.String).alias("_sym"),
                o_close_ns.alias("ts_event"),
            ]
            added_oi_cols: list[str] = []
            for target_name, col_present, expr in (
                ("oi", oi_col is not None, oi_e),
                (
                    "oi_one_side_usd",
                    oi_col is not None and mk_col is not None,
                    pl.when(oi_e.is_finite() & (oi_e > 0.0) & mk_e.is_finite() & (mk_e > 0.0))
                    .then(oi_e * 0.5 * mk_e)
                    .otherwise(0.0),
                ),
                ("mark_px", mk_col is not None, mk_e),
                ("oracle_px", or_col is not None, or_e),
                ("mid_px", mid_col is not None, mid_e),
                ("impact_bid", ib_col is not None, ib_e),
                ("impact_ask", ia_col is not None, ia_e),
                (
                    "impact_spread_bps",
                    ib_col is not None and ia_col is not None,
                    pl.when(valid_impact & ref_e.is_finite() & (ref_e > 0.0))
                    .then((ia_e - ib_e) / ref_e * 1e4)
                    .otherwise(math.nan),
                ),
                (
                    "spread",
                    ib_col is not None and ia_col is not None,
                    pl.when(valid_impact).then(ia_e - ib_e).otherwise(math.nan),
                ),
                (
                    "premium",
                    "premium" not in keep_aux and mk_col is not None and or_col is not None,
                    pl.when(mk_e.is_finite() & or_e.is_finite() & (or_e > 0.0))
                    .then((mk_e - or_e) / or_e)
                    .otherwise(math.nan),
                ),
            ):
                if col_present and _want(target_name):
                    oi_select.append(expr.alias(target_name))
                    added_oi_cols.append(target_name)

            if added_oi_cols:
                lf_oi = lf_oi.select(oi_select).filter(
                    pl.col("_sym").is_not_null() & pl.col("ts_event").is_not_null()
                )
                if min_ts_i is not None:
                    lf_oi = lf_oi.filter(pl.col("ts_event") >= min_ts_i)
                if max_ts_i is not None:
                    lf_oi = lf_oi.filter(pl.col("ts_event") <= max_ts_i)
                oi_df = lf_oi.collect().unique(
                    subset=["_sym", "ts_event"], keep="last", maintain_order=True
                )
                bars_df = bars_df.join(oi_df, on=["_sym", "ts_event"], how="left").with_columns(
                    [pl.col(c).fill_null(math.nan) for c in added_oi_cols]
                )
                keep_aux.extend(added_oi_cols)

    if "venue_is_hip3" in required_streams:
        bars_df = bars_df.with_columns(
            pl.when(pl.col("_sym").str.contains(":", literal=True))
            .then(1.0)
            .otherwise(0.0)
            .alias("venue_is_hip3")
        )
        keep_aux.append("venue_is_hip3")

    final_cols = [
        "_sym",
        "ts_event",
        "open",
        "high",
        "low",
        "close",
        "volume",
        *dict.fromkeys(keep_aux),
    ]
    bars_df = bars_df.select(final_cols)

    partitions = bars_df.partition_by("_sym", as_dict=True, maintain_order=True)
    out: dict[str, pl.DataFrame] = {}
    for key_tuple, sub_df in partitions.items():
        coin = str(key_tuple[0])
        clean_sub = sub_df.drop("_sym")
        if coin_to_requested is not None:
            for req_sym in coin_to_requested.get(coin, (coin,)):
                out[req_sym] = clean_sub
        else:
            out[coin] = clean_sub
    return out


__all__ = [
    "CONSOLIDATED_1H_BARS_FILE",
    "CONSOLIDATED_FUNDING_FILE",
    "CONSOLIDATED_OI_IMPACT_FILE",
    "LEGACY_BOOK_SCALE",
    "_extract_date_from_name",
    "_load_one_session_polars",
    "_resolve_local_dirs",
    "atomic_write_parquet",
    "discover_consolidated_1h_symbols",
    "has_consolidated_1h_cache",
    "load_consolidated_1h_cache",
    "load_local_1m_sessions",
    "merge_cached_bars",
    "plan_symbol_cache_fetch",
    "read_symbol_bar_cache",
    "read_symbol_bar_cache_with_coverage",
    "symbol_bar_cache_path",
    "write_symbol_bar_cache",
]
