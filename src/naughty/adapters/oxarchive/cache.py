"""Local Parquet / legacy NQ cache discovery and session loading for 0xArchive."""

from __future__ import annotations

import math
import re
from datetime import date
from typing import TYPE_CHECKING, Final

import numpy as np
import polars as pl

from naughty.adapters.base import coerce_date, weeknight_session_close_ms
from naughty.adapters.hyperliquid import canonical_hl_coin

if TYPE_CHECKING:
    from pathlib import Path

LEGACY_BOOK_SCALE: Final[float] = 1000.0
_DERIV_STREAMS: Final[frozenset[str]] = frozenset(
    {
        "oi",
        "premium",
        "funding",
        "oracle_px",
        "mark_px",
        "liq_buy_usd",
        "liq_sell_usd",
        "force_cancels",
    }
)
_DATE_RE: Final[re.Pattern[str]] = re.compile(r"(\d{8})")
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
        parsed = _parse_ymd_token(token)
        if parsed is not None:
            return parsed
    return None


def _is_prefix_dated_parquet(path: Path, prefix: str) -> bool:
    """Return ``True`` iff ``path`` is ``<prefix>_YYYYMMDD.parquet`` (no prefix collisions)."""
    if path.name.startswith("."):
        return False
    tag = f"{prefix}_"
    stem = path.stem
    if not stem.startswith(tag):
        return False
    return _parse_ymd_token(stem[len(tag) :]) is not None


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
    if symbol is not None:
        for prefix in _symbol_file_prefixes(symbol):
            if _has_prefix_dated_files(directory, prefix):
                return f"{prefix}_*.parquet", 1.0
        if _is_legacy_xyz100(symbol) and _has_prefix_dated_files(directory, "NQ"):
            return "NQ_*.parquet", LEGACY_BOOK_SCALE
        return None

    # Unscoped backward-compatible fallback (legacy single-symbol local cache).
    if _has_prefix_dated_files(directory, "XYZ100"):
        return "XYZ100_*.parquet", 1.0
    if _has_prefix_dated_files(directory, "NQ"):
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
            cand = base / "hl_xyz100_deriv_full2026"
            if cand.is_dir():
                d_dir = cand
            elif (base.parent / "hl_xyz100_deriv_full2026").is_dir():
                d_dir = base.parent / "hl_xyz100_deriv_full2026"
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

    bar_schema = pl.read_parquet_schema(bar_path)
    bar_col_set = set(bar_schema)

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
    needed_bar_cols = [base_c for base_c in base_bar_candidates if base_c in bar_col_set]
    need_book = ("bid_sz" in bar_col_set and "ask_sz" in bar_col_set) and (
        _want("bid_sz") or _want("ask_sz") or _want("l1_depth_usd")
    )
    if need_book:
        needed_bar_cols.extend(("bid_sz", "ask_sz"))
    flow_srcs: list[tuple[str, str]] = []
    for target, fallback in (("buy_vol", "buy"), ("sell_vol", "sell")):
        if _want(target):
            for cand in (target, fallback):
                if cand in bar_col_set:
                    flow_srcs.append((target, cand))
                    if cand not in needed_bar_cols:
                        needed_bar_cols.append(cand)
                    break

    bar_has_ts = "ts_close_ms" in bar_col_set or "ts_event" in bar_col_set
    deriv_col_set: set[str] = set()
    needed_deriv_cols: list[str] = []
    deriv_srcs: list[tuple[str, str]] = []
    if deriv_path is not None and deriv_path.is_file() and (want_deriv or not bar_has_ts):
        deriv_schema = pl.read_parquet_schema(deriv_path)
        deriv_col_set = set(deriv_schema)
        if "in_session" in deriv_col_set:
            needed_deriv_cols.append("in_session")
        if "close_ms" in deriv_col_set:
            needed_deriv_cols.append("close_ms")
        elif "ts_event" in deriv_col_set:
            needed_deriv_cols.append("ts_event")
        if want_deriv:
            for target_name, candidates in _DERIV_COLUMN_SPECS:
                if _want(target_name):
                    for cand in candidates:
                        if cand in deriv_col_set:
                            deriv_srcs.append((target_name, cand))
                            if cand not in needed_deriv_cols:
                                needed_deriv_cols.append(cand)
                            break

    # Single-file / hybrid enriched Parquet fallback: read any requested _DERIV_COLUMN_SPECS
    # stream directly from bar_path whenever it is not supplied by deriv_path.
    bar_deriv_srcs: list[tuple[str, str]] = []
    if want_deriv:
        covered_by_deriv = {target_name for target_name, _ in deriv_srcs}
        for target_name, candidates in _DERIV_COLUMN_SPECS:
            if target_name not in covered_by_deriv and _want(target_name):
                for cand in candidates:
                    if cand in bar_col_set:
                        bar_deriv_srcs.append((target_name, cand))
                        if cand not in needed_bar_cols:
                            needed_bar_cols.append(cand)
                        break

    bdf = pl.read_parquet(bar_path, columns=needed_bar_cols)
    n = bdf.height
    if n == 0:
        return pl.DataFrame()

    # Timestamps: use bar ts_close_ms/ts_event when present, else deriv close_ms / NY clock.
    ts_expr: pl.Expr | None = None
    ts_series: pl.Series | None = None
    ddf_in: pl.DataFrame | None = None

    if needed_deriv_cols and deriv_path is not None:
        raw_d = pl.read_parquet(deriv_path, columns=needed_deriv_cols)
        ddf_in = (
            raw_d.filter(pl.col("in_session")) if "in_session" in raw_d.columns else raw_d.tail(n)
        )
        if not bar_has_ts and ddf_in.height == n and "close_ms" in ddf_in.columns:
            ts_series = (ddf_in.get_column("close_ms").cast(pl.Int64) * 1_000_000).alias("ts_event")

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

    select_exprs: list[pl.Expr] = []
    if ts_expr is not None:
        select_exprs.append(ts_expr)
    select_exprs.extend(
        (
            open_expr,
            pl.col("high").cast(pl.Float64).alias("high"),
            pl.col("low").cast(pl.Float64).alias("low"),
            close_expr.alias("close"),
            pl.col("volume").cast(pl.Float64).alias("volume"),
        )
    )

    # Include spread whenever available (needed for spread-aware fee models and tick synthesis).
    if "spread" in bar_col_set:
        select_exprs.append(pl.col("spread").cast(pl.Float64).alias("spread"))

    # Orderflow & L1 book streams (scaled back to native unscaled coins if legacy NQ files).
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

    for target, cand in flow_srcs:
        select_exprs.append(pl.col(cand).cast(pl.Float64).alias(target))

    for target, cand in bar_deriv_srcs:
        select_exprs.append(pl.col(cand).cast(pl.Float64).alias(target))

    out = bdf.select(select_exprs)
    if ts_series is not None:
        out = out.insert_column(0, ts_series)

    # Derivatives streams from separate deriv parquet (fast positional attach or causal ts join).
    if want_deriv and ddf_in is not None and not ddf_in.is_empty() and deriv_srcs:
        d_ts_series: pl.Series | None = None
        if "close_ms" in ddf_in.columns:
            d_ts_series = (ddf_in.get_column("close_ms").cast(pl.Int64) * 1_000_000).alias(
                "ts_event"
            )
        elif "ts_event" in ddf_in.columns:
            d_ts_series = ddf_in.get_column("ts_event").cast(pl.Int64).alias("ts_event")

        same_grid = ddf_in.height == n and (
            d_ts_series is None
            or bool(np.array_equal(d_ts_series.to_numpy(), out.get_column("ts_event").to_numpy()))
        )
        if same_grid:
            deriv_cols = [
                ddf_in.get_column(cand).cast(pl.Float64).fill_null(math.nan).alias(target_name)
                for target_name, cand in deriv_srcs
            ]
            out = out.with_columns(deriv_cols)
        elif d_ts_series is not None:
            d_frame = (
                pl.DataFrame(
                    [
                        d_ts_series,
                        *(
                            ddf_in.get_column(cand).cast(pl.Float64).alias(target_name)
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
        if s_date is None:
            continue
        if d_start is not None and s_date < d_start:
            continue
        if d_end is not None and s_date > d_end:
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
    ts_vals = combined.get_column("ts_event").to_numpy()
    if ts_vals.size > 1:
        diffs = np.diff(ts_vals)
        if bool(np.any(diffs < 0)):
            combined = combined.sort("ts_event", maintain_order=True)
            ts_vals = combined.get_column("ts_event").to_numpy()
            diffs = np.diff(ts_vals)
        if bool(np.any(diffs == 0)):
            combined = combined.unique(subset=["ts_event"], keep="last", maintain_order=True)
    return combined


__all__ = [
    "LEGACY_BOOK_SCALE",
    "_extract_date_from_name",
    "_load_one_session_polars",
    "_resolve_local_dirs",
    "load_local_1m_sessions",
]
