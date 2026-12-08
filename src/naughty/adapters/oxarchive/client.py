"""Pooled HTTP/1.1 cursor-paginated REST client for 0xArchive Hyperliquid / HIP-3 endpoints."""

import bisect
import math
import threading
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from typing import Any, Final
lazy from pathlib import Path

import httpx
import numpy as np
import polars as pl

from naughty.adapters._http import RetryPolicy, request_with_retry
from naughty.adapters.base import (
    MAX_ALLOWED_RPS,
    AdapterRequestError,
    LiquidationTick,
    TokenBucket,
    aggregate_liquidations_1m,
    aggregate_trades_to_1m,
    align_l1_orderbook_causal,
    filter_and_dedup_trades,
    load_env_secret,
    package_version,
    parse_liquidation_row,
    parse_ts_ms,
)
from naughty.adapters.oxarchive.books import (
    BOOK_MAX_STALE_MS,
    align_books_causal,
    parse_liq_book_snapshot,
    parse_trigger_book_snapshot,
)
from naughty.adapters.oxarchive.ws import OXARCHIVE_API_KEY_ENV_NAMES

OXARCHIVE_BASE_URL: Final[str] = "https://api.0xarchive.io"
OXARCHIVE_VERSION: Final[str] = "2026-10-01"

_CANONICAL_AUX_ORDER: Final[tuple[str, ...]] = (
    "spread",
    "buy_vol",
    "sell_vol",
    "bid_sz",
    "ask_sz",
    "l1_depth_usd",
    "oi",
    "oracle_px",
    "mark_px",
    "premium",
    "funding",
    "liq_buy_usd",
    "liq_sell_usd",
    "force_cancels",
)
OXARCHIVE_STREAMS: Final[frozenset[str]] = frozenset(_CANONICAL_AUX_ORDER)
OXARCHIVE_LIVE_STREAMS: Final[frozenset[str]] = frozenset({"liq_buy_usd", "liq_sell_usd"})
_EXTENDED_AUX_ORDER: Final[tuple[str, ...]] = (
    "quote_vol",
    "venue_is_hip3",
    "pos_long_entry",
    "pos_short_entry",
    "pos_long_t10",
    "pos_short_t10",
    "pos_degraded",
    "oi_one_side_usd",
    "mid_px",
    "impact_bid",
    "impact_ask",
    "liq_long_24h_usd",
    "liq_short_24h_usd",
    "of_limit_placed",
    "of_canceled",
    "of_filled",
    "of_force_canceled",
    "of_triggered",
    "vwap_breadth_pct",
    "maj_liq_long_15m_usd",
    "maj_liq_short_15m_usd",
    "s2_fuel_up_usd",
    "s2_fuel_dn_usd",
    "s3_trigger_skew_2pct",
)
_ALL_CANONICAL_AUX_ORDER: Final[tuple[str, ...]] = (*_CANONICAL_AUX_ORDER, *_EXTENDED_AUX_ORDER)
OXARCHIVE_EXTENDED_STREAMS: Final[frozenset[str]] = frozenset(_EXTENDED_AUX_ORDER)
OXARCHIVE_ALL_STREAMS: Final[frozenset[str]] = OXARCHIVE_STREAMS | OXARCHIVE_EXTENDED_STREAMS
OXARCHIVE_LIVE_POLL_STREAMS: Final[frozenset[str]] = (
    OXARCHIVE_EXTENDED_STREAMS - frozenset({"quote_vol"})
) | frozenset({"force_cancels"})

_POS_STREAMS: Final[frozenset[str]] = frozenset(
    {"pos_long_entry", "pos_short_entry", "pos_long_t10", "pos_short_t10", "pos_degraded"}
)
_OI_EXT_STREAMS: Final[frozenset[str]] = frozenset(
    {"oi_one_side_usd", "mid_px", "impact_bid", "impact_ask"}
)
_LIQ_24H_STREAMS: Final[frozenset[str]] = frozenset({"liq_long_24h_usd", "liq_short_24h_usd"})
_MAJ_LIQ_15M_STREAMS: Final[frozenset[str]] = frozenset(
    {"maj_liq_long_15m_usd", "maj_liq_short_15m_usd"}
)
_ORDER_FLOW_EXT_STREAMS: Final[frozenset[str]] = frozenset(
    {"of_limit_placed", "of_canceled", "of_filled", "of_force_canceled", "of_triggered"}
)
_ORDER_FLOW_ALL_STREAMS: Final[frozenset[str]] = _ORDER_FLOW_EXT_STREAMS | frozenset(
    {"force_cancels"}
)
_S2_FUEL_STREAMS: Final[frozenset[str]] = frozenset({"s2_fuel_up_usd", "s2_fuel_dn_usd"})
_S3_SKEW_STREAMS: Final[frozenset[str]] = frozenset({"s3_trigger_skew_2pct"})

_BAR_15M_MS: Final[int] = 900_000
_HOUR_MS: Final[int] = 3_600_000
_DAY_MS: Final[int] = 86_400_000
_POS_MAX_STALE_MS: Final[int] = 2 * _HOUR_MS
_BREADTH_MAX_STALE_MS: Final[int] = _HOUR_MS

_RAW_TICK_L1_STREAMS: Final[frozenset[str]] = frozenset(
    {"bid_sz", "ask_sz", "l1_depth_usd", "buy_vol", "sell_vol"}
)
_DEFAULT_RAW_WINDOW_STREAMS: Final[frozenset[str]] = OXARCHIVE_STREAMS - frozenset(
    {"force_cancels"}
)
_ISO_TZ_SUFFIX_RE: Final[str] = r"(?:[Zz]|[+-]\d{2}:?\d{2})$"
_INT64_BOUND: Final[int] = 1 << 63
_TS_KEYS: Final[tuple[str, ...]] = (
    "timestamp",
    "timestamp_ms",
    "ts_ms",
    "t",
    "snapshot_ts_ms",
    "snapshot_ts",
    "calculated_at_ms",
    "calculated_at",
)
_CANDLE_1M_COLS: Final[tuple[str, ...]] = (
    *_TS_KEYS,
    "open",
    "o",
    "high",
    "h",
    "low",
    "l",
    "close",
    "c",
    "volume",
    "v",
    "quote_volume",
    "quote_vol",
    "qv",
)
_LIQ_BUY_KEYS: Final[tuple[str, ...]] = ("short_usd", "short_liq_usd", "buy_usd", "liq_buy_usd")
_LIQ_SELL_KEYS: Final[tuple[str, ...]] = ("long_usd", "long_liq_usd", "sell_usd", "liq_sell_usd")
_ORDER_FLOW_KEY_MAP: Final[tuple[tuple[str, tuple[str, ...]], ...]] = (
    ("force_cancels", ("orders_force_canceled", "force_cancels")),
    ("of_limit_placed", ("limit_orders_placed", "of_limit_placed")),
    ("of_canceled", ("orders_canceled", "of_canceled")),
    ("of_filled", ("orders_filled", "of_filled")),
    ("of_force_canceled", ("orders_force_canceled", "force_cancels", "of_force_canceled")),
    ("of_triggered", ("orders_triggered", "of_triggered")),
)
_OI_BID_KEYS: Final[tuple[str, ...]] = ("impact_bid_price", "impact_bid", "bid_price")
_OI_ASK_KEYS: Final[tuple[str, ...]] = ("impact_ask_price", "impact_ask", "ask_price")
_OI_SPREAD_COLS: Final[tuple[str, ...]] = (*_OI_BID_KEYS, *_OI_ASK_KEYS, "spread")
_OI_ONE_SIDE_COLS: Final[tuple[str, ...]] = (
    "open_interest_one_side_usd",
    "oi_one_side_usd",
    "open_interest",
    "oi",
    "mark_price",
    "mark",
    "mark_px",
)


def _sanitize_scalar_cell(val: Any) -> int | float | str | None:
    """Coerce JSON scalar cells while mapping ``bool``, ``None``, and containers to ``None``."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int | np.integer):
        iv = int(val)
        return iv if -_INT64_BOUND <= iv < _INT64_BOUND else float(iv)
    if isinstance(val, float | np.floating):
        return float(val)
    return val if isinstance(val, str) else None


def _row_ts_ms(row: Mapping[str, Any]) -> int | None:
    """Extract UTC epoch ms from a 0xArchive row (``timestamp``, ``timestamp_ms``, ``t``)."""
    for key in _TS_KEYS:
        raw = _sanitize_scalar_cell(row.get(key))
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            continue
        if isinstance(raw, float) and not math.isfinite(raw):
            continue
        try:
            return parse_ts_ms(raw)
        except TypeError, ValueError:
            continue
    return None


def _rows_to_polars(
    rows: Sequence[Any],
    columns: Sequence[str],
) -> pl.DataFrame:
    """Project requested ``columns`` from JSON row mappings into a sanitized Polars DataFrame.

    Skips unused/arbitrary JSON metadata fields (preventing ``SchemaError`` on heterogeneous
    nested dicts/lists) and maps ``bool`` / nested container cells strictly to ``null``.
    """
    valid_rows = [r for r in rows if isinstance(r, Mapping)]
    if not valid_rows:
        return pl.DataFrame()

    unique_cols = tuple(dict.fromkeys(columns))
    series_list: list[pl.Series] = []
    sanitize = _sanitize_scalar_cell
    for col in unique_cols:
        has_value = False
        vals: list[int | float | str | None] = []
        append = vals.append
        for row in valid_rows:
            cell = sanitize(row.get(col))
            if cell is not None:
                has_value = True
            append(cell)
        if has_value:
            series_list.append(pl.Series(col, vals, strict=False))
    return pl.DataFrame(series_list) if series_list else pl.DataFrame()


def _pl_ts_ms_col(df: pl.DataFrame, col: str) -> pl.Expr | None:
    dt = df.schema.get(col)
    if dt is None or dt == pl.Null or dt == pl.Boolean:
        return None
    if dt.is_integer():
        return pl.col(col).cast(pl.Int64, strict=False)
    if dt.is_float():
        return (
            pl.when(pl.col(col).is_finite())
            .then(pl.col(col).cast(pl.Int64, strict=False))
            .otherwise(None)
        )
    s = pl.col(col).cast(pl.String).str.strip_chars()
    num_f = s.cast(pl.Float64, strict=False)
    num_i = pl.when(num_f.is_finite()).then(num_f.cast(pl.Int64, strict=False)).otherwise(None)
    with_tz = pl.when(s.str.contains(_ISO_TZ_SUFFIX_RE)).then(s).otherwise(s + "Z")
    iso_us = with_tz.str.to_datetime(time_unit="us", time_zone="UTC", strict=False).dt.epoch("us")
    iso_ms = (iso_us + 500) // 1000
    return (
        pl.when(s.str.len_bytes() > 0)
        .then(pl.coalesce([s.cast(pl.Int64, strict=False), num_i, iso_ms]))
        .otherwise(None)
    )


def _pl_ts_ms_expr(df: pl.DataFrame) -> pl.Expr:
    exprs = [e for key in _TS_KEYS if (e := _pl_ts_ms_col(df, key)) is not None]
    if not exprs:
        return pl.lit(None, dtype=pl.Int64)
    return pl.coalesce(exprs) if len(exprs) > 1 else exprs[0]


def _pl_coalesce_float(df: pl.DataFrame, *keys: str) -> pl.Expr:
    exprs: list[pl.Expr] = []
    for key in keys:
        dt = df.schema.get(key)
        if dt is None or dt == pl.Null or dt == pl.Boolean:
            continue
        if dt.is_numeric():
            exprs.append(pl.col(key).cast(pl.Float64, strict=False))
        else:
            s = pl.col(key).cast(pl.String).str.strip_chars()
            exprs.append(
                pl.when(s.str.len_bytes() > 0)
                .then(s.cast(pl.Float64, strict=False))
                .otherwise(None)
            )
    if not exprs:
        return pl.lit(math.nan, dtype=pl.Float64)
    merged = pl.coalesce(exprs) if len(exprs) > 1 else exprs[0]
    return merged.fill_null(math.nan)


def _pl_oi_spread_expr(df: pl.DataFrame) -> pl.Expr:
    imp_bid = _pl_coalesce_float(df, *_OI_BID_KEYS)
    imp_ask = _pl_coalesce_float(df, *_OI_ASK_KEYS)
    fb = _pl_coalesce_float(df, "spread")
    valid_fb = pl.when(fb.is_finite() & (fb >= 0.0)).then(fb).otherwise(math.nan)
    return (
        pl.when(imp_bid.is_finite() & imp_ask.is_finite() & (imp_bid > 0.0) & (imp_ask >= imp_bid))
        .then(imp_ask - imp_bid)
        .otherwise(valid_fb)
    )


def _pl_oi_one_side_usd_expr(df: pl.DataFrame) -> pl.Expr:
    oi_usd_raw = _pl_coalesce_float(df, "open_interest_one_side_usd", "oi_one_side_usd")
    oi_c = _pl_coalesce_float(df, "open_interest", "oi")
    mk = _pl_coalesce_float(df, "mark_price", "mark", "mark_px")
    return (
        pl.when(oi_usd_raw.is_finite() & (oi_usd_raw > 0.0))
        .then(oi_usd_raw)
        .when(oi_c.is_finite() & (oi_c > 0.0) & mk.is_finite() & (mk > 0.0))
        .then(oi_c * 0.5 * mk)
        .otherwise(0.0)
    )


def _extract_latest_object(raw_data: Any) -> dict[str, Any] | None:
    """Normalize a 0xArchive response ``data`` field (``dict`` on Core, ``list`` on HIP-3)."""
    if isinstance(raw_data, Mapping):
        return dict(raw_data)
    if isinstance(raw_data, list):
        for item in reversed(raw_data):
            if isinstance(item, Mapping):
                return dict(item)
    return None


def _safe_finite_float(val: Any, default: float = math.nan) -> float:
    cell = _sanitize_scalar_cell(val)
    if cell is None:
        return default
    try:
        out = float(cell)
    except TypeError, ValueError:
        return default
    return out if math.isfinite(out) else default


def _safe_nonneg_float(val: Any, default: float = 0.0) -> float:
    out = _safe_finite_float(val, default)
    return out if out >= 0.0 else default


def _first_present(row: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if (val := row.get(key)) is not None:
            return val
    return None


def _is_stale_row(
    row: Mapping[str, Any],
    now_ms: int | None,
    max_stale_ms: int | None,
) -> bool:
    if now_ms is None or max_stale_ms is None:
        return False
    ts_ms = _row_ts_ms(row)
    return ts_ms is not None and (now_ms - ts_ms) > max_stale_ms


def _parse_liq_vol_pair(row: Mapping[str, Any]) -> tuple[float, float]:
    return (
        _safe_nonneg_float(_first_present(row, "long_usd", "long_liq_usd")),
        _safe_nonneg_float(_first_present(row, "short_usd", "short_liq_usd")),
    )


def _causal_ffill_indices(
    ts_sorted: Sequence[int],
    boundaries_ms: np.ndarray,
    max_stale_ms: int,
) -> tuple[np.ndarray, np.ndarray]:
    ts_arr = np.asarray(ts_sorted, dtype=np.int64)
    idx = np.searchsorted(ts_arr, boundaries_ms, side="right") - 1
    valid = (idx >= 0) & ((boundaries_ms - ts_arr[np.maximum(idx, 0)]) <= max_stale_ms)
    return valid, idx[valid]


def parse_position_summary_scalars(
    row: Mapping[str, Any] | None,
    *,
    now_ms: int | None = None,
    max_stale_ms: int | None = _POS_MAX_STALE_MS,
) -> dict[str, float] | None:
    """Parse a ``/positions/{sym}/summary`` dict into finite barbell scalar aux values."""
    if not isinstance(row, Mapping) or _is_stale_row(row, now_ms, max_stale_ms):
        return None
    le = _safe_finite_float(row.get("long_avg_entry_price"))
    se = _safe_finite_float(row.get("short_avg_entry_price"))
    lt10 = _safe_finite_float(row.get("long_top10_value_share"))
    st10 = _safe_finite_float(row.get("short_top10_value_share"))
    if not (
        math.isfinite(le)
        and le > 0.0
        and math.isfinite(se)
        and se > 0.0
        and math.isfinite(lt10)
        and math.isfinite(st10)
    ):
        return None
    quality = str(row.get("quality") or "ok").strip().lower()
    return {
        "pos_long_entry": le,
        "pos_short_entry": se,
        "pos_long_t10": lt10,
        "pos_short_t10": st10,
        "pos_degraded": 1.0 if quality == "degraded" else 0.0,
    }


def parse_oi_current_scalars(row: Mapping[str, Any] | None) -> dict[str, float]:
    """Parse a ``/openinterest/{sym}/current`` dict into finite scalar aux values."""
    if not isinstance(row, Mapping):
        return {}
    out: dict[str, float] = {}
    mk = _safe_finite_float(row.get("mark_price") or row.get("mark") or row.get("mark_px"))
    or_px = _safe_finite_float(row.get("oracle_price") or row.get("oracle") or row.get("oracle_px"))
    mid = _safe_finite_float(row.get("mid_price") or row.get("mid_px") or row.get("mid"))
    if math.isfinite(mk) and mk > 0.0:
        out["mark_px"] = mk
    if math.isfinite(or_px) and or_px > 0.0:
        out["oracle_px"] = or_px
    if math.isfinite(mid) and mid > 0.0:
        out["mid_px"] = mid
    elif "mark_px" in out:
        out["mid_px"] = out["mark_px"]

    oi_usd = _safe_nonneg_float(row.get("open_interest_one_side_usd") or row.get("oi_one_side_usd"))
    if oi_usd <= 0.0:
        oi_c = _safe_nonneg_float(row.get("open_interest") or row.get("oi"))
        ref_mk = mk if math.isfinite(mk) and mk > 0.0 else 0.0
        if oi_c > 0.0 and ref_mk > 0.0:
            oi_usd = oi_c * 0.5 * ref_mk
    out["oi_one_side_usd"] = oi_usd
    out["impact_bid"] = _safe_nonneg_float(_first_present(row, "impact_bid_price", "impact_bid"))
    out["impact_ask"] = _safe_nonneg_float(_first_present(row, "impact_ask_price", "impact_ask"))
    return out


def parse_vwap_breadth_scalar(
    row: Mapping[str, Any] | None,
    *,
    now_ms: int | None = None,
    max_stale_ms: int | None = _BREADTH_MAX_STALE_MS,
) -> float | None:
    """Parse a ``/breadth/above-vwap/current`` dict into a finite ``vwap_breadth_pct`` float."""
    if not isinstance(row, Mapping) or _is_stale_row(row, now_ms, max_stale_ms):
        return None
    val = _safe_finite_float(row.get("value_pct"))
    return val if math.isfinite(val) else None


def _aggregate_candles_1m(
    candle_rows: Sequence[Mapping[str, Any]],
    start_aligned: int,
    n_minutes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bucket server-side 1m candle rows onto ``[start_aligned, start_aligned + n_minutes*60s)``."""
    open_px = np.full(n_minutes, np.nan, dtype=np.float64)
    high = np.full(n_minutes, np.nan, dtype=np.float64)
    low = np.full(n_minutes, np.nan, dtype=np.float64)
    close = np.full(n_minutes, np.nan, dtype=np.float64)
    volume = np.zeros(n_minutes, dtype=np.float64)
    quote_vol = np.zeros(n_minutes, dtype=np.float64)
    if not candle_rows or n_minutes <= 0:
        return open_px, high, low, close, volume, quote_vol

    end_aligned = start_aligned + n_minutes * 60_000
    df = _rows_to_polars(candle_rows, _CANDLE_1M_COLS)
    if df.is_empty():
        return open_px, high, low, close, volume, quote_vol
    parsed = df.select(
        _pl_ts_ms_expr(df).alias("_tms"),
        _pl_coalesce_float(df, "open", "o").alias("_o_raw"),
        _pl_coalesce_float(df, "high", "h").alias("_h_raw"),
        _pl_coalesce_float(df, "low", "l").alias("_l_raw"),
        _pl_coalesce_float(df, "close", "c").alias("_c"),
        _pl_coalesce_float(df, "volume", "v").alias("_v_raw"),
        _pl_coalesce_float(df, "quote_volume", "quote_vol", "qv").alias("_qv_raw"),
    ).filter(
        pl.col("_tms").is_not_null()
        & (pl.col("_tms") >= start_aligned)
        & (pl.col("_tms") < end_aligned)
        & pl.col("_c").is_finite()
        & (pl.col("_c") > 0.0)
    )
    if parsed.is_empty():
        return open_px, high, low, close, volume, quote_vol

    o_expr = (
        pl.when(pl.col("_o_raw").is_finite() & (pl.col("_o_raw") > 0.0))
        .then(pl.col("_o_raw"))
        .otherwise(pl.col("_c"))
    )
    v_expr = (
        pl.when(pl.col("_v_raw").is_finite() & (pl.col("_v_raw") >= 0.0))
        .then(pl.col("_v_raw"))
        .otherwise(0.0)
    )
    qv_expr = (
        pl.when(pl.col("_qv_raw").is_finite() & (pl.col("_qv_raw") >= 0.0))
        .then(pl.col("_qv_raw"))
        .otherwise(v_expr * pl.col("_c"))
    )
    cleaned = (
        parsed.select(
            pl.col("_tms"),
            ((pl.col("_tms") - start_aligned) // 60_000).alias("_idx"),
            o_expr.alias("_o"),
            pl.when(pl.col("_h_raw").is_finite() & (pl.col("_h_raw") > 0.0))
            .then(pl.max_horizontal("_h_raw", o_expr, "_c"))
            .otherwise(pl.max_horizontal(o_expr, "_c"))
            .alias("_h"),
            pl.when(pl.col("_l_raw").is_finite() & (pl.col("_l_raw") > 0.0))
            .then(pl.min_horizontal("_l_raw", o_expr, "_c"))
            .otherwise(pl.min_horizontal(o_expr, "_c"))
            .alias("_l"),
            pl.col("_c"),
            v_expr.alias("_v"),
            qv_expr.alias("_qv"),
        )
        .sort("_tms", maintain_order=True)
        .unique(subset=["_tms"], keep="last", maintain_order=True)
    )
    if cleaned["_idx"].n_unique() < cleaned.height:
        cleaned = cleaned.group_by("_idx", maintain_order=True).agg(
            pl.col("_o").first(),
            pl.col("_h").max(),
            pl.col("_l").min(),
            pl.col("_c").last(),
            pl.col("_v").sum(),
            pl.col("_qv").sum(),
        )

    idx = cleaned["_idx"].to_numpy().astype(np.intp, copy=False)
    for target_arr, col_name in (
        (open_px, "_o"),
        (high, "_h"),
        (low, "_l"),
        (close, "_c"),
        (volume, "_v"),
        (quote_vol, "_qv"),
    ):
        target_arr[idx] = cleaned[col_name].to_numpy()
    return open_px, high, low, close, volume, quote_vol


def _aggregate_nonneg_1m_buckets(
    rows: Sequence[Mapping[str, Any]],
    start_aligned: int,
    n_minutes: int,
    *field_key_groups: tuple[str, ...],
) -> tuple[np.ndarray, ...]:
    """Bucket server-side 1m additive non-negative fields onto ``[start_aligned, end_aligned)``."""
    outs = tuple(np.zeros(n_minutes, dtype=np.float64) for _ in field_key_groups)
    if not rows or n_minutes <= 0:
        return outs

    df = _rows_to_polars(rows, (*_TS_KEYS, *(*grp for grp in field_key_groups)))
    if df.is_empty():
        return outs

    end_aligned = start_aligned + n_minutes * 60_000
    col_names = [f"_v{i}" for i in range(len(field_key_groups))]
    val_exprs = [
        pl.when((raw := _pl_coalesce_float(df, *grp)).is_finite() & (raw >= 0.0))
        .then(raw)
        .otherwise(0.0)
        .alias(cname)
        for cname, grp in zip(col_names, field_key_groups, strict=True)
    ]
    parsed = (
        df.select(_pl_ts_ms_expr(df).alias("_tms"), *val_exprs)
        .filter(
            pl.col("_tms").is_not_null()
            & (pl.col("_tms") >= start_aligned)
            & (pl.col("_tms") < end_aligned)
        )
        .sort("_tms", maintain_order=True)
        .unique(subset=["_tms"], keep="last", maintain_order=True)
        .with_columns(((pl.col("_tms") - start_aligned) // 60_000).alias("_idx"))
    )
    if parsed.is_empty():
        return outs
    if parsed["_idx"].n_unique() < parsed.height:
        parsed = parsed.group_by("_idx", maintain_order=True).agg(
            *(pl.col(cname).sum() for cname in col_names)
        )
    idx = parsed["_idx"].to_numpy().astype(np.intp, copy=False)
    for out_arr, cname in zip(outs, col_names, strict=True):
        out_arr[idx] = parsed[cname].to_numpy()
    return outs


def _compute_rolling_24h_liq_causal(
    boundaries_ms: np.ndarray,
    liq_1h_rows: Sequence[Mapping[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact causal 24h realized liquidation sums over closed 1h buckets."""
    n = len(boundaries_ms)
    out_long = np.zeros(n, dtype=np.float64)
    out_short = np.zeros(n, dtype=np.float64)
    if n == 0 or not liq_1h_rows:
        return out_long, out_short

    by_hr: dict[int, tuple[float, float]] = {}
    for row in liq_1h_rows:
        ts = _row_ts_ms(row)
        if ts is not None:
            by_hr[(ts // _HOUR_MS) * _HOUR_MS] = _parse_liq_vol_pair(row)

    if not by_hr:
        return out_long, out_short

    ts_sorted = sorted(by_hr)
    pref_l = [0.0]
    pref_s = [0.0]
    acc_l = 0.0
    acc_s = 0.0
    for ts_hr in ts_sorted:
        lv, sv = by_hr[ts_hr]
        acc_l += lv
        acc_s += sv
        pref_l.append(acc_l)
        pref_s.append(acc_s)

    for i, b_ms in enumerate(np.asarray(boundaries_ms, dtype=np.int64).tolist()):
        lo = bisect.bisect_left(ts_sorted, b_ms - _DAY_MS)
        hi = bisect.bisect_right(ts_sorted, b_ms - _HOUR_MS)
        if hi > lo:
            out_long[i] = pref_l[hi] - pref_l[lo]
            out_short[i] = pref_s[hi] - pref_s[lo]
    return out_long, out_short


def _align_15m_liq_causal(
    liq_15m_rows: Sequence[Mapping[str, Any]],
    start_aligned: int,
    n_minutes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Place closed 15m liquidation totals strictly on their closing 1m bar (zero lookahead)."""
    out_long = np.zeros(n_minutes, dtype=np.float64)
    out_short = np.zeros(n_minutes, dtype=np.float64)
    if n_minutes <= 0 or not liq_15m_rows:
        return out_long, out_short

    by_bar: dict[int, tuple[float, float]] = {}
    for row in liq_15m_rows:
        ts = _row_ts_ms(row)
        if ts is not None:
            by_bar[(ts // _BAR_15M_MS) * _BAR_15M_MS] = _parse_liq_vol_pair(row)

    for bar_open, (lv, sv) in by_bar.items():
        bar_close = bar_open + _BAR_15M_MS
        if bar_close <= start_aligned:
            continue
        idx = (bar_close - start_aligned) // 60_000 - 1
        if 0 <= idx < n_minutes:
            out_long[idx] = lv
            out_short[idx] = sv
    return out_long, out_short


def _empty_enriched_frame(required_streams: frozenset[str]) -> pl.DataFrame:
    """Build an empty 0-row Polars DataFrame with canonical ``fetch_enriched_window`` schema."""
    active = set(required_streams)
    if "liq_buy_usd" in active or "liq_sell_usd" in active:
        active.update(("liq_buy_usd", "liq_sell_usd"))
    schema: dict[str, pl.DataType] = {
        "ts_event": pl.Int64(),
        **dict.fromkeys(("open", "high", "low", "close", "volume"), pl.Float64()),
        **{name: pl.Float64() for name in _ALL_CANONICAL_AUX_ORDER if name in active},
    }
    return pl.DataFrame(schema=schema)


class OxArchiveClient:
    """Thread-safe pooled HTTP/1.1 cursor-paginated client for 0xArchive HIP-3 endpoints."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = OXARCHIVE_BASE_URL,
        max_rps: float = MAX_ALLOWED_RPS,
        max_connections: int = 16,
        timeout: float = 60.0,
        retries: int = 5,
        user_agent: str | None = None,
        env_file: Path | None = None,
        transport: httpx.BaseTransport | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        resolved_key = (
            api_key
            if api_key is not None
            else load_env_secret(
                OXARCHIVE_API_KEY_ENV_NAMES,
                env_file=env_file,
                label="0xArchive API key",
            )
        )
        if not resolved_key:
            raise ValueError("api_key must be non-empty")
        self._api_key = resolved_key
        self._base_url = base_url.rstrip("/")
        self._retries = max(1, int(retries))
        self._retry_policy = RetryPolicy(
            retries=self._retries,
            status_backoff_factor=1.2,
            transport_backoff_factor=0.8,
            exponential=False,
            jitter=0.0,
            min_delay=0.1,
            max_delay=10.0,
        )
        self._sleeper = sleeper
        self._bucket = TokenBucket(
            rate_per_sec=min(float(max_rps), MAX_ALLOWED_RPS),
            capacity=1.0,
        )
        self._stats_lock = threading.Lock()
        self.total_requests = 0

        resolved_ua = user_agent if user_agent is not None else f"naughty/{package_version()}"
        limits = httpx.Limits(
            max_connections=max_connections,
            max_keepalive_connections=max_connections,
        )
        headers = {
            "X-API-Key": self._api_key,
            "0xArchive-Version": OXARCHIVE_VERSION,
            "User-Agent": resolved_ua,
            "Accept-Encoding": "gzip",
        }
        self._client = httpx.Client(
            base_url=self._base_url,
            headers=headers,
            http2=False,
            timeout=timeout,
            limits=limits,
            transport=transport,
        )

    def __repr__(self) -> str:
        return (
            f"OxArchiveClient(base_url={self._base_url!r}, "
            f"max_rps={self._bucket.rate:.1f}, total_requests={self.total_requests})"
        )

    def close(self) -> None:
        self._client.close()

    def __del__(self) -> None:
        client = getattr(self, "_client", None)
        if client is not None and not client.is_closed:
            with suppress(Exception):
                client.close()

    def __enter__(self) -> OxArchiveClient:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        del exc_type, exc, tb
        self.close()

    def _increment_requests(self) -> None:
        with self._stats_lock:
            self.total_requests += 1

    def get_json(self, path: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Issue a rate-limited GET request with retry/backoff and return decoded JSON."""
        resp = request_with_retry(
            self._client,
            "GET",
            path,
            policy=self._retry_policy,
            bucket=self._bucket,
            sleeper=self._sleeper,
            on_request=self._increment_requests,
            service_label="0xArchive",
            params=params,
        )
        try:
            payload = resp.json()
        except ValueError as exc:
            raise AdapterRequestError(
                f"0xArchive returned malformed JSON on {path}: {resp.text[:200]}",
                status_code=resp.status_code,
                url=path,
            ) from exc
        if not isinstance(payload, Mapping):
            raise AdapterRequestError(
                f"0xArchive expected JSON object on {path}, got {type(payload).__name__}",
                status_code=resp.status_code,
                url=path,
            )
        return dict(payload)

    def fetch_paginated(
        self,
        path: str,
        start_ms: int,
        end_ms: int,
        *,
        limit: int,
        extra_params: Mapping[str, Any] | None = None,
        inclusive_end: bool = True,
    ) -> list[dict[str, Any]]:
        """Cursor-paginated range fetcher supporting optional query ``extra_params``."""
        out: list[dict[str, Any]] = []
        cur = int(start_ms)
        hi = int(end_ms)
        cursor: str | None = None
        seen_cursors: set[str] = set()

        while cur <= hi if inclusive_end else cur < hi:
            params: dict[str, Any] = {"start": cur, "end": hi, "limit": limit}
            if extra_params is not None:
                params.update(extra_params)
            if cursor is not None:
                params["cursor"] = cursor

            res = self.get_json(path, params=params)
            raw_data = res.get("data")
            if isinstance(raw_data, Mapping):
                batch: list[Any] = [raw_data]
            elif isinstance(raw_data, list):
                batch = raw_data
            else:
                batch = []
            if not batch:
                break

            max_ts = cur
            for row in batch:
                if not isinstance(row, Mapping):
                    continue
                tms = _row_ts_ms(row)
                if tms is not None and tms > max_ts:
                    max_ts = tms
                out.append(row if type(row) is dict else dict(row))

            meta = res.get("meta")
            meta_map = meta if isinstance(meta, Mapping) else {}
            next_cursor = meta_map.get("next_cursor")
            has_more = meta_map.get("has_more")

            if has_more is False:
                break
            if next_cursor:
                cursor_str = str(next_cursor)
                if cursor_str in seen_cursors:
                    break
                seen_cursors.add(cursor_str)
                cursor = cursor_str
            elif len(batch) >= limit and max_ts > cur:
                cur = max_ts + (1 if inclusive_end else 0)
                cursor = None
            else:
                break

        return out

    def _endpoint_prefix(self, symbol: str) -> str:
        return "/v1/hyperliquid/hip3" if ":" in symbol else "/v1/hyperliquid"

    def _symbol_path(self, endpoint: str, symbol: str, suffix: str = "") -> str:
        q_sym = urllib.parse.quote(symbol, safe="")
        return f"{self._endpoint_prefix(symbol)}/{endpoint}/{q_sym}{suffix}"

    def _fetch_symbol_range(
        self,
        endpoint: str,
        symbol: str,
        start_ms: int,
        end_ms: int,
        *,
        suffix: str = "",
        interval: str | None = None,
        limit: int = 1000,
        inclusive_end: bool = True,
    ) -> list[dict[str, Any]]:
        return self.fetch_paginated(
            self._symbol_path(endpoint, symbol, suffix),
            start_ms,
            end_ms,
            limit=limit,
            extra_params={"interval": interval} if interval is not None else None,
            inclusive_end=inclusive_end,
        )

    def fetch_trades_raw(self, symbol: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
        return self._fetch_symbol_range(
            "trades", symbol, start_ms, end_ms, limit=50_000, inclusive_end=False
        )

    def fetch_orderbook_l1_raw(
        self,
        symbol: str,
        start_ms: int,
        end_ms: int,
        *,
        pre_seed_ms: int = 600_000,
        slice_minutes: int = 150,
    ) -> list[dict[str, Any]]:
        lo, hi = int(start_ms), int(end_ms)
        if lo > hi:
            return []
        path = self._symbol_path("orderbook", symbol, "/history")
        step_ms = max(1, int(slice_minutes)) * 60_000
        rows: list[dict[str, Any]] = []
        cur = lo - max(0, int(pre_seed_ms))
        while cur <= hi:
            nxt = min(cur + step_ms, hi)
            rows.extend(
                self.fetch_paginated(
                    path, cur, nxt, limit=1000, extra_params={"depth": 1}, inclusive_end=True
                )
            )
            cur = nxt + 1
        return rows

    def fetch_open_interest_raw(
        self, symbol: str, start_ms: int, end_ms: int
    ) -> list[dict[str, Any]]:
        return self._fetch_symbol_range("openinterest", symbol, start_ms, end_ms)

    def fetch_open_interest_current(self, symbol: str) -> dict[str, Any] | None:
        """Fetch current OI/basis/impact BBO snapshot via ``/openinterest/{sym}/current``."""
        res = self.get_json(self._symbol_path("openinterest", symbol, "/current"))
        return _extract_latest_object(res.get("data"))

    def fetch_positions_summary(self, symbol: str) -> dict[str, Any] | None:
        """Fetch latest positioning summary via ``/positions/{sym}/summary``."""
        res = self.get_json(self._symbol_path("positions", symbol, "/summary"))
        return _extract_latest_object(res.get("data"))

    def fetch_positions_summary_history(
        self, symbol: str, start_ms: int, end_ms: int, *, limit: int = 200
    ) -> list[dict[str, Any]]:
        """Fetch historical positioning summaries via ``/positions/{sym}/summary``."""
        return self._fetch_symbol_range(
            "positions", symbol, start_ms, end_ms, suffix="/summary", limit=limit
        )

    def fetch_funding_raw(self, symbol: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
        return self._fetch_symbol_range("funding", symbol, start_ms, end_ms)

    def fetch_funding_1h(self, symbol: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
        """Fetch hourly ``:00`` funding snapshots via server-side ``interval=1h``."""
        return self._fetch_symbol_range("funding", symbol, start_ms, end_ms, interval="1h")

    def fetch_candles_1m(self, symbol: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
        """Fetch server-side 1-minute OHLCV candles via ``/candles/{sym}?interval=1m``."""
        return self._fetch_symbol_range("candles", symbol, start_ms, end_ms, interval="1m")

    def fetch_liquidation_volume(
        self,
        symbol: str,
        start_ms: int,
        end_ms: int,
        *,
        interval: str = "1m",
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Fetch server-side liquidation USD volume via ``/liquidations/{sym}/volume``."""
        return self._fetch_symbol_range(
            "liquidations",
            symbol,
            start_ms,
            end_ms,
            suffix="/volume",
            interval=interval,
            limit=limit,
        )

    def fetch_liquidation_volume_1m(
        self, symbol: str, start_ms: int, end_ms: int
    ) -> list[dict[str, Any]]:
        """Fetch server-side 1m liquidation USD volume via ``/liquidations/{sym}/volume``."""
        return self.fetch_liquidation_volume(symbol, start_ms, end_ms, interval="1m")

    def fetch_order_flow(
        self,
        symbol: str,
        start_ms: int,
        end_ms: int,
        *,
        interval: str = "1m",
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Fetch server-side order flow counts via ``/orders/{sym}/flow``."""
        return self._fetch_symbol_range(
            "orders",
            symbol,
            start_ms,
            end_ms,
            suffix="/flow",
            interval=interval,
            limit=limit,
        )

    def fetch_order_flow_1m(self, symbol: str, start_ms: int, end_ms: int) -> list[dict[str, Any]]:
        """Fetch server-side 1m order flow (including force cancels) via ``/orders/{sym}/flow``."""
        return self.fetch_order_flow(symbol, start_ms, end_ms, interval="1m")

    def fetch_vwap_breadth_current(self) -> dict[str, Any] | None:
        """Fetch venue-wide Hyperliquid session VWAP breadth via ``/breadth/above-vwap/current``."""
        res = self.get_json("/v1/hyperliquid/breadth/above-vwap/current")
        return _extract_latest_object(res.get("data"))

    def fetch_vwap_breadth_history(
        self,
        start_ms: int,
        end_ms: int,
        *,
        interval: str = "15m",
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Fetch historical session VWAP breadth via ``/v1/hyperliquid/breadth/above-vwap``."""
        return self.fetch_paginated(
            "/v1/hyperliquid/breadth/above-vwap",
            start_ms,
            end_ms,
            limit=limit,
            extra_params={"interval": interval},
            inclusive_end=True,
        )

    def fetch_liquidation_levels(
        self,
        symbol: str,
        *,
        range_pct: int = 6,
        buckets: int = 24,
    ) -> dict[str, Any] | None:
        """Fetch current liquidation-levels book via ``/liquidations/{sym}/levels``."""
        res = self.get_json(
            self._symbol_path("liquidations", symbol, "/levels"),
            params={"range_pct": int(range_pct), "buckets": int(buckets)},
        )
        return _extract_latest_object(res.get("data"))

    def fetch_liquidation_levels_history(
        self,
        symbol: str,
        start_ms: int,
        end_ms: int,
        *,
        range_pct: int = 6,
        buckets: int = 24,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Fetch historical liquidation-levels books via ``/liquidations/{sym}/levels/history``."""
        return self.fetch_paginated(
            self._symbol_path("liquidations", symbol, "/levels/history"),
            start_ms,
            end_ms,
            limit=limit,
            extra_params={"range_pct": int(range_pct), "buckets": int(buckets)},
            inclusive_end=True,
        )

    def fetch_trigger_levels(
        self,
        symbol: str,
        *,
        range_pct: int = 6,
        buckets: int = 24,
    ) -> dict[str, Any] | None:
        """Fetch current pending trigger-levels book via ``/orders/{sym}/trigger-levels``."""
        res = self.get_json(
            self._symbol_path("orders", symbol, "/trigger-levels"),
            params={"range_pct": int(range_pct), "buckets": int(buckets)},
        )
        return _extract_latest_object(res.get("data"))

    def fetch_trigger_levels_history(
        self,
        symbol: str,
        start_ms: int,
        end_ms: int,
        *,
        range_pct: int = 6,
        buckets: int = 24,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Fetch historical trigger-levels books via ``/orders/{sym}/trigger-levels/history``."""
        return self.fetch_paginated(
            self._symbol_path("orders", symbol, "/trigger-levels/history"),
            start_ms,
            end_ms,
            limit=limit,
            extra_params={"range_pct": int(range_pct), "buckets": int(buckets)},
            inclusive_end=True,
        )

    def fetch_liquidations_raw(
        self, symbol: str, start_ms: int, end_ms: int
    ) -> list[dict[str, Any]]:
        return self._fetch_symbol_range("liquidations", symbol, start_ms, end_ms)

    def fetch_liquidations_window(
        self, coin: str, start_ms: int, end_ms: int
    ) -> list[LiquidationTick]:
        """Fetch and normalize 0xArchive liquidations for ``coin`` in ``[start_ms, end_ms]``."""
        lo, hi = int(start_ms), int(end_ms)
        if lo > hi:
            return []
        ticks = [
            tick
            for row in self.fetch_liquidations_raw(coin, lo, hi)
            if (tick := parse_liquidation_row(row, default_coin=coin)) is not None
            and lo <= tick.ts_ms <= hi
        ]
        ticks.sort(key=lambda t: t.ts_ms)
        return ticks

    def fetch_enriched_window(
        self,
        symbol: str,
        start_ms: int,
        end_ms: int,
        *,
        required_streams: frozenset[str] = _DEFAULT_RAW_WINDOW_STREAMS,
        breadth_rows: Sequence[Mapping[str, Any]] | None = None,
    ) -> pl.DataFrame:
        """Fetch causal 1m OHLCV and requested auxiliary streams into a Polars DataFrame.

        When ``required_streams`` does NOT require L1 book sizes (``bid_sz``, ``ask_sz``,
        ``l1_depth_usd``) or aggressive taker volume split (``buy_vol``, ``sell_vol``),
        uses 0xArchive's fast server-side 1m endpoints (``/candles?interval=1m``,
        ``/liquidations/{sym}/volume``, ``/orders/{sym}/flow?interval=1m``,
        ``/openinterest``, ``/funding``, and on-demand extended barbell endpoints).
        Otherwise preserves the full raw tick ``/trades`` + ``depth=1`` ``/orderbook/history``
        reconstruction path.
        """
        lo_ms, hi_ms = int(start_ms), int(end_ms)
        if hi_ms <= lo_ms:
            return _empty_enriched_frame(required_streams)

        start_aligned = (lo_ms // 60_000) * 60_000
        n_minutes = max(1, (hi_ms - start_aligned) // 60_000)
        end_aligned = start_aligned + n_minutes * 60_000
        bucket_end_ms = end_aligned - 1
        boundaries_ms = start_aligned + (np.arange(1, n_minutes + 1, dtype=np.int64) * 60_000)

        ohlcv: (
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
        ) = None
        aux_cols: dict[str, np.ndarray] = {}

        if not (required_streams & _RAW_TICK_L1_STREAMS):
            candle_rows = self.fetch_candles_1m(symbol, start_aligned, bucket_end_ms)
            if candle_rows:
                cand_ohlcv = _aggregate_candles_1m(candle_rows, start_aligned, n_minutes)
                if bool(np.any(np.isfinite(cand_ohlcv[3]) & (cand_ohlcv[3] > 0.0))):
                    ohlcv = cand_ohlcv

        used_fast_1m = ohlcv is not None
        if ohlcv is None:
            ob_rows = self.fetch_orderbook_l1_raw(symbol, start_aligned, end_aligned)
            bid_px, ask_px, bid_sz, ask_sz, _cov = align_l1_orderbook_causal(ob_rows, boundaries_ms)
            close = 0.5 * (bid_px + ask_px)

            trades_raw = self.fetch_trades_raw(symbol, start_aligned, end_aligned)
            trades_df = filter_and_dedup_trades(
                trades_raw, start_aligned, end_aligned, require_crossed=True
            )
            high, low, buy_vol, sell_vol, volume = aggregate_trades_to_1m(
                trades_df, start_aligned, n_minutes, close
            )
            open_px = np.empty_like(close)
            open_px[0] = close[0]
            if n_minutes > 1:
                open_px[1:] = close[:-1]
            quote_vol = np.where(np.isfinite(close) & (close > 0.0), volume * close, 0.0)
            ohlcv = (open_px, high, low, close, volume, quote_vol)

            aux_cols = {
                k: arr
                for k, arr in (
                    ("spread", ask_px - bid_px),
                    ("buy_vol", buy_vol),
                    ("sell_vol", sell_vol),
                    ("bid_sz", bid_sz),
                    ("ask_sz", ask_sz),
                    ("l1_depth_usd", (bid_sz + ask_sz) * close),
                )
                if k in required_streams
            }

        open_px, high, low, close, volume, quote_vol = ohlcv
        base_cols: dict[str, np.ndarray] = {
            "ts_event": boundaries_ms * 1_000_000,
            "open": open_px,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
        if "quote_vol" in required_streams:
            aux_cols["quote_vol"] = quote_vol
        if "venue_is_hip3" in required_streams:
            aux_cols["venue_is_hip3"] = np.full(
                n_minutes, 1.0 if ":" in symbol else 0.0, dtype=np.float64
            )

        def _populate_aligned(
            fetch_fn: Callable[[str, int, int], list[dict[str, Any]]],
            specs: Sequence[tuple[str, tuple[str, ...]]],
            *,
            pre_seed_ms: int = 600_000,
            include_oi_spread: bool = False,
            include_oi_one_side: bool = False,
        ) -> None:
            active = [(name, keys) for name, keys in specs if name in required_streams]
            want_oi_spread = include_oi_spread and ("spread" in required_streams)
            want_oi_one_side = include_oi_one_side and ("oi_one_side_usd" in required_streams)
            if not active and not want_oi_spread and not want_oi_one_side:
                return
            target_names = (
                [name for name, _ in active]
                + (["spread"] if want_oi_spread else [])
                + (["oi_one_side_usd"] if want_oi_one_side else [])
            )
            for name in target_names:
                aux_cols[name] = np.full(n_minutes, np.nan, dtype=np.float64)

            rows = fetch_fn(symbol, start_aligned - pre_seed_ms, end_aligned)
            if not rows:
                return
            proj_cols = [
                *_TS_KEYS,
                *(*keys for _, keys in active),
                *(_OI_SPREAD_COLS if want_oi_spread else ()),
                *(_OI_ONE_SIDE_COLS if want_oi_one_side else ()),
            ]
            df = _rows_to_polars(rows, proj_cols)
            if df.is_empty():
                return
            select_exprs: list[pl.Expr] = [
                _pl_ts_ms_expr(df).alias("_tms"),
                *(_pl_coalesce_float(df, *keys).alias(name) for name, keys in active),
            ]
            if want_oi_spread:
                select_exprs.append(_pl_oi_spread_expr(df).alias("spread"))
            if want_oi_one_side:
                select_exprs.append(_pl_oi_one_side_usd_expr(df).alias("oi_one_side_usd"))

            parsed = (
                df.select(select_exprs)
                .filter(pl.col("_tms").is_not_null())
                .sort("_tms", maintain_order=True)
            )
            if parsed.is_empty():
                return

            ts_sorted = parsed["_tms"].to_numpy().astype(np.int64, copy=False)
            idx = np.searchsorted(ts_sorted, boundaries_ms, side="right") - 1
            valid_mask = idx >= 0
            if np.any(valid_mask):
                valid_idx = idx[valid_mask]
                for name in target_names:
                    vals = parsed[name].to_numpy().astype(np.float64, copy=False)
                    aux_cols[name][valid_mask] = vals[valid_idx]

        _populate_aligned(
            self.fetch_open_interest_raw,
            (
                ("oi", ("open_interest", "oi")),
                ("oracle_px", ("oracle_price", "oracle", "oracle_px")),
                ("mark_px", ("mark_price", "mark", "mark_px")),
                ("mid_px", ("mid_price", "mid_px", "mid")),
                ("impact_bid", ("impact_bid_price", "impact_bid")),
                ("impact_ask", ("impact_ask_price", "impact_ask")),
            ),
            include_oi_spread=used_fast_1m,
            include_oi_one_side=True,
        )
        _populate_aligned(
            self.fetch_funding_raw,
            (
                ("premium", ("premium",)),
                ("funding", ("funding_rate", "funding")),
            ),
            pre_seed_ms=3_600_000,
        )

        if pos_req := [name for name in _POS_STREAMS if name in required_streams]:
            for name in pos_req:
                aux_cols[name] = np.full(n_minutes, np.nan, dtype=np.float64)
            pos_rows = self.fetch_positions_summary_history(
                symbol, start_aligned - 2 * _POS_MAX_STALE_MS, end_aligned
            )
            by_pos_ts: dict[int, dict[str, float]] = {}
            for row in pos_rows:
                tms = _row_ts_ms(row)
                if tms is None:
                    continue
                parsed_pos = parse_position_summary_scalars(row, max_stale_ms=None)
                if parsed_pos is not None:
                    by_pos_ts[tms] = parsed_pos
            if by_pos_ts:
                pos_ts_list = sorted(by_pos_ts)
                valid_pos, v_idx = _causal_ffill_indices(
                    pos_ts_list, boundaries_ms, _POS_MAX_STALE_MS
                )
                if np.any(valid_pos):
                    ordered_pos = [by_pos_ts[t] for t in pos_ts_list]
                    for name in pos_req:
                        col_vals = np.fromiter(
                            (item[name] for item in ordered_pos),
                            dtype=np.float64,
                            count=len(ordered_pos),
                        )
                        aux_cols[name][valid_pos] = col_vals[v_idx]

        if "liq_buy_usd" in required_streams or "liq_sell_usd" in required_streams:
            if used_fast_1m:
                liq_vol_rows = self.fetch_liquidation_volume_1m(
                    symbol, start_aligned, bucket_end_ms
                )
                liq_buy, liq_sell = _aggregate_nonneg_1m_buckets(
                    liq_vol_rows, start_aligned, n_minutes, _LIQ_BUY_KEYS, _LIQ_SELL_KEYS
                )
            else:
                liq_rows = self.fetch_liquidations_raw(symbol, start_aligned, bucket_end_ms)
                liq_buy, liq_sell = aggregate_liquidations_1m(liq_rows, start_aligned, n_minutes)
            aux_cols["liq_buy_usd"] = liq_buy
            aux_cols["liq_sell_usd"] = liq_sell

        if required_streams & _LIQ_24H_STREAMS:
            liq_1h_rows = self.fetch_liquidation_volume(
                symbol, start_aligned - _DAY_MS - _HOUR_MS, end_aligned, interval="1h"
            )
            liq_l24, liq_s24 = _compute_rolling_24h_liq_causal(boundaries_ms, liq_1h_rows)
            if "liq_long_24h_usd" in required_streams:
                aux_cols["liq_long_24h_usd"] = liq_l24
            if "liq_short_24h_usd" in required_streams:
                aux_cols["liq_short_24h_usd"] = liq_s24

        if required_streams & _MAJ_LIQ_15M_STREAMS:
            liq_15m_rows = self.fetch_liquidation_volume(
                symbol, start_aligned - _BAR_15M_MS, bucket_end_ms, interval="15m"
            )
            maj_l15, maj_s15 = _align_15m_liq_causal(liq_15m_rows, start_aligned, n_minutes)
            if "maj_liq_long_15m_usd" in required_streams:
                aux_cols["maj_liq_long_15m_usd"] = maj_l15
            if "maj_liq_short_15m_usd" in required_streams:
                aux_cols["maj_liq_short_15m_usd"] = maj_s15

        if flow_specs := [
            (name, keys) for name, keys in _ORDER_FLOW_KEY_MAP if name in required_streams
        ]:
            flow_rows = self.fetch_order_flow_1m(symbol, start_aligned, bucket_end_ms)
            bucketed = _aggregate_nonneg_1m_buckets(
                flow_rows,
                start_aligned,
                n_minutes,
                *(keys for _, keys in flow_specs),
            )
            for (name, _), arr in zip(flow_specs, bucketed, strict=True):
                aux_cols[name] = arr

        if "vwap_breadth_pct" in required_streams:
            aux_cols["vwap_breadth_pct"] = np.full(n_minutes, np.nan, dtype=np.float64)
            b_rows = (
                breadth_rows
                if breadth_rows is not None
                else self.fetch_vwap_breadth_history(
                    start_aligned - _BREADTH_MAX_STALE_MS, end_aligned, interval="15m"
                )
            )
            by_b_ts: dict[int, float] = {}
            for row in b_rows:
                tms = _row_ts_ms(row)
                val = parse_vwap_breadth_scalar(row, max_stale_ms=None)
                if tms is not None and val is not None:
                    by_b_ts[tms] = val
            if by_b_ts:
                b_ts_list = sorted(by_b_ts)
                valid_b, b_idx = _causal_ffill_indices(
                    b_ts_list, boundaries_ms, _BREADTH_MAX_STALE_MS
                )
                if np.any(valid_b):
                    b_vals = np.fromiter(
                        (by_b_ts[t] for t in b_ts_list), dtype=np.float64, count=len(b_ts_list)
                    )
                    aux_cols["vwap_breadth_pct"][valid_b] = b_vals[b_idx]

        want_fuel = bool(required_streams & _S2_FUEL_STREAMS)
        want_skew = bool(required_streams & _S3_SKEW_STREAMS)
        if want_fuel or want_skew:
            liq_snaps = (
                [
                    snap
                    for row in self.fetch_liquidation_levels_history(
                        symbol,
                        start_aligned - BOOK_MAX_STALE_MS,
                        end_aligned,
                        range_pct=6,
                        buckets=24,
                    )
                    if (snap := parse_liq_book_snapshot(row)) is not None
                ]
                if want_fuel
                else []
            )
            trig_snaps = [
                snap
                for row in self.fetch_trigger_levels_history(
                    symbol,
                    start_aligned - BOOK_MAX_STALE_MS,
                    end_aligned,
                    range_pct=6 if want_fuel else 2,
                    buckets=24 if want_fuel else 20,
                )
                if (snap := parse_trigger_book_snapshot(row)) is not None
            ]
            fuel_up, fuel_dn, trig_skew = align_books_causal(
                boundaries_ms,
                close,
                liq_snaps,
                trig_snaps,
                compute_fuel=want_fuel,
                compute_skew=want_skew,
            )
            if "s2_fuel_up_usd" in required_streams:
                aux_cols["s2_fuel_up_usd"] = fuel_up
            if "s2_fuel_dn_usd" in required_streams:
                aux_cols["s2_fuel_dn_usd"] = fuel_dn
            if "s3_trigger_skew_2pct" in required_streams:
                aux_cols["s3_trigger_skew_2pct"] = trig_skew

        ordered_cols: dict[str, np.ndarray] = {
            **base_cols,
            **{name: aux_cols[name] for name in _ALL_CANONICAL_AUX_ORDER if name in aux_cols},
        }
        return pl.DataFrame(ordered_cols).filter(
            pl.col("close").is_finite() & (pl.col("close") > 0.0)
        )


__all__ = [
    "OXARCHIVE_ALL_STREAMS",
    "OXARCHIVE_BASE_URL",
    "OXARCHIVE_EXTENDED_STREAMS",
    "OXARCHIVE_LIVE_POLL_STREAMS",
    "OXARCHIVE_LIVE_STREAMS",
    "OXARCHIVE_STREAMS",
    "OXARCHIVE_VERSION",
    "OxArchiveClient",
    "parse_oi_current_scalars",
    "parse_position_summary_scalars",
    "parse_vwap_breadth_scalar",
]
