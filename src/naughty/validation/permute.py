"""Timothy Masters OHLCV log-return bar permutation (single-asset and multi-asset sync)."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Final, overload

lazy import numpy as np
lazy import polars as pl

lazy from naughty.expr import InvalidExprError, parse_timeframe_ns
lazy from naughty.runner.data import (
    BarArraySeries,
    _PreparedDataset,
    resample_closed_bars,
)
lazy from naughty.validation.stats import SeedInput, _resolve_rng, _validate_int

type _NdArray = np.ndarray
type _BarSeries = BarArraySeries
type BarPermuteInput = (
    BarArraySeries | pl.DataFrame | Mapping[str, BarArraySeries] | Mapping[str, pl.DataFrame]
)
type BarPermuteOutput = (
    BarArraySeries | pl.DataFrame | dict[str, BarArraySeries] | dict[str, pl.DataFrame]
)

_PRICE_FLOOR: Final[float] = 1e-12


def _validate_ohlc_series(series: BarArraySeries, *, symbol: str | None = None) -> None:
    """Validate OHLC price arrays are strictly finite and > 0.0 before log transforms."""
    for col_name, arr in (
        ("open", series.open),
        ("high", series.high),
        ("low", series.low),
        ("close", series.close),
    ):
        if arr.size > 0 and not bool(np.all(np.isfinite(arr) & (arr > 0.0))):
            sym_ctx = f" for symbol {symbol!r}" if symbol and symbol != "_" else ""
            raise InvalidExprError(
                f"OHLC column {col_name!r}{sym_ctx} must contain strictly finite values > 0.0."
            )


def _extract_log_returns(
    series: BarArraySeries,
    first_perm: int,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    anchor = first_perm - 1
    log_c_full = np.log(np.maximum(series.close[anchor:], _PRICE_FLOOR))
    log_o = np.log(np.maximum(series.open[first_perm:], _PRICE_FLOOR))
    log_h = np.log(np.maximum(series.high[first_perm:], _PRICE_FLOOR))
    log_l = np.log(np.maximum(series.low[first_perm:], _PRICE_FLOOR))
    log_c = log_c_full[1:]
    prev_log_c = log_c_full[:-1]

    r_gap = log_o - prev_log_c
    r_close = log_c - log_o
    r_high = np.maximum(log_h - log_o, np.maximum(0.0, r_close))
    r_low = np.minimum(log_l - log_o, np.minimum(0.0, r_close))
    return float(log_c_full[0]), r_gap, r_close, r_high, r_low


def _copy_series_passthrough(
    series: BarArraySeries,
    *,
    copy_unpermuted: bool,
) -> BarArraySeries:
    if not copy_unpermuted:
        return series
    return BarArraySeries(
        ts_event=series.ts_event.copy(),
        open=series.open.copy(),
        high=series.high.copy(),
        low=series.low.copy(),
        close=series.close.copy(),
        volume=series.volume.copy(),
        aux={k: v.copy() for k, v in series.aux.items()},
    )


def _splice_perm(arr: np.ndarray, first_perm: int, perm: np.ndarray) -> np.ndarray:
    out = np.empty(arr.shape[0], dtype=arr.dtype)
    out[:first_perm] = arr[:first_perm]
    out[first_perm:] = arr[first_perm:][perm]
    return out


def _reconstruct_permuted_series(
    series: BarArraySeries,
    *,
    first_perm: int,
    anchor_log_c: float,
    r_gap: np.ndarray,
    r_close: np.ndarray,
    r_high: np.ndarray,
    r_low: np.ndarray,
    perm_gap: np.ndarray,
    perm_bar: np.ndarray,
    permute_volume: bool,
    permute_aux: bool,
    copy_unpermuted: bool = True,
) -> BarArraySeries:
    n = len(series)
    shuf_close = r_close[perm_bar]
    new_log_c = anchor_log_c + np.cumsum(r_gap[perm_gap] + shuf_close)
    new_log_o = new_log_c - shuf_close
    new_log_h = new_log_o + r_high[perm_bar]
    new_log_l = new_log_o + r_low[perm_bar]

    out_o, out_h, out_l, out_c = (np.empty(n, dtype=np.float64) for _ in range(4))
    out_o[:first_perm], out_h[:first_perm], out_l[:first_perm], out_c[:first_perm] = (
        series.open[:first_perm],
        series.high[:first_perm],
        series.low[:first_perm],
        series.close[:first_perm],
    )
    o_tail = np.exp(new_log_o, out=out_o[first_perm:])
    c_tail = np.exp(new_log_c, out=out_c[first_perm:])
    h_tail = np.exp(new_log_h, out=out_h[first_perm:])
    l_tail = np.exp(new_log_l, out=out_l[first_perm:])
    np.maximum(h_tail, np.maximum(o_tail, c_tail), out=h_tail)
    np.minimum(l_tail, np.minimum(o_tail, c_tail), out=l_tail)

    out_v = (
        _splice_perm(series.volume, first_perm, perm_bar)
        if permute_volume
        else (series.volume.copy() if copy_unpermuted else series.volume)
    )
    if permute_aux and series.aux:
        out_aux = {k: _splice_perm(v, first_perm, perm_bar) for k, v in series.aux.items()}
    else:
        out_aux = {k: v.copy() for k, v in series.aux.items()} if copy_unpermuted else series.aux

    return BarArraySeries(
        ts_event=series.ts_event.copy() if copy_unpermuted else series.ts_event,
        open=out_o,
        high=out_h,
        low=out_l,
        close=out_c,
        volume=out_v,
        aux=out_aux,
    )


def _build_staggered_equivalence_classes(
    series_map: Mapping[str, BarArraySeries],
    perm_syms: list[str],
    perm_ts_parts: list[np.ndarray],
    first_perm_by_sym: Mapping[str, int],
) -> tuple[int, list[np.ndarray], dict[str, np.ndarray]]:
    """Partition union timestamps into equivalence classes by active-symbol presence mask."""
    ts_union = np.unique(np.concatenate(perm_ts_parts))
    u_len = int(ts_union.size)
    n_perm_syms = len(perm_syms)
    pos_by_sym = {
        sym: np.searchsorted(ts_union, series_map[sym].ts_event[first_perm_by_sym[sym] :])
        for sym in perm_syms
    }

    if n_perm_syms <= 64:
        masks = np.zeros(u_len, dtype=np.uint64)
        for bit_idx, sym in enumerate(perm_syms):
            masks[pos_by_sym[sym]] |= np.uint64(1) << np.uint64(bit_idx)
        order = np.argsort(masks, kind="mergesort")
        sorted_keys = masks[order]
    else:
        present = np.zeros((u_len, n_perm_syms), dtype=np.bool_)
        for bit_idx, sym in enumerate(perm_syms):
            present[pos_by_sym[sym], bit_idx] = True
        packed = np.ascontiguousarray(np.packbits(present, axis=1))
        row_view = packed.view(np.dtype((np.void, packed.shape[1]))).ravel()
        order = np.argsort(row_view, kind="mergesort")
        sorted_keys = row_view[order]

    split_pts = np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1
    class_groups = [grp for grp in np.split(order, split_pts) if grp.size >= 2] if u_len > 0 else []
    return u_len, class_groups, pos_by_sym


def _sample_staggered_union_perms(
    u_len: int,
    class_groups: list[np.ndarray],
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    u_perm_gap = np.arange(u_len, dtype=np.intp)
    u_perm_bar = np.arange(u_len, dtype=np.intp)
    for cls_indices in class_groups:
        u_perm_gap[cls_indices] = rng.permutation(cls_indices)
        u_perm_bar[cls_indices] = rng.permutation(cls_indices)
    return u_perm_gap, u_perm_bar


@dataclass(frozen=True, slots=True)
class _SeriesPermPlan:
    """Precomputed log-return decomposition for a single base-timeframe symbol."""

    series: _BarSeries
    first_perm: int
    permutable: bool
    anchor_log_c: float
    r_gap: _NdArray
    r_close: _NdArray
    r_high: _NdArray
    r_low: _NdArray


class _BarMapPermuter:
    """Precomputed synchronized permuter over a mapping of base-timeframe ``BarArraySeries``."""

    __slots__ = (
        "_aligned_len",
        "_all_aligned",
        "_class_groups",
        "_copy_unpermuted",
        "_permute_aux",
        "_permute_volume",
        "_plans",
        "_pos_by_sym",
        "_u_len",
        "_u_to_local",
    )

    def __init__(
        self,
        series_map: Mapping[str, BarArraySeries],
        *,
        start_index: int = 0,
        start_ts_ns: int | None = None,
        permute_volume: bool = True,
        permute_aux: bool = False,
        copy_unpermuted: bool = True,
    ) -> None:
        self._permute_volume = permute_volume
        self._permute_aux = permute_aux
        self._copy_unpermuted = copy_unpermuted

        first_perm_by_sym: dict[str, int] = {}
        perm_syms: list[str] = []
        perm_ts_parts: list[np.ndarray] = []
        plans: dict[str, _SeriesPermPlan] = {}

        for sym, s in series_map.items():
            _validate_ohlc_series(s, symbol=sym)
            n = len(s)
            fp = (
                max(1, int(np.searchsorted(s.ts_event, start_ts_ns, side="left")))
                if start_ts_ns is not None
                else (1 if start_index <= 0 else start_index)
            )
            first_perm_by_sym[sym] = fp
            permutable = n - fp >= 2 and 1 <= fp < n
            if permutable:
                perm_syms.append(sym)
                perm_ts_parts.append(s.ts_event[fp:])
                anchor_log_c, r_gap, r_close, r_high, r_low = _extract_log_returns(s, fp)
            else:
                empty = np.empty(0, dtype=np.float64)
                anchor_log_c, r_gap, r_close, r_high, r_low = 0.0, empty, empty, empty, empty
            plans[sym] = _SeriesPermPlan(
                series=s,
                first_perm=fp,
                permutable=permutable,
                anchor_log_c=anchor_log_c,
                r_gap=r_gap,
                r_close=r_close,
                r_high=r_high,
                r_low=r_low,
            )

        self._plans = plans
        self._class_groups: list[np.ndarray] = []
        self._pos_by_sym: dict[str, np.ndarray] = {}
        self._u_len = 0
        self._aligned_len = 0
        self._u_to_local = np.empty(0, dtype=np.intp)

        if not perm_ts_parts:
            self._all_aligned = True
            return

        ref_ts = perm_ts_parts[0]
        self._all_aligned = all(
            ts.shape == ref_ts.shape and bool(np.array_equal(ts, ref_ts))
            for ts in perm_ts_parts[1:]
        )
        if self._all_aligned:
            self._aligned_len = int(ref_ts.size)
        else:
            u_len, class_groups, pos_by_sym = _build_staggered_equivalence_classes(
                series_map, perm_syms, perm_ts_parts, first_perm_by_sym
            )
            self._u_len = u_len
            self._class_groups = class_groups
            self._pos_by_sym = pos_by_sym
            self._u_to_local = np.empty(u_len, dtype=np.intp)

    def permute(self, rng: np.random.Generator) -> dict[str, BarArraySeries]:
        if not self._plans:
            return {}
        empty_i = np.empty(0, dtype=np.intp)
        if self._all_aligned:
            perm_gap, perm_bar = (
                (rng.permutation(self._aligned_len), rng.permutation(self._aligned_len))
                if self._aligned_len >= 2
                else (empty_i, empty_i)
            )
            u_perm_gap = u_perm_bar = empty_i
        else:
            u_perm_gap, u_perm_bar = _sample_staggered_union_perms(
                self._u_len, self._class_groups, rng
            )
            perm_gap = perm_bar = empty_i

        out: dict[str, BarArraySeries] = {}
        u_to_local = self._u_to_local
        for sym, plan in self._plans.items():
            if not plan.permutable:
                out[sym] = _copy_series_passthrough(
                    plan.series, copy_unpermuted=self._copy_unpermuted
                )
                continue
            if self._all_aligned:
                sym_gap, sym_bar = perm_gap, perm_bar
            else:
                pos = self._pos_by_sym[sym]
                u_to_local[pos] = np.arange(pos.size, dtype=np.intp)
                sym_gap = u_to_local[u_perm_gap[pos]]
                sym_bar = u_to_local[u_perm_bar[pos]]
            out[sym] = _reconstruct_permuted_series(
                plan.series,
                first_perm=plan.first_perm,
                anchor_log_c=plan.anchor_log_c,
                r_gap=plan.r_gap,
                r_close=plan.r_close,
                r_high=plan.r_high,
                r_low=plan.r_low,
                perm_gap=sym_gap,
                perm_bar=sym_bar,
                permute_volume=self._permute_volume,
                permute_aux=self._permute_aux,
                copy_unpermuted=self._copy_unpermuted,
            )
        return out


def _permute_series_map(
    series_map: Mapping[str, BarArraySeries],
    *,
    rng: np.random.Generator,
    start_index: int = 0,
    start_ts_ns: int | None = None,
    permute_volume: bool = True,
    permute_aux: bool = False,
) -> dict[str, BarArraySeries]:
    """Permute one or more ``BarArraySeries`` synchronously across shared timestamps."""
    return _BarMapPermuter(
        series_map,
        start_index=start_index,
        start_ts_ns=start_ts_ns,
        permute_volume=permute_volume,
        permute_aux=permute_aux,
        copy_unpermuted=True,
    ).permute(rng)


class _DatasetPermuter:
    """Precomputed multi-asset dataset permuter reused across an MCPT worker chunk.

    Caches OHLC validation, log-return decompositions, and staggered presence-mask equivalence
    classes once per chunk so repeated permutations skip ``np.unique``, ``searchsorted``,
    ``argsort``, and ``np.log`` completely while preserving exact RNG parity with
    :func:`_permute_prepared_dataset`.
    """

    __slots__ = ("_bar_permuter", "_base_tf", "_dataset", "_passthrough_syms", "_tf_plans")

    def __init__(
        self,
        dataset: _PreparedDataset,
        *,
        start_index: int = 0,
        start_ts_ns: int | None = None,
        permute_volume: bool = True,
        permute_aux: bool = False,
        copy_unpermuted: bool = False,
    ) -> None:
        self._dataset = dataset
        self._base_tf = dataset.timeframe
        base_tf = dataset.timeframe
        base_tf_ns = parse_timeframe_ns(base_tf)

        base_map: dict[str, BarArraySeries] = {}
        passthrough_syms: dict[str, dict[str, BarArraySeries]] = {}
        tf_plans: dict[str, tuple[tuple[str, ...], tuple[tuple[str, BarArraySeries], ...]]] = {}
        for sym, tf_map in dataset.bars_by_symbol_tf.items():
            if base_tf not in tf_map:
                passthrough_syms[sym] = dict(tf_map)
                continue
            base_map[sym] = tf_map[base_tf]
            other_tfs = sorted((tf for tf in tf_map if tf != base_tf), key=parse_timeframe_ns)
            tf_plans[sym] = (
                tuple(tf for tf in other_tfs if parse_timeframe_ns(tf) >= base_tf_ns),
                tuple((tf, tf_map[tf]) for tf in other_tfs if parse_timeframe_ns(tf) < base_tf_ns),
            )

        self._passthrough_syms = passthrough_syms
        self._tf_plans = tf_plans
        self._bar_permuter = _BarMapPermuter(
            base_map,
            start_index=start_index,
            start_ts_ns=start_ts_ns,
            permute_volume=permute_volume,
            permute_aux=permute_aux,
            copy_unpermuted=copy_unpermuted,
        )

    def permute(self, rng: np.random.Generator) -> _PreparedDataset:
        base_tf = self._base_tf
        perm_base = self._bar_permuter.permute(rng)
        new_bars: dict[str, dict[str, BarArraySeries]] = {}
        for sym in self._dataset.bars_by_symbol_tf:
            if sym in self._passthrough_syms:
                new_bars[sym] = self._passthrough_syms[sym]
                continue
            p_base = perm_base[sym]
            resample_tfs, keep_tfs = self._tf_plans[sym]
            sym_tfs: dict[str, BarArraySeries] = {base_tf: p_base}
            for tf in resample_tfs:
                sym_tfs[tf] = resample_closed_bars(
                    p_base, base_timeframe=base_tf, target_timeframe=tf
                )
            sym_tfs.update(keep_tfs)
            new_bars[sym] = sym_tfs
        return replace(self._dataset, bars_by_symbol_tf=new_bars)


def _permute_prepared_dataset(
    dataset: _PreparedDataset,
    *,
    rng: np.random.Generator,
    start_index: int = 0,
    start_ts_ns: int | None = None,
    permute_volume: bool = True,
    permute_aux: bool = False,
) -> _PreparedDataset:
    """Permute base-timeframe bars synchronously and re-resample any higher timeframes."""
    return _DatasetPermuter(
        dataset,
        start_index=start_index,
        start_ts_ns=start_ts_ns,
        permute_volume=permute_volume,
        permute_aux=permute_aux,
        copy_unpermuted=True,
    ).permute(rng)


def _df_to_bar_series(df: pl.DataFrame) -> tuple[BarArraySeries, dict[str, str]]:
    lower_map = {c.lower(): c for c in df.columns}
    required = ("open", "high", "low", "close", "volume")
    missing = [c for c in required if c not in lower_map]
    if missing:
        raise InvalidExprError(f"DataFrame missing required OHLCV column(s): {missing}.")
    ts_name = next(
        (
            lower_map[c]
            for c in ("ts_event", "timestamp", "datetime", "date", "time")
            if c in lower_map
        ),
        None,
    )
    if ts_name is not None:
        ts_col = df.get_column(ts_name)
        if ts_col.null_count() > 0:
            raise InvalidExprError(f"Timestamp column {ts_name!r} contains null values.")
        if isinstance(ts_col.dtype, pl.Datetime):
            dt_col: pl.Series | None = (
                ts_col.dt.convert_time_zone("UTC") if ts_col.dtype.time_zone is not None else ts_col
            )
        elif ts_col.dtype == pl.Date:
            dt_col = ts_col.cast(pl.Datetime("ns", "UTC"))
        elif ts_col.dtype == pl.String:
            try:
                dt_col = ts_col.str.to_datetime(time_unit="ns", time_zone="UTC")
            except (pl.exceptions.PolarsError, ValueError) as exc:
                raise InvalidExprError(
                    f"Could not parse string timestamp column {ts_name!r} as ISO UTC datetime."
                ) from exc
        elif ts_col.dtype.is_numeric():
            dt_col = None
        else:
            raise InvalidExprError(
                f"Unsupported timestamp dtype {ts_col.dtype!r} for column {ts_name!r}."
            )
        ts_arr = (
            dt_col.dt.epoch("ns").to_numpy() if dt_col is not None else ts_col.to_numpy()
        ).astype(np.int64, copy=False)
    else:
        ts_arr = np.arange(df.height, dtype=np.int64)

    ohlc_names = {k: lower_map[k] for k in required}
    reserved = set(ohlc_names.values()) | ({ts_name} if ts_name else set())
    aux = {
        col: ser.to_numpy().astype(np.float64, copy=False)
        for col in df.columns
        if col not in reserved and (ser := df.get_column(col)).dtype.is_numeric()
    }

    def _f64(col_key: str) -> np.ndarray:
        col = df.get_column(ohlc_names[col_key])
        try:
            arr = col.cast(pl.Float64).to_numpy()
        except (pl.exceptions.PolarsError, ValueError, TypeError) as exc:
            raise InvalidExprError(
                f"OHLCV column {ohlc_names[col_key]!r} must be numeric, got dtype {col.dtype!r}."
            ) from exc
        return np.ascontiguousarray(arr, dtype=np.float64)

    series = BarArraySeries(
        ts_event=np.ascontiguousarray(ts_arr, dtype=np.int64),
        open=_f64("open"),
        high=_f64("high"),
        low=_f64("low"),
        close=_f64("close"),
        volume=_f64("volume"),
        aux=aux,
    )
    return series, ohlc_names


def _apply_series_to_df(
    df: pl.DataFrame,
    perm: BarArraySeries,
    ohlc_names: Mapping[str, str],
    *,
    permute_aux: bool,
) -> pl.DataFrame:
    updates = [
        pl.Series(ohlc_names[k], getattr(perm, k))
        for k in ("open", "high", "low", "close", "volume")
    ]
    if permute_aux:
        updates.extend(pl.Series(col, vals) for col, vals in perm.aux.items())
    return df.with_columns(updates)


@overload
def permute_bars(
    bars: BarArraySeries,
    *,
    seed: SeedInput = None,
    start_index: int = 0,
    permute_volume: bool = True,
    permute_aux: bool = False,
) -> BarArraySeries: ...


@overload
def permute_bars(
    bars: pl.DataFrame,
    *,
    seed: SeedInput = None,
    start_index: int = 0,
    permute_volume: bool = True,
    permute_aux: bool = False,
) -> pl.DataFrame: ...


@overload
def permute_bars(
    bars: Mapping[str, BarArraySeries],
    *,
    seed: SeedInput = None,
    start_index: int = 0,
    permute_volume: bool = True,
    permute_aux: bool = False,
) -> dict[str, BarArraySeries]: ...


@overload
def permute_bars(
    bars: Mapping[str, pl.DataFrame],
    *,
    seed: SeedInput = None,
    start_index: int = 0,
    permute_volume: bool = True,
    permute_aux: bool = False,
) -> dict[str, pl.DataFrame]: ...


def permute_bars(
    bars: BarPermuteInput,
    *,
    seed: SeedInput = None,
    start_index: int = 0,
    permute_volume: bool = True,
    permute_aux: bool = False,
) -> BarPermuteOutput:
    """Permute OHLCV bars via Timothy Masters' log-return decomposition.

    Independently shuffles inter-bar gaps (``open[i] / close[i-1]``) and intra-bar shapes
    (``high/open, low/open, close/open``), preserving start/end prices, valid OHLC ordering,
    return distributions, and contemporaneous cross-asset correlation when given a mapping.

    Note: ``start_index=0`` and ``start_index=1`` both freeze bar 0 as the price anchor and
    begin permuting from index ``1`` (first return bar); ``start_index=k`` (for ``k >= 1``)
    keeps bars ``[:k]`` identical and permutes ``[k:]`` anchored at ``k - 1``.
    """
    start_idx = _validate_int(start_index, "start_index", minimum=0)
    rng = _resolve_rng(seed)

    def _perm_series(series_map: Mapping[str, BarArraySeries]) -> dict[str, BarArraySeries]:
        return _permute_series_map(
            series_map,
            rng=rng,
            start_index=start_idx,
            permute_volume=permute_volume,
            permute_aux=permute_aux,
        )

    def _perm_dfs(df_map: Mapping[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
        parsed = {sym: _df_to_bar_series(df) for sym, df in df_map.items()}
        perm_map = _perm_series({sym: s for sym, (s, _) in parsed.items()})
        return {
            sym: _apply_series_to_df(df, perm_map[sym], parsed[sym][1], permute_aux=permute_aux)
            for sym, df in df_map.items()
        }

    if isinstance(bars, BarArraySeries):
        return _perm_series({"_": bars})["_"]
    if isinstance(bars, pl.DataFrame):
        return _perm_dfs({"_": bars})["_"]
    if isinstance(bars, Mapping):
        if not bars:
            return {}
        vals = list(bars.values())
        if all(isinstance(v, BarArraySeries) for v in vals):
            return _perm_series(
                {sym: v for sym, v in bars.items() if isinstance(v, BarArraySeries)}
            )
        if all(isinstance(v, pl.DataFrame) for v in vals):
            return _perm_dfs({sym: v for sym, v in bars.items() if isinstance(v, pl.DataFrame)})
        val_types = sorted({type(v).__name__ for v in vals})
        raise InvalidExprError(
            "permute_bars() mapping values must all be BarArraySeries or all be Polars DataFrames, "
            f"got mixed/unsupported types: {val_types}."
        )

    raise InvalidExprError(
        "permute_bars() expects a BarArraySeries, Polars DataFrame, or mapping of either, "
        f"got {type(bars).__name__!r}."
    )


__all__ = ["permute_bars"]
