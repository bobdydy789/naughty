"""Timothy Masters OHLCV log-return bar permutation (single-asset and multi-asset sync)."""

from collections.abc import Mapping
from dataclasses import replace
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
    shuf_gap = r_gap[perm_gap]
    shuf_close = r_close[perm_bar]
    shuf_high = r_high[perm_bar]
    shuf_low = r_low[perm_bar]

    new_log_c = anchor_log_c + np.cumsum(shuf_gap + shuf_close)
    new_log_o = new_log_c - shuf_close
    new_log_h = new_log_o + shuf_high
    new_log_l = new_log_o + shuf_low

    out_o = np.empty(n, dtype=np.float64)
    out_h = np.empty(n, dtype=np.float64)
    out_l = np.empty(n, dtype=np.float64)
    out_c = np.empty(n, dtype=np.float64)

    out_o[:first_perm] = series.open[:first_perm]
    out_h[:first_perm] = series.high[:first_perm]
    out_l[:first_perm] = series.low[:first_perm]
    out_c[:first_perm] = series.close[:first_perm]

    o_tail = np.exp(new_log_o, out=out_o[first_perm:])
    c_tail = np.exp(new_log_c, out=out_c[first_perm:])
    h_tail = np.exp(new_log_h, out=out_h[first_perm:])
    l_tail = np.exp(new_log_l, out=out_l[first_perm:])
    np.maximum(h_tail, np.maximum(o_tail, c_tail), out=h_tail)
    np.minimum(l_tail, np.minimum(o_tail, c_tail), out=l_tail)

    if permute_volume:
        out_v = np.empty(n, dtype=np.float64)
        out_v[:first_perm] = series.volume[:first_perm]
        out_v[first_perm:] = series.volume[first_perm:][perm_bar]
    else:
        out_v = series.volume.copy() if copy_unpermuted else series.volume

    if permute_aux and series.aux:
        out_aux: dict[str, np.ndarray] = {}
        for k, v in series.aux.items():
            arr = np.empty(n, dtype=v.dtype)
            arr[:first_perm] = v[:first_perm]
            arr[first_perm:] = v[first_perm:][perm_bar]
            out_aux[k] = arr
    elif copy_unpermuted:
        out_aux = {k: v.copy() for k, v in series.aux.items()}
    else:
        out_aux = series.aux

    return BarArraySeries(
        ts_event=series.ts_event.copy() if copy_unpermuted else series.ts_event,
        open=out_o,
        high=out_h,
        low=out_l,
        close=out_c,
        volume=out_v,
        aux=out_aux,
    )


def _permute_single_series_with_perms(
    series: BarArraySeries,
    *,
    first_perm: int,
    perm_gap: np.ndarray,
    perm_bar: np.ndarray,
    permute_volume: bool,
    permute_aux: bool,
) -> BarArraySeries:
    n = len(series)
    if n - first_perm < 2 or first_perm < 1 or first_perm >= n:
        return _copy_series_passthrough(series, copy_unpermuted=True)
    anchor_log_c, r_gap, r_close, r_high, r_low = _extract_log_returns(series, first_perm)
    return _reconstruct_permuted_series(
        series,
        first_perm=first_perm,
        anchor_log_c=anchor_log_c,
        r_gap=r_gap,
        r_close=r_close,
        r_high=r_high,
        r_low=r_low,
        perm_gap=perm_gap,
        perm_bar=perm_bar,
        permute_volume=permute_volume,
        permute_aux=permute_aux,
        copy_unpermuted=True,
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
    pos_by_sym: dict[str, np.ndarray] = {}
    n_perm_syms = len(perm_syms)

    if n_perm_syms <= 64:
        masks = np.zeros(u_len, dtype=np.uint64)
        for bit_idx, sym in enumerate(perm_syms):
            s = series_map[sym]
            pos = np.searchsorted(ts_union, s.ts_event[first_perm_by_sym[sym] :])
            pos_by_sym[sym] = pos
            masks[pos] |= np.uint64(1) << np.uint64(bit_idx)
        order = np.argsort(masks, kind="mergesort")
        sorted_keys = masks[order]
    else:
        present = np.zeros((u_len, n_perm_syms), dtype=np.bool_)
        for bit_idx, sym in enumerate(perm_syms):
            s = series_map[sym]
            pos = np.searchsorted(ts_union, s.ts_event[first_perm_by_sym[sym] :])
            pos_by_sym[sym] = pos
            present[pos, bit_idx] = True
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
    if not series_map:
        return {}

    first_perm_by_sym: dict[str, int] = {}
    perm_syms: list[str] = []
    perm_ts_parts: list[np.ndarray] = []
    for sym, s in series_map.items():
        _validate_ohlc_series(s, symbol=sym)
        n = len(s)
        if start_ts_ns is not None:
            fp = max(1, int(np.searchsorted(s.ts_event, start_ts_ns, side="left")))
        else:
            fp = 1 if start_index <= 0 else start_index
        first_perm_by_sym[sym] = fp
        if n - fp >= 2:
            perm_syms.append(sym)
            perm_ts_parts.append(s.ts_event[fp:])

    if not perm_ts_parts:
        return {
            sym: _copy_series_passthrough(s, copy_unpermuted=True) for sym, s in series_map.items()
        }

    # Fast path when every permutable symbol shares identical timestamp arrays.
    ref_ts = perm_ts_parts[0]
    all_aligned = all(
        ts.shape == ref_ts.shape and bool(np.array_equal(ts, ref_ts)) for ts in perm_ts_parts[1:]
    )

    if all_aligned:
        m = int(ref_ts.size)
        perm_gap = rng.permutation(m)
        perm_bar = rng.permutation(m)
        return {
            sym: _permute_single_series_with_perms(
                s,
                first_perm=first_perm_by_sym[sym],
                perm_gap=perm_gap,
                perm_bar=perm_bar,
                permute_volume=permute_volume,
                permute_aux=permute_aux,
            )
            for sym, s in series_map.items()
        }

    # Staggered-grid synchronized path: every timestamp with the same active symbol set moves
    # together, preserving exact contemporaneous correlation, OHLC brackets, and start/end prices.
    u_len, class_groups, pos_by_sym = _build_staggered_equivalence_classes(
        series_map, perm_syms, perm_ts_parts, first_perm_by_sym
    )
    u_perm_gap, u_perm_bar = _sample_staggered_union_perms(u_len, class_groups, rng)

    out: dict[str, BarArraySeries] = {}
    u_to_local = np.empty(u_len, dtype=np.intp)
    for sym, s in series_map.items():
        fp = first_perm_by_sym[sym]
        if len(s) - fp < 2:
            out[sym] = _copy_series_passthrough(s, copy_unpermuted=True)
            continue
        pos = pos_by_sym[sym]
        u_to_local[pos] = np.arange(pos.size, dtype=np.intp)
        sym_perm_gap = u_to_local[u_perm_gap[pos]]
        sym_perm_bar = u_to_local[u_perm_bar[pos]]
        out[sym] = _permute_single_series_with_perms(
            s,
            first_perm=fp,
            perm_gap=sym_perm_gap,
            perm_bar=sym_perm_bar,
            permute_volume=permute_volume,
            permute_aux=permute_aux,
        )
    return out


class _SeriesPermPlan:
    """Precomputed log-return decomposition for a single base-timeframe symbol."""

    __slots__ = (
        "anchor_log_c",
        "first_perm",
        "keep_tfs",
        "permutable",
        "r_close",
        "r_gap",
        "r_high",
        "r_low",
        "resample_tfs",
        "series",
    )

    def __init__(
        self,
        *,
        series: BarArraySeries,
        first_perm: int,
        permutable: bool,
        anchor_log_c: float,
        r_gap: np.ndarray,
        r_close: np.ndarray,
        r_high: np.ndarray,
        r_low: np.ndarray,
        resample_tfs: tuple[str, ...],
        keep_tfs: tuple[tuple[str, BarArraySeries], ...],
    ) -> None:
        self.series = series
        self.first_perm = first_perm
        self.permutable = permutable
        self.anchor_log_c = anchor_log_c
        self.r_gap = r_gap
        self.r_close = r_close
        self.r_high = r_high
        self.r_low = r_low
        self.resample_tfs = resample_tfs
        self.keep_tfs = keep_tfs


class _DatasetPermuter:
    """Precomputed multi-asset dataset permuter reused across an MCPT worker chunk.

    Caches OHLC validation, log-return decompositions, and staggered presence-mask equivalence
    classes once per chunk so repeated permutations skip ``np.unique``, ``searchsorted``,
    ``argsort``, and ``np.log`` completely while preserving exact RNG parity with
    :func:`_permute_prepared_dataset`.
    """

    __slots__ = (
        "_aligned_len",
        "_all_aligned",
        "_base_tf",
        "_class_groups",
        "_dataset",
        "_passthrough_syms",
        "_permute_aux",
        "_permute_volume",
        "_plans",
        "_pos_by_sym",
        "_u_len",
        "_u_to_local",
    )

    def __init__(
        self,
        dataset: _PreparedDataset,
        *,
        start_index: int = 0,
        start_ts_ns: int | None = None,
        permute_volume: bool = True,
        permute_aux: bool = False,
    ) -> None:
        self._dataset = dataset
        self._base_tf = dataset.timeframe
        self._permute_volume = permute_volume
        self._permute_aux = permute_aux

        base_tf = dataset.timeframe
        base_tf_ns = parse_timeframe_ns(base_tf)
        base_map: dict[str, BarArraySeries] = {}
        passthrough_syms: dict[str, dict[str, BarArraySeries]] = {}
        first_perm_by_sym: dict[str, int] = {}
        perm_syms: list[str] = []
        perm_ts_parts: list[np.ndarray] = []
        plans: dict[str, _SeriesPermPlan] = {}

        for sym, tf_map in dataset.bars_by_symbol_tf.items():
            if base_tf not in tf_map:
                passthrough_syms[sym] = dict(tf_map)
                continue
            s = tf_map[base_tf]
            _validate_ohlc_series(s, symbol=sym)
            base_map[sym] = s
            n = len(s)
            if start_ts_ns is not None:
                fp = max(1, int(np.searchsorted(s.ts_event, start_ts_ns, side="left")))
            else:
                fp = 1 if start_index <= 0 else start_index
            first_perm_by_sym[sym] = fp
            permutable = n - fp >= 2 and 1 <= fp < n

            other_tfs = sorted((tf for tf in tf_map if tf != base_tf), key=parse_timeframe_ns)
            resample_tfs = tuple(tf for tf in other_tfs if parse_timeframe_ns(tf) >= base_tf_ns)
            keep_tfs = tuple(
                (tf, tf_map[tf]) for tf in other_tfs if parse_timeframe_ns(tf) < base_tf_ns
            )

            if permutable:
                perm_syms.append(sym)
                perm_ts_parts.append(s.ts_event[fp:])
                anchor_log_c, r_gap, r_close, r_high, r_low = _extract_log_returns(s, fp)
            else:
                empty = np.empty(0, dtype=np.float64)
                anchor_log_c = 0.0
                r_gap = r_close = r_high = r_low = empty

            plans[sym] = _SeriesPermPlan(
                series=s,
                first_perm=fp,
                permutable=permutable,
                anchor_log_c=anchor_log_c,
                r_gap=r_gap,
                r_close=r_close,
                r_high=r_high,
                r_low=r_low,
                resample_tfs=resample_tfs,
                keep_tfs=keep_tfs,
            )

        self._plans = plans
        self._passthrough_syms = passthrough_syms

        if not perm_ts_parts:
            self._all_aligned = True
            self._aligned_len = 0
            self._u_len = 0
            self._class_groups: list[np.ndarray] = []
            self._pos_by_sym: dict[str, np.ndarray] = {}
            self._u_to_local = np.empty(0, dtype=np.intp)
            return

        ref_ts = perm_ts_parts[0]
        all_aligned = all(
            ts.shape == ref_ts.shape and bool(np.array_equal(ts, ref_ts))
            for ts in perm_ts_parts[1:]
        )
        self._all_aligned = all_aligned
        if all_aligned:
            self._aligned_len = int(ref_ts.size)
            self._u_len = 0
            self._class_groups = []
            self._pos_by_sym = {}
            self._u_to_local = np.empty(0, dtype=np.intp)
        else:
            self._aligned_len = 0
            u_len, class_groups, pos_by_sym = _build_staggered_equivalence_classes(
                base_map, perm_syms, perm_ts_parts, first_perm_by_sym
            )
            self._u_len = u_len
            self._class_groups = class_groups
            self._pos_by_sym = pos_by_sym
            self._u_to_local = np.empty(u_len, dtype=np.intp)

    def permute(self, rng: np.random.Generator) -> _PreparedDataset:
        base_tf = self._base_tf
        if self._all_aligned:
            if self._aligned_len >= 2:
                perm_gap = rng.permutation(self._aligned_len)
                perm_bar = rng.permutation(self._aligned_len)
            else:
                perm_gap = perm_bar = np.empty(0, dtype=np.intp)
            u_perm_gap = u_perm_bar = np.empty(0, dtype=np.intp)
        else:
            u_perm_gap, u_perm_bar = _sample_staggered_union_perms(
                self._u_len, self._class_groups, rng
            )
            perm_gap = perm_bar = np.empty(0, dtype=np.intp)

        new_bars: dict[str, dict[str, BarArraySeries]] = {}
        u_to_local = self._u_to_local
        for sym in self._dataset.bars_by_symbol_tf:
            if sym in self._passthrough_syms:
                new_bars[sym] = self._passthrough_syms[sym]
                continue
            plan = self._plans[sym]
            if not plan.permutable:
                p_base = plan.series
            else:
                if self._all_aligned:
                    sym_gap, sym_bar = perm_gap, perm_bar
                else:
                    pos = self._pos_by_sym[sym]
                    u_to_local[pos] = np.arange(pos.size, dtype=np.intp)
                    sym_gap = u_to_local[u_perm_gap[pos]]
                    sym_bar = u_to_local[u_perm_bar[pos]]
                p_base = _reconstruct_permuted_series(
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
                    copy_unpermuted=False,
                )

            sym_tfs: dict[str, BarArraySeries] = {base_tf: p_base}
            for tf in plan.resample_tfs:
                sym_tfs[tf] = resample_closed_bars(
                    p_base,
                    base_timeframe=base_tf,
                    target_timeframe=tf,
                )
            sym_tfs.update(plan.keep_tfs)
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
    base_tf = dataset.timeframe
    base_map: dict[str, BarArraySeries] = {
        sym: tf_map[base_tf]
        for sym, tf_map in dataset.bars_by_symbol_tf.items()
        if base_tf in tf_map
    }
    perm_base = _permute_series_map(
        base_map,
        rng=rng,
        start_index=start_index,
        start_ts_ns=start_ts_ns,
        permute_volume=permute_volume,
        permute_aux=permute_aux,
    )

    new_bars: dict[str, dict[str, BarArraySeries]] = {}
    base_tf_ns = parse_timeframe_ns(base_tf)
    for sym, tf_map in dataset.bars_by_symbol_tf.items():
        if sym not in perm_base:
            new_bars[sym] = dict(tf_map)
            continue
        p_base = perm_base[sym]
        sym_tfs: dict[str, BarArraySeries] = {base_tf: p_base}
        other_tfs = sorted(
            (tf for tf in tf_map if tf != base_tf),
            key=parse_timeframe_ns,
        )
        for tf in other_tfs:
            if parse_timeframe_ns(tf) >= base_tf_ns:
                sym_tfs[tf] = resample_closed_bars(
                    p_base,
                    base_timeframe=base_tf,
                    target_timeframe=tf,
                )
            else:
                sym_tfs[tf] = tf_map[tf]
        new_bars[sym] = sym_tfs

    return replace(dataset, bars_by_symbol_tf=new_bars)


def _df_to_bar_series(df: pl.DataFrame) -> tuple[BarArraySeries, dict[str, str]]:
    lower_map = {c.lower(): c for c in df.columns}
    required = ("open", "high", "low", "close", "volume")
    missing = [c for c in required if c not in lower_map]
    if missing:
        raise InvalidExprError(f"DataFrame missing required OHLCV column(s): {missing}.")
    ts_candidates = ("ts_event", "timestamp", "datetime", "date", "time")
    ts_name = next((lower_map[c] for c in ts_candidates if c in lower_map), None)
    if ts_name is not None:
        ts_col = df.get_column(ts_name)
        if ts_col.null_count() > 0:
            raise InvalidExprError(f"Timestamp column {ts_name!r} contains null values.")
        if isinstance(ts_col.dtype, pl.Datetime):
            dt_col = (
                ts_col.dt.convert_time_zone("UTC") if ts_col.dtype.time_zone is not None else ts_col
            )
            ts_arr = dt_col.dt.epoch("ns").to_numpy().astype(np.int64, copy=False)
        elif ts_col.dtype == pl.Date:
            ts_arr = (
                ts_col.cast(pl.Datetime("ns", "UTC"))
                .dt.epoch("ns")
                .to_numpy()
                .astype(np.int64, copy=False)
            )
        elif ts_col.dtype == pl.String:
            try:
                parsed = ts_col.str.to_datetime(time_unit="ns", time_zone="UTC")
            except (pl.exceptions.PolarsError, ValueError) as exc:
                raise InvalidExprError(
                    f"Could not parse string timestamp column {ts_name!r} as ISO UTC datetime."
                ) from exc
            ts_arr = parsed.dt.epoch("ns").to_numpy().astype(np.int64, copy=False)
        elif ts_col.dtype.is_numeric():
            ts_arr = ts_col.to_numpy().astype(np.int64, copy=False)
        else:
            raise InvalidExprError(
                f"Unsupported timestamp dtype {ts_col.dtype!r} for column {ts_name!r}."
            )
    else:
        ts_arr = np.arange(df.height, dtype=np.int64)

    ohlc_names = {k: lower_map[k] for k in required}
    reserved = set(ohlc_names.values()) | ({ts_name} if ts_name else set())
    aux: dict[str, np.ndarray] = {}
    for col in df.columns:
        if col in reserved:
            continue
        ser = df.get_column(col)
        if ser.dtype.is_numeric():
            aux[col] = ser.to_numpy().astype(np.float64, copy=False)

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
    updates: list[pl.Series] = [
        pl.Series(ohlc_names["open"], perm.open),
        pl.Series(ohlc_names["high"], perm.high),
        pl.Series(ohlc_names["low"], perm.low),
        pl.Series(ohlc_names["close"], perm.close),
        pl.Series(ohlc_names["volume"], perm.volume),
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

    if isinstance(bars, BarArraySeries):
        return _permute_series_map(
            {"_": bars},
            rng=rng,
            start_index=start_idx,
            permute_volume=permute_volume,
            permute_aux=permute_aux,
        )["_"]

    if isinstance(bars, pl.DataFrame):
        series, ohlc_names = _df_to_bar_series(bars)
        perm = _permute_series_map(
            {"_": series},
            rng=rng,
            start_index=start_idx,
            permute_volume=permute_volume,
            permute_aux=permute_aux,
        )["_"]
        return _apply_series_to_df(bars, perm, ohlc_names, permute_aux=permute_aux)

    if isinstance(bars, Mapping):
        if not bars:
            return {}
        vals = list(bars.values())
        if all(isinstance(v, BarArraySeries) for v in vals):
            return _permute_series_map(
                {sym: v for sym, v in bars.items() if isinstance(v, BarArraySeries)},
                rng=rng,
                start_index=start_idx,
                permute_volume=permute_volume,
                permute_aux=permute_aux,
            )
        if all(isinstance(v, pl.DataFrame) for v in vals):
            series_map: dict[str, BarArraySeries] = {}
            ohlc_maps: dict[str, dict[str, str]] = {}
            for sym, df in bars.items():
                assert isinstance(df, pl.DataFrame)
                s, names = _df_to_bar_series(df)
                series_map[sym] = s
                ohlc_maps[sym] = names
            perm_map = _permute_series_map(
                series_map,
                rng=rng,
                start_index=start_idx,
                permute_volume=permute_volume,
                permute_aux=permute_aux,
            )
            return {
                sym: _apply_series_to_df(df, perm_map[sym], ohlc_maps[sym], permute_aux=permute_aux)
                for sym, df in bars.items()
                if isinstance(df, pl.DataFrame)
            }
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
