"""Public technical-analysis builder functions and ``Expr`` method registration."""

from __future__ import annotations

import math
from typing import Any, overload

from naughty.expr import (
    Expr,
    InvalidExprError,
    close,
    high,
    low,
    register_ta_methods,
    volume,
)
from naughty.expr.ast import require_float_expr
from naughty.expr.validation import require_ddof
from naughty.ta.nodes import (
    AdxExpr,
    AtrExpr,
    AtrMethodLiteral,
    BBandsMaLiteral,
    BBandsNode,
    BBandsOutput,
    DemaExpr,
    DonchianNode,
    DonchianOutput,
    EmaExpr,
    EwmaExpr,
    HmaExpr,
    KamaExpr,
    KeltnerNode,
    KeltnerOutput,
    MacdNode,
    MacdOutput,
    RetExpr,
    RetVolExpr,
    RmaExpr,
    RollingBetaExpr,
    RollingOp,
    RollingStatExpr,
    RsiExpr,
    SmaExpr,
    StochNode,
    StochOutput,
    WmaExpr,
    _bind_if_single_symbol,
    _coerce_float_expr,
    _project_outputs,
    _require_param_int_ge,
    _require_param_pos_float,
)

_UNSET: Any = object()


def _resolve_source_and_int(
    source_or_param: Expr[float] | int,
    param: int | None,
    *,
    min_val: int,
    param_name: str,
    op_name: str,
    default_param: int | None = None,
) -> tuple[Expr[float], int]:
    if isinstance(source_or_param, Expr):
        src = require_float_expr(source_or_param, op_name)
        resolved = default_param if param is None else param
        if resolved is None:
            raise InvalidExprError(
                f"{op_name}() missing required integer parameter {param_name!r}."
            )
        checked = _require_param_int_ge(resolved, min_val, param_name, op_name)
        return src, checked
    if isinstance(source_or_param, bool) or not isinstance(source_or_param, int):
        raise InvalidExprError(
            f"{op_name}() expected Expr[float] or int {param_name}, got {source_or_param!r}."
        )
    if param is not None:
        raise InvalidExprError(
            f"{op_name}() received integer as first argument ({source_or_param!r}) and "
            f"an extra {param_name}={param!r}; pass either {op_name}({source_or_param}) "
            f"or {op_name}(source, {param})."
        )
    checked = _require_param_int_ge(source_or_param, min_val, param_name, op_name)
    return close, checked


def _resolve_source_and_params(
    op_name: str,
    first: object,
    pos_rest: tuple[object, ...],
    kw_source: Expr[float] | None,
    kw_params: tuple[tuple[str, object, object], ...],
) -> tuple[Expr[float], tuple[object, ...]]:
    """Resolve optional leading ``Expr`` source plus positional/keyword scalar parameters."""
    if first is _UNSET:
        src = close if kw_source is None else require_float_expr(kw_source, op_name)
        pos_vals: tuple[object, ...] = pos_rest
    elif isinstance(first, Expr):
        if kw_source is not None and kw_source is not first:
            raise InvalidExprError(f"{op_name}() received both positional and keyword 'source'.")
        src = require_float_expr(first, op_name)
        pos_vals = pos_rest
    elif not isinstance(first, bool) and isinstance(first, int):
        if kw_source is not None:
            raise InvalidExprError(
                f"{op_name}() cannot combine positional {kw_params[0][0]} with keyword 'source'."
            )
        if pos_rest and pos_rest[-1] is not None:
            names = ", ".join(p[0] for p in kw_params)
            raise InvalidExprError(
                f"{op_name}() takes at most {len(kw_params)} positional arguments ({names}) "
                "when source is omitted."
            )
        src = close
        pos_vals = (first, *pos_rest[:-1])
    else:
        raise InvalidExprError(
            f"{op_name}() first argument must be Expr[float] or int {kw_params[0][0]}, "
            f"got {first!r}."
        )
    resolved: list[object] = []
    for pos_v, (p_name, kw_v, default_v) in zip(pos_vals, kw_params, strict=True):
        if pos_v is not None and kw_v is not None:
            raise InvalidExprError(
                f"{op_name}() received {p_name!r} both positionally and by keyword."
            )
        resolved.append(kw_v if kw_v is not None else (default_v if pos_v is None else pos_v))
    return src, tuple(resolved)


@overload
def sma(period: int, /) -> SmaExpr: ...
@overload
def sma(source: Expr[float] = ..., *, period: int) -> SmaExpr: ...
@overload
def sma(source: Expr[float], period: int) -> SmaExpr: ...
def sma(
    source: Expr[float] | int = close,
    period: int | None = None,
) -> SmaExpr:
    """Simple Moving Average over ``period`` bars (defaults ``source=close``)."""
    src, p = _resolve_source_and_int(source, period, min_val=1, param_name="period", op_name="sma")
    return SmaExpr(source=src, period=p)


@overload
def ema(period: int, /) -> EmaExpr: ...
@overload
def ema(source: Expr[float] = ..., *, period: int) -> EmaExpr: ...
@overload
def ema(source: Expr[float], period: int) -> EmaExpr: ...
def ema(
    source: Expr[float] | int = close,
    period: int | None = None,
) -> EmaExpr:
    """Exponential Moving Average over ``period`` bars (defaults ``source=close``)."""
    src, p = _resolve_source_and_int(source, period, min_val=1, param_name="period", op_name="ema")
    return EmaExpr(source=src, period=p)


def ewma(
    source: Expr[float] = close,
    *,
    alpha: float | None = None,
    span: float | None = None,
    halflife: float | None = None,
    com: float | None = None,
    min_periods: int = 1,
) -> EwmaExpr:
    """Exact exponentially weighted moving average parameterized by alpha/span/halflife/com."""
    src = require_float_expr(source, "ewma")
    supplied = [
        name
        for name, val in (
            ("alpha", alpha),
            ("span", span),
            ("halflife", halflife),
            ("com", com),
        )
        if val is not None
    ]
    if len(supplied) != 1:
        raise InvalidExprError(
            "ewma() requires exactly one of alpha=, span=, halflife=, or com=; "
            f"got {supplied or 'none'}."
        )
    if alpha is not None:
        a = _require_param_pos_float(alpha, "alpha", "ewma")
        if a > 1.0:
            raise InvalidExprError(f"ewma(alpha=...) must be in (0.0, 1.0], got {a}.")
    elif span is not None:
        s = _require_param_pos_float(span, "span", "ewma")
        if s < 1.0:
            raise InvalidExprError(f"ewma(span=...) must be >= 1.0, got {s}.")
        a = 2.0 / (s + 1.0)
    elif halflife is not None:
        h = _require_param_pos_float(halflife, "halflife", "ewma")
        a = 1.0 - math.exp(-math.log(2.0) / h)
    elif com is not None:
        if (
            isinstance(com, bool)
            or not isinstance(com, int | float)
            or not math.isfinite(float(com))
            or float(com) < 0.0
        ):
            raise InvalidExprError(f"ewma(com=...) must be finite and >= 0.0, got {com!r}.")
        a = 1.0 / (1.0 + float(com))
    else:
        raise InvalidExprError("ewma() requires exactly one of alpha=, span=, halflife=, or com=.")
    mp = _require_param_int_ge(min_periods, 1, "min_periods", "ewma")
    return EwmaExpr(source=src, alpha=a, min_periods=mp)


@overload
def rma(period: int, /) -> RmaExpr: ...
@overload
def rma(source: Expr[float] = ..., *, period: int) -> RmaExpr: ...
@overload
def rma(source: Expr[float], period: int) -> RmaExpr: ...
def rma(source: Expr[float] | int = close, period: int | None = None) -> RmaExpr:
    """Wilder's Moving Average (RMA, ``alpha=1/period``) backed by Rust ``WilderMovingAverage``."""
    src, p = _resolve_source_and_int(source, period, min_val=1, param_name="period", op_name="rma")
    return RmaExpr(source=src, period=p)


@overload
def wma(period: int, /) -> WmaExpr: ...
@overload
def wma(source: Expr[float] = ..., *, period: int) -> WmaExpr: ...
@overload
def wma(source: Expr[float], period: int) -> WmaExpr: ...
def wma(source: Expr[float] | int = close, period: int | None = None) -> WmaExpr:
    """Linearly Weighted Moving Average backed by Rust ``WeightedMovingAverage``."""
    src, p = _resolve_source_and_int(source, period, min_val=1, param_name="period", op_name="wma")
    return WmaExpr(source=src, period=p)


@overload
def dema(period: int, /) -> DemaExpr: ...
@overload
def dema(source: Expr[float] = ..., *, period: int) -> DemaExpr: ...
@overload
def dema(source: Expr[float], period: int) -> DemaExpr: ...
def dema(source: Expr[float] | int = close, period: int | None = None) -> DemaExpr:
    """Double Exponential Moving Average backed by Rust ``DoubleExponentialMovingAverage``."""
    src, p = _resolve_source_and_int(source, period, min_val=1, param_name="period", op_name="dema")
    return DemaExpr(source=src, period=p)


@overload
def hma(period: int, /) -> HmaExpr: ...
@overload
def hma(source: Expr[float] = ..., *, period: int) -> HmaExpr: ...
@overload
def hma(source: Expr[float], period: int) -> HmaExpr: ...
def hma(source: Expr[float] | int = close, period: int | None = None) -> HmaExpr:
    """Hull Moving Average backed by Rust ``HullMovingAverage``."""
    src, p = _resolve_source_and_int(source, period, min_val=2, param_name="period", op_name="hma")
    return HmaExpr(source=src, period=p)


def kama(
    source: Expr[float] = close,
    period: int = 10,
    fast_period: int = 2,
    slow_period: int = 30,
) -> KamaExpr:
    """Kaufman Adaptive Moving Average backed by Rust ``AdaptiveMovingAverage``."""
    src = require_float_expr(source, "kama")
    return KamaExpr(source=src, period=period, fast_period=fast_period, slow_period=slow_period)


@overload
def vwma(period: int, /) -> Expr[float]: ...
@overload
def vwma(source: Expr[float] = ..., *, period: int) -> Expr[float]: ...
@overload
def vwma(source: Expr[float], period: int) -> Expr[float]: ...
def vwma(source: Expr[float] | int = close, period: int | None = None) -> Expr[float]:
    """Volume-weighted moving average ``sum(price * volume, n) / sum(volume, n)``."""
    src, p = _resolve_source_and_int(source, period, min_val=1, param_name="period", op_name="vwma")
    vol_expr = _bind_if_single_symbol(volume, src)
    return sum_(src * vol_expr, p) / sum_(vol_expr, p)


@overload
def rsi(period: int = 14, /) -> RsiExpr: ...
@overload
def rsi(source: Expr[float] = ..., *, period: int = 14) -> RsiExpr: ...
@overload
def rsi(source: Expr[float], period: int) -> RsiExpr: ...
def rsi(
    source: Expr[float] | int = close,
    period: int | None = None,
) -> RsiExpr:
    """Relative Strength Index (0..100 scale) over ``period`` bars (defaults ``source=close``)."""
    src, p = _resolve_source_and_int(
        source, period, min_val=1, param_name="period", op_name="rsi", default_param=14
    )
    return RsiExpr(source=src, period=p)


def atr(period: int = 14, *, method: AtrMethodLiteral = "wilder") -> AtrExpr:
    """Average True Range over ``period`` bars on enclosing ``(high, low, close)``."""
    return AtrExpr(high=high, low=low, close=close, period=period, method=method)


def sma_atr(period: int = 14) -> AtrExpr:
    """Simple-moving-average True Range over ``period`` bars on enclosing ``(high, low, close)``."""
    return AtrExpr(high=high, low=low, close=close, period=period, method="sma")


def adx(period: int = 14) -> AdxExpr:
    """Wilder Average Directional Index over ``period`` bars on enclosing ``(high, low, close)``."""
    return AdxExpr(high=high, low=low, close=close, period=period)


@overload
def bbands(
    period: int = 20, k: float = 2.0, /, *, ddof: int = 1, ma: BBandsMaLiteral = "sma"
) -> BBandsOutput: ...
@overload
def bbands(
    period: int, /, *, k: float = 2.0, ddof: int = 1, ma: BBandsMaLiteral = "sma"
) -> BBandsOutput: ...
@overload
def bbands(
    source: Expr[float],
    period: int = 20,
    k: float = 2.0,
    /,
    *,
    ddof: int = 1,
    ma: BBandsMaLiteral = "sma",
) -> BBandsOutput: ...
@overload
def bbands(
    source: Expr[float],
    period: int,
    /,
    *,
    k: float = 2.0,
    ddof: int = 1,
    ma: BBandsMaLiteral = "sma",
) -> BBandsOutput: ...
@overload
def bbands(
    source: Expr[float],
    /,
    *,
    period: int = 20,
    k: float = 2.0,
    ddof: int = 1,
    ma: BBandsMaLiteral = "sma",
) -> BBandsOutput: ...
@overload
def bbands(
    *,
    source: Expr[float] = ...,
    period: int = 20,
    k: float = 2.0,
    ddof: int = 1,
    ma: BBandsMaLiteral = "sma",
) -> BBandsOutput: ...
def bbands(
    source_or_period: Expr[float] | int = _UNSET,
    period_or_k: int | float | None = None,
    k_arg: float | None = None,
    /,
    *,
    source: Expr[float] | None = None,
    period: int | None = None,
    k: float | None = None,
    ddof: int = 1,
    ma: BBandsMaLiteral = "sma",
) -> BBandsOutput:
    """Bollinger Bands ``(upper, mid, lower, width)`` backed by a single ``BBandsNode``."""
    src, (raw_period, raw_k) = _resolve_source_and_params(
        "bbands",
        source_or_period,
        (period_or_k, k_arg),
        source,
        (("period", period, 20), ("k", k, 2.0)),
    )
    p = _require_param_int_ge(raw_period, 1, "period", "bbands")
    mult = _require_param_pos_float(raw_k, "k", "bbands")
    checked_ddof = require_ddof(ddof, "bbands")
    return _project_outputs(
        BBandsOutput, BBandsNode(source=src, period=p, k=mult, ddof=checked_ddof, ma=ma)
    )


def keltner(period: int = 20, mult: float = 2.0, atr_period: int | None = None) -> KeltnerOutput:
    """Keltner Channel ``(middle, upper, lower)`` backed by Rust ``KeltnerChannel`` / EMA+ATR."""
    p = _require_param_int_ge(period, 1, "period", "keltner")
    m = _require_param_pos_float(mult, "mult", "keltner")
    if atr_period is None or atr_period == p:
        return _project_outputs(
            KeltnerOutput, KeltnerNode(high=high, low=low, close=close, period=p, mult=m)
        )
    ap = _require_param_int_ge(atr_period, 1, "atr_period", "keltner")
    mid = EmaExpr(source=close, period=p)
    band = AtrExpr(high=high, low=low, close=close, period=ap, method="wilder") * m
    return KeltnerOutput(middle=mid, upper=mid + band, lower=mid - band)


def donchian(period: int = 20) -> DonchianOutput:
    """Donchian Channel ``(middle, upper, lower)`` backed by Rust ``DonchianChannel``."""
    p = _require_param_int_ge(period, 1, "period", "donchian")
    return _project_outputs(DonchianOutput, DonchianNode(high=high, low=low, period=p))


@overload
def macd(fast: int = 12, slow: int = 26, signal: int = 9, /) -> MacdOutput: ...
@overload
def macd(
    source: Expr[float],
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
    /,
) -> MacdOutput: ...
@overload
def macd(
    source: Expr[float],
    /,
    *,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> MacdOutput: ...
@overload
def macd(
    *,
    source: Expr[float] = ...,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> MacdOutput: ...
def macd(
    source_or_fast: Expr[float] | int = _UNSET,
    fast_or_slow: int | None = None,
    slow_or_signal: int | None = None,
    signal_arg: int | None = None,
    /,
    *,
    source: Expr[float] | None = None,
    fast: int | None = None,
    slow: int | None = None,
    signal: int | None = None,
) -> MacdOutput:
    """MACD ``(line, signal, hist)`` backed by a single ``MacdNode``."""
    src, (f_val, s_val, sig_val) = _resolve_source_and_params(
        "macd",
        source_or_fast,
        (fast_or_slow, slow_or_signal, signal_arg),
        source,
        (("fast", fast, 12), ("slow", slow, 26), ("signal", signal, 9)),
    )
    f_int = _require_param_int_ge(f_val, 1, "fast", "macd")
    s_int = _require_param_int_ge(s_val, 2, "slow", "macd")
    sig_int = _require_param_int_ge(sig_val, 1, "signal", "macd")
    return _project_outputs(
        MacdOutput, MacdNode(source=src, fast=f_int, slow=s_int, signal=sig_int)
    )


def stoch(period_k: int = 14, period_d: int = 3) -> StochOutput:
    """Stochastic Oscillator ``(k, d)`` on enclosing ``(high, low, close)``."""
    return _project_outputs(
        StochOutput,
        StochNode(high=high, low=low, close=close, period_k=period_k, period_d=period_d),
    )


@overload
def ret(n: int = 1, /, *, log: bool = False) -> RetExpr: ...
@overload
def ret(source: Expr[float] = ..., *, n: int = 1, log: bool = False) -> RetExpr: ...
@overload
def ret(source: Expr[float], n: int = 1, *, log: bool = False) -> RetExpr: ...
def ret(
    source: Expr[float] | int = close,
    n: int | None = None,
    *,
    log: bool = False,
) -> RetExpr:
    """Causal ``n``-bar simple or log return (defaults ``source=close``, ``n=1``)."""
    src, steps = _resolve_source_and_int(
        source, n, min_val=1, param_name="n", op_name="ret", default_param=1
    )
    return RetExpr(source=src, n=steps, log=log)


@overload
def ret_vol(n: int, /, *, log: bool = False) -> RetVolExpr: ...
@overload
def ret_vol(source: Expr[float] = ..., *, n: int, log: bool = False) -> RetVolExpr: ...
@overload
def ret_vol(source: Expr[float], n: int, *, log: bool = False) -> RetVolExpr: ...
def ret_vol(
    source: Expr[float] | int = close,
    n: int | None = None,
    *,
    log: bool = False,
) -> RetVolExpr:
    """Rolling per-bar sample std (``ddof=1``) of 1-bar returns over ``n >= 2`` bars."""
    src, steps = _resolve_source_and_int(source, n, min_val=2, param_name="n", op_name="ret_vol")
    return RetVolExpr(source=src, n=steps, log=log)


@overload
def std(n: int, /, *, ddof: int = 1) -> RollingStatExpr: ...
@overload
def std(source: Expr[float] = ..., *, n: int, ddof: int = 1) -> RollingStatExpr: ...
@overload
def std(source: Expr[float], n: int, *, ddof: int = 1) -> RollingStatExpr: ...
def std(
    source: Expr[float] | int = close,
    n: int | None = None,
    *,
    ddof: int = 1,
) -> RollingStatExpr:
    """Rolling standard deviation over ``n`` bars (``ddof=1`` sample or ``ddof=0`` population)."""
    checked_ddof = require_ddof(ddof, "std")
    min_w = 2 if checked_ddof == 1 else 1
    src, win = _resolve_source_and_int(source, n, min_val=min_w, param_name="n", op_name="std")
    return RollingStatExpr(source=src, op=RollingOp.STD, window=win, ddof=checked_ddof)


@overload
def median(n: int, /) -> RollingStatExpr: ...
@overload
def median(source: Expr[float] = ..., *, n: int) -> RollingStatExpr: ...
@overload
def median(source: Expr[float], n: int) -> RollingStatExpr: ...
def median(
    source: Expr[float] | int = close,
    n: int | None = None,
) -> RollingStatExpr:
    """Rolling median over ``n >= 1`` bars (defaults ``source=close``)."""
    src, win = _resolve_source_and_int(source, n, min_val=1, param_name="n", op_name="median")
    return RollingStatExpr(source=src, op=RollingOp.MEDIAN, window=win)


@overload
def sum_(n: int, /) -> RollingStatExpr: ...
@overload
def sum_(source: Expr[float] = ..., *, n: int) -> RollingStatExpr: ...
@overload
def sum_(source: Expr[float], n: int) -> RollingStatExpr: ...
def sum_(
    source: Expr[float] | int = close,
    n: int | None = None,
) -> RollingStatExpr:
    """Rolling sum over ``n >= 1`` bars (defaults ``source=close``)."""
    src, win = _resolve_source_and_int(source, n, min_val=1, param_name="n", op_name="sum_")
    return RollingStatExpr(source=src, op=RollingOp.SUM, window=win)


@overload
def zscore(n: int, /) -> RollingStatExpr: ...
@overload
def zscore(source: Expr[float] = ..., *, n: int) -> RollingStatExpr: ...
@overload
def zscore(source: Expr[float], n: int) -> RollingStatExpr: ...
def zscore(
    source: Expr[float] | int = close,
    n: int | None = None,
) -> RollingStatExpr:
    """Rolling time-series z-score ``(x - sma(n)) / std(n)`` over ``n >= 2`` bars."""
    src, win = _resolve_source_and_int(source, n, min_val=2, param_name="n", op_name="zscore")
    return RollingStatExpr(source=src, op=RollingOp.ZSCORE, window=win)


@overload
def rolling_min(n: int, /) -> RollingStatExpr: ...
@overload
def rolling_min(source: Expr[float] = ..., *, n: int) -> RollingStatExpr: ...
@overload
def rolling_min(source: Expr[float], n: int) -> RollingStatExpr: ...
def rolling_min(
    source: Expr[float] | int = close,
    n: int | None = None,
) -> RollingStatExpr:
    """Rolling minimum over ``n >= 1`` bars (defaults ``source=close``)."""
    src, win = _resolve_source_and_int(source, n, min_val=1, param_name="n", op_name="rolling_min")
    return RollingStatExpr(source=src, op=RollingOp.MIN, window=win)


@overload
def rolling_max(n: int, /) -> RollingStatExpr: ...
@overload
def rolling_max(source: Expr[float] = ..., *, n: int) -> RollingStatExpr: ...
@overload
def rolling_max(source: Expr[float], n: int) -> RollingStatExpr: ...
def rolling_max(
    source: Expr[float] | int = close,
    n: int | None = None,
) -> RollingStatExpr:
    """Rolling maximum over ``n >= 1`` bars (defaults ``source=close``)."""
    src, win = _resolve_source_and_int(source, n, min_val=1, param_name="n", op_name="rolling_max")
    return RollingStatExpr(source=src, op=RollingOp.MAX, window=win)


lowest = rolling_min
highest = rolling_max


def rolling_beta(
    y: Expr[float],
    x: Expr[float] | float | int,
    window: int,
) -> RollingBetaExpr:
    """Rolling OLS slope ``Cov_n(y, x) / Var_n(x)`` over ``window >= 2`` bars."""
    y_expr = require_float_expr(y, "rolling_beta")
    x_expr = _coerce_float_expr(x, "rolling_beta")
    win = _require_param_int_ge(window, 2, "window", "rolling_beta")
    return RollingBetaExpr(y=y_expr, x=x_expr, window=win)


def compute_bbands_width(upper: float, mid: float, lower: float) -> float:
    """Compute normalized decimal Bollinger BandWidth ``(upper - lower) / mid``."""
    if not (math.isfinite(upper) and math.isfinite(mid) and math.isfinite(lower)) or mid == 0.0:
        return math.nan
    return (upper - lower) / mid


register_ta_methods(
    {
        "sma": SmaExpr,
        "ema": EmaExpr,
        "ewma": ewma,
        "rma": RmaExpr,
        "wma": WmaExpr,
        "dema": DemaExpr,
        "hma": HmaExpr,
        "kama": KamaExpr,
        "vwma": vwma,
        "rsi": rsi,
        "ret": ret,
        "ret_vol": ret_vol,
        "std": std,
        "median": median,
        "sum": sum_,
        "zscore": zscore,
        "min": rolling_min,
        "max": rolling_max,
        "rolling_beta": rolling_beta,
        "bbands": bbands,
        "macd": macd,
    }
)

__all__ = [
    "adx",
    "atr",
    "bbands",
    "compute_bbands_width",
    "dema",
    "donchian",
    "ema",
    "ewma",
    "highest",
    "hma",
    "kama",
    "keltner",
    "lowest",
    "macd",
    "median",
    "ret",
    "ret_vol",
    "rma",
    "rolling_beta",
    "rolling_max",
    "rolling_min",
    "rsi",
    "sma",
    "sma_atr",
    "std",
    "stoch",
    "sum_",
    "vwma",
    "wma",
    "zscore",
]
