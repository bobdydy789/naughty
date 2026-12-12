"""Zero-Lag MA (AlgoAlpha) + T3 Velocity [Loxx] - replication of the post.

Post rules: (1) confirm T3 Velocity is "green", (2) go long on a "green
signal" from the Zero-Lag MA, (3) take profit at 2-3x the stop distance.

ZERO-LAG (Pine defaults length=70, mult=1.2, verbatim):
  lag = floor((length-1)/2) = 34
  zlema = EMA(close + (close - close[lag]), length)
  volatility = highest(Wilder ATR(length), 3*length) * mult
  trend latch +1 on crossover(close, zlema+vol), -1 on crossunder of
  zlema-vol, else hold. Bullish entry ("green signal"): crossover(close,
  zlema) while the latch is bullish now and on the previous bar.

T3 VELOCITY [Loxx] (verbatim defaults per=14, hot=1.0, original=false,
source=Close):
  alpha = 2/(2+(per-1)/2)  [original=true would give 2/(1+per)]
  T3(h) = c1*e6 + c2*e5 + c3*e4 + c4*e3 over six cascaded EMAs of alpha,
    c1=-h^3, c2=3h^2+3h^3, c3=-6h^2-3h-3h^3, c4=1+3h+h^3+3h^2
  velocity = T3(hot) - T3(hot/2)      # a SPREAD of two T3s, not a slope
  The script's only binary green/red threshold is the 0 line
  (goLong = crossover(velocity, 0), goShort = crossunder). Its histogram
  colour is a continuous red->green gradient over the velocity's 20-bar
  range (sto), so "green" is replicated as velocity > 0 by default
  (green_mode="positive"). green_mode="sto50" ablates the stricter
  reading sto >= 50 (velocity at/above its 20-bar range midpoint).
  Seeding differs from Pine (naughty EWMA seeds at the first value; Pine
  nz() seeds stage cascades at alpha^k * src): the gap decays like
  (1-alpha)^t and is <1e-9 relative after ~150 bars at defaults.

STOP / TARGET: neither source defines an initial stop. sl_mode="band"
(default here) puts the long stop on the opposite Zero-Lag band
(zlema - volatility) - the indicator's own invalidation level - with
take-profit rr=2.5x the entry-bar stop distance (post range 2-3x).
sl_mode="atr" (1.5 x ATR(14), the previous file's canonical) is kept as
an ablation so the T3 correction can be isolated: compare cell-for-cell
against strategies/zero_lag_t3velocity.py results (slope-style velocity
with Tillson v=0.7/len10, which the Loxx script shows was wrong).

Exit (assumed, unstated in sources): opposite trend-latch flip.
Long-only is the post-faithful default; allow_short=True adds the
symmetric Pine bearish arrows gated by velocity < 0.

This file supersedes the T3-velocity definition in
strategies/zero_lag_t3velocity.py; that file is left untouched as the
historical record of the slope-based approximation.
"""

from __future__ import annotations

from typing import Literal

import naughty as nt
from naughty.ta import atr, close, ema, ewma

__all__ = [
    "build_strategy",
    "loxx_t3_expr",
    "loxx_t3_velocity_expr",
    "strategy",
    "volatility_expr",
    "zlema_expr",
]

SlMode = Literal["atr", "band"]
GreenMode = Literal["positive", "sto50", "cross"]


def _finite(x: nt.Expr[float]) -> nt.Expr[bool]:
    return (x - x) == 0.0


def zlema_expr(close_expr: nt.Expr[float], length: int) -> nt.Expr[float]:
    """Zero-Lag EMA as in the Pine script; length >= 3 so lag >= 1."""
    if length < 3:
        raise ValueError(f"zlema length must be >= 3, got {length}")
    lag = (length - 1) // 2
    return ema(close_expr + (close_expr - close_expr.lag(lag)), length)


def volatility_expr(length: int, mult: float) -> nt.Expr[float]:
    """highest(Wilder ATR(length), 3*length) * mult."""
    if length < 1 or mult <= 0.0:
        raise ValueError(f"bad volatility params length={length} mult={mult}")
    return atr(length, method="wilder").max(3 * length) * mult


def loxx_coeffs(hot: float) -> tuple[float, float, float, float]:
    """Tillson coefficients for volume factor ``hot`` (they sum to 1)."""
    a = hot
    return (
        -a * a * a,
        3 * a * a + 3 * a * a * a,
        -6 * a * a - 3 * a - 3 * a * a * a,
        1 + 3 * a + a * a * a + 3 * a * a,
    )


def loxx_alpha(per: int, original: bool) -> float:
    """Loxx EMA alpha: 2/(1+per) if original else 2/(2+(per-1)/2)."""
    if per < 1:
        raise ValueError(f"per must be >= 1, got {per}")
    return 2.0 / (1.0 + per) if original else 2.0 / (2.0 + (per - 1.0) / 2.0)


def t3_stages(source: nt.Expr[float], alpha: float) -> list[nt.Expr[float]]:
    """Six cascaded EWMA stages e1..e6 at a fixed alpha (Loxx _t30.._t35)."""
    stages: list[nt.Expr[float]] = []
    e = source
    for _ in range(6):
        e = ewma(e, alpha=alpha)
        stages.append(e)
    return stages


def loxx_t3_expr(
    source: nt.Expr[float], per: int = 14, hot: float = 1.0, original: bool = False
) -> nt.Expr[float]:
    """Loxx _iT3: weighted e3..e6 cascade with coefficients for ``hot``."""
    e3, e4, e5, e6 = t3_stages(source, loxx_alpha(per, original))[2:]
    c1, c2, c3, c4 = loxx_coeffs(hot)
    return c1 * e6 + c2 * e5 + c3 * e4 + c4 * e3


def loxx_t3_velocity_expr(
    source: nt.Expr[float], per: int = 14, hot: float = 1.0, original: bool = False
) -> nt.Expr[float]:
    """Loxx velocity: T3(hot) - T3(hot/2) at the same period/alpha."""
    alpha = loxx_alpha(per, original)
    stages = t3_stages(source, alpha)
    e3, e4, e5, e6 = stages[2:]
    c1, c2, c3, c4 = loxx_coeffs(hot)
    d1, d2, d3, d4 = loxx_coeffs(hot / 2.0)
    fast = c1 * e6 + c2 * e5 + c3 * e4 + c4 * e3
    slow = d1 * e6 + d2 * e5 + d3 * e4 + d4 * e3
    return fast - slow


def build_strategy(
    *,
    name: str = "zero_lag_loxx_t3velocity",
    zlema_len: int = 70,
    mult: float = 1.2,
    loxx_per: int = 14,
    loxx_hot: float = 1.0,
    loxx_original: bool = False,
    green_mode: GreenMode = "positive",
    sto_threshold: float = 50.0,
    color_norm: int = 20,
    use_t3: bool = True,
    sl_mode: SlMode = "band",
    sl_atr: float = 1.5,
    rr: float = 2.5,
    allow_short: bool = False,
    cooldown_bars: int = 0,
    max_hold: str | None = None,
    equity_pct: float = 0.5,
    qty: float | None = None,
    symbols: tuple[str, ...] = ("BTCUSDT",),
    cache_dir: str | None = None,
    market: str = "usdm",
) -> nt.Strategy:
    """Post replication: Loxx T3-velocity green gate + Zero-Lag entries."""
    if sl_mode not in ("atr", "band"):
        raise ValueError(f"sl_mode must be 'atr' or 'band', got {sl_mode!r}")
    if green_mode not in ("positive", "sto50", "cross"):
        raise ValueError(f"green_mode must be positive/sto50/cross, got {green_mode!r}")
    if not 0.0 <= sto_threshold <= 100.0 or color_norm < 2:
        raise ValueError(f"bad sto_threshold={sto_threshold} color_norm={color_norm}")
    if rr <= 0.0:
        raise ValueError(f"rr must be > 0, got {rr}")

    zl = zlema_expr(close, zlema_len)
    vol = volatility_expr(zlema_len, mult)
    upper = zl + vol
    lower = zl - vol

    bull_latch = nt.hold(
        enter=close.crosses_above(upper),
        exit=close.crosses_below(lower),
        on_conflict="exit",
    )
    bear_latch = nt.hold(
        enter=close.crosses_below(lower),
        exit=close.crosses_above(upper),
        on_conflict="exit",
    )
    pine_bull = nt.all_of(close.crosses_above(zl), bull_latch, bull_latch.lag(1))
    pine_bear = nt.all_of(close.crosses_below(zl), bear_latch, bear_latch.lag(1))

    vel = loxx_t3_velocity_expr(close, loxx_per, loxx_hot, loxx_original)
    if green_mode == "positive":
        green_long = vel > 0.0
        green_short = vel < 0.0
    elif green_mode == "cross":
        green_long = vel.crosses_above(0.0)
        green_short = vel.crosses_below(0.0)
    else:
        lo_n = vel.min(color_norm)
        hi_n = vel.max(color_norm)
        sto = 100.0 * (vel - lo_n) / (hi_n - lo_n).clip(lower=1e-12)
        green_long = sto >= sto_threshold
        green_short = sto < sto_threshold

    ready = nt.all_of(_finite(vol), _finite(vel), vol > 0.0)
    long_enter = pine_bull
    short_enter = pine_bear
    if use_t3:
        long_enter = nt.all_of(long_enter, green_long)
        short_enter = nt.all_of(short_enter, green_short)
    long_enter = nt.all_of(long_enter, ready)
    short_enter = nt.all_of(short_enter, ready)
    if cooldown_bars and cooldown_bars > 0:
        long_enter = long_enter.cooldown(cooldown_bars)
        short_enter = short_enter.cooldown(cooldown_bars)

    strat = nt.Strategy(name)
    if cache_dir is not None:
        strat = strat.use(nt.Binance(market=market, cache_dir=cache_dir, symbols=list(symbols)))
    strat = strat.long(enter=long_enter, exit=bear_latch)
    if allow_short:
        strat = strat.short(enter=short_enter, exit=bull_latch)
    strat = strat.size(qty=qty) if qty is not None else strat.size(pct_equity=equity_pct)

    if sl_mode == "atr":
        stop_dist = sl_atr * atr(14)
        strat = strat.stop_loss(offset=stop_dist).take_profit(offset=rr * stop_dist)
    else:
        strat = strat.stop_loss(long_at=lower, short_at=upper).take_profit(
            long_offset=rr * (close - lower),
            short_offset=rr * (upper - close),
        )
    if max_hold is not None:
        strat = strat.max_hold(max_hold)
    return strat.watch(
        zlema=zl,
        volatility=vol,
        trend_bull=bull_latch.as_float(),
        trend_bear=bear_latch.as_float(),
        t3_velocity=vel,
        pine_bull_entry=pine_bull.as_float(),
        pine_bear_entry=pine_bear.as_float(),
    )


strategy = build_strategy()
