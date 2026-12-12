"""Zero-Lag MA + T3 Velocity trend strategy.

Source material
---------------
A social post states three rules: (1) confirm T3 Velocity is "green",
(2) go long on a "green signal" from the Zero Lag MA, and (3) take profit
at 2-3x the stop-loss distance.  The Pine indicator "Zero Lag Trend
Signals (MTF) [AlgoAlpha]" (defaults length=70, mult=1.2) supplies the
Zero-Lag MA entry signals below.  Its MTF table (5/15/60/240/1D trend) is
display only and is not used here.

FAITHFUL (Pine / post verbatim)
-------------------------------
* ``lag = (length - 1) // 2`` (34 at the default length 70) and
  ``zlema = EMA(close + (close - close[lag]), length)``.
* ``volatility = highest(ATR_Wilder(length), 3 * length) * mult`` where
  naughty ``atr(length, method="wilder").max(3 * length)`` is the rolling
  maximum.
* Trend latch: ``+1`` on ``crossover(close, zlema + volatility)``, ``-1``
  on ``crossunder(close, zlema - volatility)``, otherwise hold.
* Bullish ("green") entry: ``crossover(close, zlema)`` while the latch is
  bullish now *and* on the previous bar.  Bearish entry is symmetric.
* Take-profit at ``rr`` times the initial stop distance, default
  ``rr=2.5`` inside the post's 2-3x range.
* Long-only is the post-faithful default.  ``allow_short=True`` enables
  the symmetric Pine bearish arrows as an explicit ablation, not the
  post's claim.

ASSUMED (flagged -- undefined in the sources)
--------------------------------------------
* T3 Velocity is not defined in the Pine script or the post.  Here it is
  the Tillson T3 (``t3_len=10``, ``v=0.7``, six nested EMAs, coefficients
  summing to 1) minus its value ``vel_lag`` bars ago (default 1), and
  "green" means strictly ``> 0`` (``< 0`` for shorts).  ``use_t3=False``
  removes this gate.
* The stop-loss distance is not defined in the sources.  ``sl_mode="atr"``
  (default) uses ``sl_atr * ATR(14)`` frozen at entry (default 1.5) with
  take-profit ``rr * sl_atr * ATR(14)``.  ``sl_mode="band"`` instead puts
  the stop on the opposite Zero-Lag band (``zlema - volatility`` for a
  long, ``zlema + volatility`` for a short) and the take-profit at ``rr``
  times the entry-bar distance to that band.  The directional
  ``long_at``/``short_at`` + ``long_offset``/``short_offset`` forms compile
  and inspect as written in both long-only and long+short modes (verified
  by compile + inspect smoke), so no shared-form fallback was needed.
* Exiting when the latch flips to the opposite state (long exit =
  ``bear_latch``, short exit = ``bull_latch``) is an assumed exit rule;
  the post does not state an exit and pullbacks below the Zero-Lag MA
  while the latch is unchanged do not exit.
* Fees are not set by the builder; runners should pass e.g.
  ``nt.Fees(maker=nt.bps(2), taker=nt.bps(4), include_spread=True)`` on
  the ``BINANCE_PERP`` venue, matching the neighbouring strategies.

Warmup: volatility needs the ATR length plus its ``3 * length`` rolling
maximum (~280 bars at defaults) before the first latch/entry can fire,
so short windows -- especially 4h / recent-3M -- lose their opening bars.

Usage
-----
    uv run python strategies/zero_lag_t3velocity.py
    uv run naughty run dry strategies/zero_lag_t3velocity.py
    uv run naughty backtest strategies/zero_lag_t3velocity.py --timeframe 15m
"""

from __future__ import annotations

from typing import Annotated, Literal

import naughty as nt
from naughty.ta import atr, close, ema

__all__ = [
    "SlMode",
    "build_strategy",
    "strategy",
    "t3_expr",
    "t3_velocity",
    "t3_velocity_expr",
    "volatility_expr",
    "zero_lag_t3velocity_template",
    "zlema_expr",
]

SlMode = Literal["atr", "band"]
_SL_MODES: tuple[str, ...] = ("atr", "band")


def _finite(x: nt.Expr[float]) -> nt.Expr[bool]:
    """True once ``x`` is a finite number (NaN != NaN idiom used in the repo)."""
    return (x - x) == 0.0


# ---------------------------------------------------------------------------
# Indicator helpers (pure causal DSL Expr builders)
# ---------------------------------------------------------------------------
def zlema_expr(close_expr: nt.Expr[float], length: int) -> nt.Expr[float]:
    """Zero-Lag EMA: ``ema(close + (close - close.lag((length-1)//2)), length)``.

    Faithful to the Pine script (``lag = floor((length - 1) / 2)``; 34 at
    the default length 70).  ``length`` must be >= 3 so the lag is >= 1.
    """
    if length < 3:
        raise ValueError(f"zlema length must be >= 3 (lag >= 1), got {length}")
    lag = (length - 1) // 2
    return ema(close_expr + (close_expr - close_expr.lag(lag)), length)


def volatility_expr(length: int, mult: float) -> nt.Expr[float]:
    """``highest(ATR_Wilder(length), 3*length) * mult`` as a rolling maximum."""
    if length < 1:
        raise ValueError(f"volatility length must be >= 1, got {length}")
    if mult <= 0.0:
        raise ValueError(f"volatility mult must be > 0, got {mult}")
    return atr(length, method="wilder").max(3 * length) * mult


def t3_expr(source: nt.Expr[float], length: int, v: float = 0.7) -> nt.Expr[float]:
    """Tillson T3: six nested EMAs combined with coefficients summing to 1.

    ``e1..e6`` are ``source`` EMA-smoothed six times at ``length``;
    ``T3 = c1*e6 + c2*e5 + c3*e4 + c4*e3`` with ``c1=-v^3``,
    ``c2=3v^2+3v^3``, ``c3=-6v^2-3v-3v^3``, ``c4=1+3v+v^3+3v^2``.
    """
    if length < 1:
        raise ValueError(f"t3 length must be >= 1, got {length}")
    if not 0.0 <= v <= 1.0:
        raise ValueError(f"t3 v must be in [0, 1], got {v}")
    e1 = ema(source, length)
    e2 = ema(e1, length)
    e3 = ema(e2, length)
    e4 = ema(e3, length)
    e5 = ema(e4, length)
    e6 = ema(e5, length)
    c1 = -(v**3)
    c2 = 3.0 * v**2 + 3.0 * v**3
    c3 = -6.0 * v**2 - 3.0 * v - 3.0 * v**3
    c4 = 1.0 + 3.0 * v + v**3 + 3.0 * v**2
    return c1 * e6 + c2 * e5 + c3 * e4 + c4 * e3


def t3_velocity_expr(t3: nt.Expr[float], vel_lag: int = 1) -> nt.Expr[float]:
    """T3 velocity: ``t3 - t3.lag(vel_lag)``.  "Green" := strictly ``> 0``.

    FLAGGED ASSUMPTION: neither the post nor the Pine script defines T3
    Velocity; this lag-difference definition is the canonical adaptation.
    """
    if vel_lag < 1:
        raise ValueError(f"vel_lag must be >= 1, got {vel_lag}")
    return t3 - t3.lag(vel_lag)


t3_velocity = t3_velocity_expr


# ---------------------------------------------------------------------------
# Strategy factory
# ---------------------------------------------------------------------------
def build_strategy(
    *,
    name: str = "zero_lag_t3velocity",
    zlema_len: int = 70,
    mult: float = 1.2,
    t3_len: int = 10,
    t3_v: float = 0.7,
    vel_lag: int = 1,
    use_t3: bool = True,
    sl_mode: SlMode = "atr",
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
    """Build the Zero-Lag MA + T3 Velocity strategy.

    Canonical cell (the post's defaults): ``zlema_len=70``, ``mult=1.2``,
    ``t3_len=10`` / ``t3_v=0.7`` / ``vel_lag=1`` with the T3 gate on,
    ``sl_mode="atr"`` at ``1.5 x ATR(14)``, ``rr=2.5``, long-only.
    ``allow_short=True`` adds the symmetric Pine bearish entries/exits;
    ``sl_mode="band"`` stops on the opposite Zero-Lag band instead of the
    ATR offset.  ``qty`` (fixed units) overrides ``equity_pct`` sizing.
    ``cooldown_bars > 0`` applies naughty's greedy non-retriggering
    refractory lockout to each side's combined entry signal.  When
    ``cache_dir`` is given, a Binance adapter for ``symbols`` on
    ``market`` is attached via ``.use(...)`` (the bayesian_candles pattern).
    """
    if sl_mode not in _SL_MODES:
        raise ValueError(f"sl_mode must be one of {_SL_MODES}, got {sl_mode!r}")
    if zlema_len < 3:
        raise ValueError(f"zlema_len must be >= 3 (lag >= 1), got {zlema_len}")
    if mult <= 0.0:
        raise ValueError(f"mult must be > 0, got {mult}")
    if t3_len < 1:
        raise ValueError(f"t3_len must be >= 1, got {t3_len}")
    if not 0.0 <= t3_v <= 1.0:
        raise ValueError(f"t3_v must be in [0, 1], got {t3_v}")
    if vel_lag < 1:
        raise ValueError(f"vel_lag must be >= 1, got {vel_lag}")
    if sl_atr <= 0.0:
        raise ValueError(f"sl_atr must be > 0, got {sl_atr}")
    if rr <= 0.0:
        raise ValueError(f"rr must be > 0, got {rr}")
    if cooldown_bars < 0:
        raise ValueError(f"cooldown_bars must be >= 0, got {cooldown_bars}")
    if qty is not None and qty <= 0.0:
        raise ValueError(f"qty must be > 0 when given, got {qty}")
    if qty is None and equity_pct <= 0.0:
        raise ValueError(f"equity_pct must be > 0 when qty is None, got {equity_pct}")
    if cache_dir is not None and len(symbols) == 0:
        raise ValueError("symbols must be non-empty when cache_dir is given")

    zlema = zlema_expr(close, zlema_len)
    vol = volatility_expr(zlema_len, mult)
    upper = zlema + vol
    lower = zlema - vol

    bull_latch = nt.hold(
        enter=close.crosses_above(upper),
        exit=close.crosses_below(lower),
    )
    bear_latch = nt.hold(
        enter=close.crosses_below(lower),
        exit=close.crosses_above(upper),
    )

    # Pine arrows: cross of the Zero-Lag MA itself, latch already set for
    # at least two bars (latch now and latch on the previous bar).
    pine_bull_entry = nt.all_of(
        close.crosses_above(zlema),
        bull_latch,
        bull_latch.lag(1),
    )
    pine_bear_entry = nt.all_of(
        close.crosses_below(zlema),
        bear_latch,
        bear_latch.lag(1),
    )

    t3 = t3_expr(close, t3_len, v=t3_v)
    t3_vel = t3_velocity_expr(t3, vel_lag)

    ready = nt.all_of(_finite(vol), vol > 0.0)
    long_enter = pine_bull_entry
    if use_t3:
        long_enter = nt.all_of(long_enter, t3_vel > 0.0)
    long_enter = nt.all_of(long_enter, ready)

    short_enter = pine_bear_entry
    if use_t3:
        short_enter = nt.all_of(short_enter, t3_vel < 0.0)
    short_enter = nt.all_of(short_enter, ready)

    if cooldown_bars > 0:
        long_enter = long_enter.cooldown(cooldown_bars)
        short_enter = short_enter.cooldown(cooldown_bars)

    strategy = nt.Strategy(name).long(enter=long_enter, exit=bear_latch)
    if allow_short:
        strategy = strategy.short(enter=short_enter, exit=bull_latch)

    strategy = strategy.size(qty=qty) if qty is not None else strategy.size(pct_equity=equity_pct)

    if sl_mode == "atr":
        atr14 = atr(14)
        strategy = strategy.stop_loss(offset=sl_atr * atr14).take_profit(offset=rr * sl_atr * atr14)
    else:  # "band": stop on the opposite band, TP rr x entry-bar distance
        strategy = strategy.stop_loss(long_at=lower, short_at=upper).take_profit(
            long_offset=rr * (close - lower),
            short_offset=rr * (upper - close),
        )

    if max_hold is not None:
        strategy = strategy.max_hold(max_hold)

    strategy = strategy.watch(
        zlema=zlema,
        volatility=vol,
        trend_bull=bull_latch.as_float(),
        trend_bear=bear_latch.as_float(),
        t3=t3,
        t3_velocity=t3_vel,
        pine_bull_entry=pine_bull_entry.as_float(),
        pine_bear_entry=pine_bear_entry.as_float(),
    )

    if cache_dir is not None:
        strategy = strategy.use(
            nt.Binance(market=market, cache_dir=cache_dir, symbols=list(symbols))
        )
    return strategy


# ---------------------------------------------------------------------------
# Sweep template (optional convenience; fixes the non-swept axes)
# ---------------------------------------------------------------------------
@nt.strategy
def zero_lag_t3velocity_template(
    zlema_len: Annotated[int, nt.Range(35, 100, 5)] = 70,
    mult: Annotated[float, nt.Range(0.5, 2.0, 0.1)] = 1.2,
    t3_len: Annotated[int, nt.Range(5, 20, 5)] = 10,
    t3_v: Annotated[float, nt.Choice(0.5, 0.7)] = 0.7,
    vel_lag: Annotated[int, nt.Range(1, 5, 1)] = 1,
    sl_atr: Annotated[float, nt.Range(1.0, 2.5, 0.5)] = 1.5,
    rr: Annotated[float, nt.Choice(2.0, 2.5, 3.0)] = 2.5,
    equity_pct: float = 0.5,
) -> nt.Strategy:
    """Sweep template over the indicator/risk axes.

    Fixes ``sl_mode="atr"``, ``use_t3=True`` and ``allow_short=False``
    (the canonical long-only cell); use :func:`build_strategy` directly
    for the other modes.  No adapter is attached -- pass data/symbols to
    ``nt.sweep`` / ``nt.run``, or loop ``build_strategy`` instead.
    """
    return build_strategy(
        zlema_len=zlema_len,
        mult=mult,
        t3_len=t3_len,
        t3_v=t3_v,
        vel_lag=vel_lag,
        use_t3=True,
        sl_mode="atr",
        sl_atr=sl_atr,
        rr=rr,
        allow_short=False,
        equity_pct=equity_pct,
    )


# Conventional CLI target: ``naughty run dry strategies/zero_lag_t3velocity.py``
strategy = build_strategy()


def _demo() -> None:
    """Inspect the canonical cells and dry-compile each one."""
    cells = [
        ("long-only/atr (canonical)", build_strategy()),
        ("long+short/atr", build_strategy(allow_short=True)),
        ("long-only/band", build_strategy(sl_mode="band")),
        ("long+short/band", build_strategy(sl_mode="band", allow_short=True)),
        ("template(defaults)", zero_lag_t3velocity_template()),
    ]
    for label, strat in cells:
        plan = strat.inspect(timeframe="15m", instruments=["BTCUSDT.BINANCE"])
        strat.compile(timeframe="15m", instruments=["BTCUSDT.BINANCE"])
        print(f"[{label}] name={strat.name}")
        print(f"  traded_symbols : {plan.traded_symbols}")
        print(f"  streams        : {sorted(plan.required_streams)}")
        print(f"  min_resolution : {plan.min_resolution}")
        print(f"  warmup_by_tf   : {dict(plan.warmup_by_tf)}")
        print(f"  watch_slots    : {sorted(plan.watch_slots)}")
        if plan.warnings:
            print(f"  warnings       : {list(plan.warnings)}")
        print("  compile        : ok")


if __name__ == "__main__":
    _demo()
