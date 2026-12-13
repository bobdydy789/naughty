"""Long limit ladder execution for Mode A OMS lifecycles."""

from math import ceil, floor
from math import isfinite as _isfinite
from math import nan as _NAN
from typing import TYPE_CHECKING, Any

lazy from nautilus_trader.model import ClientOrderId, OrderSide, Price, TimeInForce

from naughty.compiler._primitives import _QTY_EPS

if TYPE_CHECKING:
    from naughty.compiler.oms_mode_a import _ModeAExecutor
    from naughty.compiler.precompute import PrecomputedTapeState


class _LongLimitLadder:
    """Working-bid ladder with one shared dynamic limit exit for the filled position."""

    __slots__ = ("_entries", "_ex", "_exit_id", "_target")

    def __init__(self, executor: _ModeAExecutor, num_levels: int) -> None:
        self._ex = executor
        self._entries: list[ClientOrderId | None] = [None] * num_levels
        self._exit_id: ClientOrderId | None = None
        self._target: Price | None = None

    def reset(self) -> None:
        self._entries[:] = [None] * len(self._entries)
        self._exit_id = None
        self._target = None

    def _is_inflight(self, cid: ClientOrderId | None) -> bool:
        if cid is None:
            return False
        order = self._ex._cache_order(cid)
        return order is not None and not order.is_closed

    def evaluate(self, precomp: PrecomputedTapeState) -> None:
        ex = self._ex
        iid = ex._tradable_inst_ids[0]
        meta = ex._valuation.get_inst_meta(0, ex._host.cache)
        if meta is None:
            return
        target = ex._read_float(precomp, ex._plan.take_profit_slot, 0)
        self._target = (
            self._limit_price(target, meta.inst, precomp)
            if _isfinite(target) and target > 0.0
            else None
        )
        if float(ex._host.portfolio.net_position(iid)) > _QTY_EPS:
            self.sync_exit()
            return
        if not precomp.read_bool(ex._tape, ex._plan.long_enter_slot, 0):
            return
        size = ex._spec.size_spec
        assert size is not None
        allocation = ex._read_float(precomp, ex._plan.size_slot, 0)
        if not _isfinite(allocation) or allocation <= 0.0:
            return
        eff_max_gross = size.max_gross
        risk_max_gross = ex._host.naughty_risk_max_gross()
        if risk_max_gross is not None:
            eff_max_gross = min(eff_max_gross, risk_max_gross)
        if allocation * len(self._entries) > eff_max_gross + _QTY_EPS:
            raise ValueError("Sum of ladder level allocations exceeds the gross exposure limit.")
        for i, slot in enumerate(ex._plan.long_limit_slots):
            level = ex._read_float(precomp, slot, 0)
            if not _isfinite(level) or level <= 0.0:
                continue
            price = self._limit_price(level, meta.inst, precomp)
            quantity, _, _ = ex._compute_qty(
                idx=0,
                meta=meta,
                entry_ref_px=float(price.as_double()),
                sl_px=_NAN,
                precomp=precomp,
                is_live=False,
            )
            if quantity is None:
                continue
            cid = self._entries[i]
            if ex._is_open(cid):
                ex.safe_modify_order(cid, price=price, quantity=quantity)
                continue
            if self._is_inflight(cid):
                continue
            order = ex._host.order_factory.limit(
                instrument_id=iid,
                order_side=OrderSide.BUY,
                quantity=quantity,
                price=price,
                time_in_force=TimeInForce.GTC,
            )
            self._entries[i] = order.client_order_id
            ex._host.submit_order(order)

    def on_order_filled(self, cid: ClientOrderId) -> None:
        if self._ex.is_order_fully_filled(cid):
            self.forget(cid)
        self.sync_exit()

    def on_order_accepted(self, cid: ClientOrderId) -> None:
        if cid == self._exit_id:
            self.sync_exit()

    def forget(self, cid: ClientOrderId) -> None:
        self._ex._pending_modify_req.pop(cid, None)
        if cid == self._exit_id:
            self._exit_id = None
        elif cid in self._entries:
            self._entries[self._entries.index(cid)] = None

    def _limit_price(self, level: float, instrument: Any, precomp: PrecomputedTapeState) -> Price:
        """Round an absolute level away from the closed bar that set it."""
        ex = self._ex
        reference = ex._valuation.latest_mark_price(
            0, tape=ex._tape, precomp=precomp, cache=ex._host.cache
        )
        tick = float(instrument.price_increment)
        if tick <= 0.0 or not _isfinite(reference) or abs(level - reference) < 1e-12:
            return instrument.make_price(level)
        steps = ceil(level / tick - 1e-9) if level > reference else floor(level / tick + 1e-9)
        return instrument.make_price(steps * tick)

    def sync_exit(self) -> None:
        ex = self._ex
        iid = ex._tradable_inst_ids[0]
        net_qty = float(ex._host.portfolio.net_position(iid))
        cid = self._exit_id
        if net_qty <= _QTY_EPS:
            if ex._is_open(cid):
                ex.safe_cancel_order(cid)
            return
        if self._target is None:
            return
        meta = ex._valuation.get_inst_meta(0, ex._host.cache)
        if meta is None:
            return
        if ex._is_open(cid):
            order = ex._cache_order(cid)
            filled = float(order.filled_qty) if order is not None else 0.0
            ex.safe_modify_order(
                cid, price=self._target, quantity=meta.inst.make_qty(net_qty + filled)
            )
            return
        if self._is_inflight(cid):
            return
        order = ex._host.order_factory.limit(
            instrument_id=iid,
            order_side=OrderSide.SELL,
            quantity=meta.inst.make_qty(net_qty),
            price=self._target,
            reduce_only=True,
        )
        self._exit_id = order.client_order_id
        ex._host.submit_order(order)
