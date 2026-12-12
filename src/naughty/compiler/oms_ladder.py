"""Long limit ladder execution for Mode A OMS lifecycles.

Mixed into ``_ModeAExecutor`` (see ``oms_mode_a``): the host provides the
compiled plan, instrument metadata, tape reads and order helpers used here.
"""

from math import ceil, floor
from math import isfinite as _isfinite
from math import nan as _NAN
from typing import Any

lazy from nautilus_trader.model import ClientOrderId, OrderSide, Price, TimeInForce

from naughty.compiler._primitives import _QTY_EPS
lazy from naughty.compiler.precompute import PrecomputedTapeState


class _LadderMixin:
    """Working-bid ladder with one shared limit exit for the whole position."""

    __slots__ = ()

    def _evaluate_long_limit_ladder(self, precomp: PrecomputedTapeState) -> None:
        iid = self._tradable_inst_ids[0]
        meta = self._valuation.get_inst_meta(0, self._host.cache)
        if meta is None:
            return
        target = self._read_float(precomp, self._plan.take_profit_slot, 0)
        self._ladder_target = (
            float(self._ladder_limit_price(target, meta.inst, precomp))
            if _isfinite(target) and target > 0.0
            else _NAN
        )
        if float(self._host.portfolio.net_position(iid)) > _QTY_EPS:
            self._sync_ladder_exit()
            return
        if not precomp.read_bool(self._tape, self._plan.long_enter_slot, 0):
            return
        size = self._spec.size_spec
        assert size is not None
        allocation = self._read_float(precomp, self._plan.size_slot, 0)
        if allocation * len(self._ladder_entries) > size.max_gross + _QTY_EPS:
            raise ValueError("Sum of ladder level allocations exceeds the gross exposure limit.")
        for i, slot in enumerate(self._plan.long_limit_slots):
            level = self._read_float(precomp, slot, 0)
            if not _isfinite(level) or level <= 0.0:
                continue
            price = self._ladder_limit_price(level, meta.inst, precomp)
            quantity, _, _ = self._compute_qty(
                idx=0,
                meta=meta,
                entry_ref_px=level,
                sl_px=_NAN,
                precomp=precomp,
                is_live=False,
            )
            if quantity is None:
                continue
            cid = self._ladder_entries[i]
            if self._is_open(cid):
                self.safe_modify_order(cid, price=price, quantity=quantity)
                continue
            order = self._host.order_factory.limit(
                instrument_id=iid,
                order_side=OrderSide.BUY,
                quantity=quantity,
                price=price,
                time_in_force=TimeInForce.GTC,
            )
            self._ladder_entries[i] = order.client_order_id
            self._host.submit_order(order)

    def _forget_ladder_order(self, cid: ClientOrderId) -> None:
        self._pending_modify_req.pop(cid, None)
        if cid == self._ladder_exit:
            self._ladder_exit = None
        elif cid in self._ladder_entries:
            self._ladder_entries[self._ladder_entries.index(cid)] = None

    def _ladder_limit_price(
        self, level: float, instrument: Any, precomp: PrecomputedTapeState
    ) -> Price:
        """Round an absolute level away from the closed bar that set it."""
        reference = self._valuation.latest_mark_price(
            0, tape=self._tape, precomp=precomp, cache=self._host.cache
        )
        tick = float(instrument.price_increment)
        if abs(level - reference) < 1e-12:
            return instrument.make_price(level)
        steps = ceil(level / tick - 1e-9) if level > reference else floor(level / tick + 1e-9)
        return instrument.make_price(steps * tick)

    def _sync_ladder_exit(self) -> None:
        if not _isfinite(self._ladder_target) or self._ladder_target <= 0.0:
            return
        iid = self._tradable_inst_ids[0]
        meta = self._valuation.get_inst_meta(0, self._host.cache)
        net_qty = float(self._host.portfolio.net_position(iid))
        if meta is None or net_qty <= _QTY_EPS:
            return
        price = meta.inst.make_price(self._ladder_target)
        cid = self._ladder_exit
        if self._is_open(cid):
            order = self._cache_order(cid)
            filled = float(order.filled_qty) if order is not None else 0.0
            self.safe_modify_order(cid, price=price, quantity=meta.inst.make_qty(net_qty + filled))
            return
        order = self._host.order_factory.limit(
            instrument_id=iid,
            order_side=OrderSide.SELL,
            quantity=meta.inst.make_qty(net_qty),
            price=price,
            reduce_only=True,
        )
        self._ladder_exit = order.client_order_id
        self._host.submit_order(order)
