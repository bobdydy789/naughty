"""Strategy state serialization, restoration, and live open-state reconciliation."""

import dataclasses
import hashlib
import math
from enum import Enum
from typing import Any, Final
lazy import json
lazy from collections.abc import Callable, Mapping

lazy import numpy as np
lazy from nautilus_trader.model import ClientOrderId, InstrumentId, OrderSide, OrderType, StrategyId

from naughty.expr import Expr, NaughtyError
from naughty.strategy.specs import OrderKind, OrderSpec
lazy from naughty.compiler._primitives import (
    _DIAGNOSTIC_KEYS,
    _QTY_EPS,
    _STATE_BLOB_KEY,
    _decode_opt_float,
    _encode_opt_float,
    _next_flatten_ts_ns,
    _parse_opt_int,
)
lazy from naughty.compiler.barrier import BarrierFSM, BarrierPhase
lazy from naughty.compiler.hydration import sync_timeframe_bridges
lazy from naughty.compiler.invariants import (
    check_mode_a_lifecycle_invariant,
    check_mode_b_rebalancer_invariant,
)
lazy from naughty.compiler.lifecycle import LifecycleContext, LifecycleFSM, LifecycleState
lazy from naughty.compiler.precompute import PrecomputedTapeState, sync_precomp_final_state_to_tape
lazy from naughty.compiler.rebalancer import RebalancePhase, RebalancerFSM
lazy from naughty.compiler.risk import RiskGuard
lazy from naughty.compiler.tape import CompiledTape
lazy from naughty.compiler.valuation import _PortfolioValuation
lazy from naughty.portfolio import PortfolioModel
lazy from naughty.strategy import StrategyMode, StrategyPlan
lazy from naughty.strategy.plan import _ROOT_SLOT_SPECS

STRATEGY_STATE_VERSION: Final[int] = 1


class CheckpointCompatibilityError(NaughtyError, ValueError):
    """Raised when a persisted strategy checkpoint is incompatible with the compiled strategy."""


def _canonicalize_for_hash(val: Any) -> Any:
    """Convert an arbitrary AST/spec field value into a deterministic JSON-serializable form."""
    if val is None or isinstance(val, bool | int | str):
        return val
    if isinstance(val, float):
        if math.isnan(val):
            return "__NaN__"
        if math.isinf(val):
            return "__Inf__" if val > 0 else "__-Inf__"
        return 0.0 if val == 0.0 else val
    if isinstance(val, Enum):
        return [type(val).__qualname__, val.value]
    if isinstance(val, Expr):
        return _canonicalize_expr_shallow(val)
    if isinstance(val, tuple | list):
        return [_canonicalize_for_hash(v) for v in val]
    if isinstance(val, frozenset | set):
        encoded = [_canonicalize_for_hash(v) for v in val]
        encoded.sort(key=lambda item: json.dumps(item, sort_keys=True, allow_nan=False))
        return encoded
    if isinstance(val, Mapping):
        return {
            str(k): _canonicalize_for_hash(v)
            for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))
        }
    if dataclasses.is_dataclass(val) and not isinstance(val, type):
        return {
            "__dc__": type(val).__qualname__,
            **{
                f.name: _canonicalize_for_hash(getattr(val, f.name))
                for f in dataclasses.fields(val)
                if f.compare
            },
        }
    if callable(val):
        mod = getattr(val, "__module__", "")
        qual = getattr(val, "__qualname__", getattr(val, "__name__", type(val).__qualname__))
        return f"fn:{mod}.{qual}"
    return f"{type(val).__qualname__}:{val!r}"


def _canonicalize_expr_shallow(expr: Expr[Any]) -> dict[str, Any]:
    """Serialize one AST node's operator identity & non-Expr parameters deterministically.

    Child ``Expr`` references are omitted because ``SlotSpec.child_slots`` already encodes
    exact DAG wiring.
    """
    fields_out: dict[str, Any] = {}
    if dataclasses.is_dataclass(expr):
        for f in dataclasses.fields(expr):
            if not f.compare:
                continue
            fval = getattr(expr, f.name)
            if isinstance(fval, Expr):
                continue
            if isinstance(fval, tuple) and fval and all(isinstance(x, Expr) for x in fval):
                fields_out[f.name] = f"<exprs:{len(fval)}>"
                continue
            fields_out[f.name] = _canonicalize_for_hash(fval)
    return {
        "op": f"{type(expr).__module__}.{type(expr).__qualname__}",
        "params": fields_out,
    }


_LEGACY_DEFAULT_OMIT_FIELDS: dict[str, dict[str, Any]] = {
    "WeightsSpec": {"order": OrderSpec(kind=OrderKind.MARKET), "on_timeout": "proceed"},
    "StopLossSpec": {"resting": False},
    "OrderSpec": {
        "offset_bps": 0.0,
        "chase_interval_secs": 2.0,
        "max_chases": 3,
        "fallback_to_market": True,
        "fallback_after_secs": None,
        "twap_slices": 1,
        "twap_interval_secs": 15.0,
    },
}


def _canonicalize_spec_value(val: Any) -> Any:
    """Deterministically serialize Strategy rule metadata (non-Expr fields) for fingerprinting."""
    if val is None or isinstance(val, bool | int | str):
        return val
    if isinstance(val, float):
        if math.isnan(val):
            return "__nan__"
        if math.isinf(val):
            return "__inf__" if val > 0 else "__-inf__"
        return val
    if isinstance(val, Expr):
        return "__expr__"
    if isinstance(val, Enum):
        return val.value
    if dataclasses.is_dataclass(val) and not isinstance(val, type):
        type_name = type(val).__qualname__
        omit_defaults = _LEGACY_DEFAULT_OMIT_FIELDS.get(type_name)
        out: dict[str, Any] = {"__type__": type_name}
        for f in dataclasses.fields(val):
            if f.name == "portfolio_model":
                continue
            fv = getattr(val, f.name)
            if (
                omit_defaults is not None
                and f.name in omit_defaults
                and fv == omit_defaults[f.name]
            ):
                continue
            out[f.name] = _canonicalize_spec_value(fv)
        return out
    if isinstance(val, Mapping):
        return {
            str(k): _canonicalize_spec_value(v)
            for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(val, tuple | list):
        return [_canonicalize_spec_value(v) for v in val]
    if isinstance(val, set | frozenset):
        items = [_canonicalize_spec_value(v) for v in val]
        return sorted(items, key=lambda x: json.dumps(x, sort_keys=True))
    return f"{type(val).__module__}.{type(val).__qualname__}"


def compute_plan_fingerprint(
    plan: StrategyPlan,
    tape: CompiledTape,
    *,
    portfolio_model: PortfolioModel | None = None,
    spec: Any = None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint of the compiled AST/slot plan layout.

    The fingerprint is invariant across process restarts (independent of ``PYTHONHASHSEED``)
    and across dynamic universe symbol additions/removals, while changing whenever strategy
    name, mode, timeframes, aux streams, slot indices/expressions, root slot bindings,
    rule semantics (stop/order/sizing/rebalance/session specs), or portfolio model change.
    """
    slots_payload = [
        [
            slot.slot_id,
            _canonicalize_expr_shallow(slot.expr),
            list(slot.child_slots),
            slot.symbol_scope,
            slot.tf_scope,
            slot.dtype.value,
            bool(slot.is_per_symbol),
            bool(slot.is_cs),
            slot.uni_mask_slot,
        ]
        for slot in plan.slots
    ]
    roots_payload: dict[str, Any] = {
        key: getattr(plan, f"{key}_slot") for _, key in _ROOT_SLOT_SPECS
    }
    roots_payload["leg_weight_slots"] = sorted(plan.leg_weight_slots.items())
    roots_payload["watch_slots"] = sorted(plan.watch_slots.items())

    model_sig: Any = None
    if portfolio_model is not None:
        m_cls = f"{type(portfolio_model).__module__}.{type(portfolio_model).__qualname__}"
        sleeves_raw = getattr(portfolio_model, "sleeves", None)
        if isinstance(sleeves_raw, tuple | list):
            model_sig = {
                "class": m_cls,
                "sleeves": [
                    (
                        str(getattr(s, "name", "")),
                        str(getattr(s, "timeframe", None)),
                        f"{type(getattr(s, 'model', None)).__module__}."
                        f"{type(getattr(s, 'model', None)).__qualname__}",
                    )
                    for s in sleeves_raw
                ],
            }
        else:
            model_sig = {"class": m_cls}

    canonical = {
        "strategy_name": plan.strategy_name,
        "mode": plan.mode.value,
        "base_timeframe": plan.base_timeframe,
        "timeframes": [sub.timeframe for sub in tape.sub_tapes],
        "aux_columns": sorted(tape.aux_name_to_col.items()),
        "entry_conflict": plan.entry_conflict_policy.value,
        "slots": slots_payload,
        "roots": roots_payload,
        "portfolio_model": model_sig,
        "rule_spec": _canonicalize_spec_value(spec) if spec is not None else None,
    }
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(blob).hexdigest()


def _validate_2d_array(
    raw: object,
    *,
    field_name: str,
    expected_rows: int,
    expected_cols: int,
) -> list[list[Any]]:
    if not isinstance(raw, list) or len(raw) != expected_rows:
        got_rows = len(raw) if isinstance(raw, list) else type(raw).__name__
        raise CheckpointCompatibilityError(
            f"Checkpoint field {field_name!r} row dimension mismatch: "
            f"expected {expected_rows}, got {got_rows}."
        )
    for r_i, row in enumerate(raw):
        if not isinstance(row, list) or len(row) != expected_cols:
            got_cols = len(row) if isinstance(row, list) else type(row).__name__
            raise CheckpointCompatibilityError(
                f"Checkpoint field {field_name!r} row {r_i} column dimension mismatch: "
                f"expected {expected_cols}, got {got_cols}."
            )
    return raw


def _load_2d_array(
    raw: object,
    target: np.ndarray,
    cast_fn: Callable[[Any], Any],
    *,
    field_name: str = "array",
    col_map: tuple[int | None, ...] | None = None,
    saved_cols: int | None = None,
) -> None:
    exp_rows = int(target.shape[0])
    exp_cols = int(saved_cols) if saved_cols is not None else int(target.shape[1])
    rows = _validate_2d_array(
        raw,
        field_name=field_name,
        expected_rows=exp_rows,
        expected_cols=exp_cols,
    )
    if col_map is not None:
        for r_i, row in enumerate(rows):
            for dst_c, src_c in enumerate(col_map):
                if src_c is not None:
                    target[r_i, dst_c] = cast_fn(row[src_c])
        return
    for r_i, row in enumerate(rows):
        for c_i, v in enumerate(row):
            target[r_i, c_i] = cast_fn(v)


def save_strategy_state(
    *,
    strategy_name: str,
    plan: StrategyPlan,
    tape: CompiledTape,
    precomp: PrecomputedTapeState,
    barrier: BarrierFSM,
    tradable_symbols: tuple[str, ...],
    lifecycles: tuple[LifecycleFSM, ...],
    rebalancer: RebalancerFSM,
    mode_b_next_flatten_ns: int | None,
    diagnostics: dict[str, int],
    portfolio_model: PortfolioModel | None,
    risk_guard: RiskGuard | None = None,
    valuation: _PortfolioValuation | None = None,
    spec: Any = None,
    halted: bool = False,
    halt_reason: str | None = None,
) -> dict[str, bytes]:
    sync_precomp_final_state_to_tape(precomp, tape)
    plan_hash = compute_plan_fingerprint(plan, tape, portfolio_model=portfolio_model, spec=spec)
    payload: dict[str, Any] = {
        "version": STRATEGY_STATE_VERSION,
        "strategy_name": strategy_name,
        "timeframe": plan.base_timeframe,
        "timeframes": [sub.timeframe for sub in tape.sub_tapes],
        "all_symbols": list(tape.all_symbols),
        "tradable_symbols": list(tradable_symbols),
        "plan_hash": plan_hash,
        "last_flushed_ts_event": barrier.ctx.last_flushed_ts_event,
        "prev_close": [
            [_encode_opt_float(float(v)) for v in row] for row in tape.prev_close.tolist()
        ],
        "has_init_bar": tape.has_init_bar.tolist(),
        "step_active": tape.step_active.tolist(),
        "missing_streak": tape.missing_streak.tolist(),
        "bar_is_ffilled": tape.bar_is_ffilled.tolist(),
        "stale_expired": tape.stale_expired.tolist(),
        "active_age": tape.active_age.tolist(),
        "first_valid_ts_ns": tape.first_valid_ts_ns.tolist(),
        "valid_bars_seen": tape.valid_bars_seen.tolist(),
        **tape.dump_stateful_slots(),
        "lifecycles": {
            sym: lfsm.ctx.to_dict() for sym, lfsm in zip(tradable_symbols, lifecycles, strict=True)
        },
        "rebalancer": rebalancer.ctx.to_dict(),
        "mode_b_next_flatten_ns": mode_b_next_flatten_ns,
        "diagnostics": diagnostics,
    }
    if portfolio_model is not None:
        payload["portfolio_model"] = portfolio_model.save_state()
    if risk_guard is not None:
        payload["risk_guard"] = risk_guard.to_dict()
    if valuation is not None:
        payload["valuation"] = valuation.save_state()
    if halted:
        payload["halted"] = True
        if halt_reason:
            payload["halt_reason"] = str(halt_reason)
    return {_STATE_BLOB_KEY: json.dumps(payload, allow_nan=False).encode()}


def _build_symbol_remap(
    saved_symbols: list[str],
    current_symbols: tuple[str, ...],
) -> tuple[int | None, ...]:
    saved_idx = {sym: i for i, sym in enumerate(saved_symbols)}
    return tuple(saved_idx.get(sym) for sym in current_symbols)


def load_strategy_state(
    state: dict[str, bytes],
    *,
    plan: StrategyPlan,
    tape: CompiledTape,
    barrier: BarrierFSM,
    tradable_symbols: tuple[str, ...],
    lifecycles: tuple[LifecycleFSM, ...],
    order_to_tradable_idx: dict[ClientOrderId, int],
    rebalancer: RebalancerFSM,
    diagnostics: dict[str, int],
    portfolio_model: PortfolioModel | None,
    risk_guard: RiskGuard | None = None,
    valuation: _PortfolioValuation | None = None,
    spec: Any = None,
) -> tuple[bool, int, int | None, bool, str | None]:
    """Validate and atomically restore persisted strategy state.

    Verifies checkpoint ``version``, ``strategy_name``, ``timeframe``, ``timeframes``,
    ``plan_hash``, and 2D array shapes BEFORE mutating any runtime state, raising
    ``CheckpointCompatibilityError`` on strategy drift or corruption.

    Returns ``(loaded_ok, last_flushed_ts, mode_b_next_flatten_ns)``.
    """
    raw_bytes = state.get(_STATE_BLOB_KEY)
    if raw_bytes is None:
        return False, -1, None, False, None
    try:
        payload = json.loads(raw_bytes.decode())
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointCompatibilityError(f"Corrupt strategy checkpoint JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise CheckpointCompatibilityError(
            f"Invalid strategy checkpoint root type: expected object, got {type(payload).__name__}."
        )

    # --- 1. Strict header & plan compatibility validation (before ANY mutation) ---
    raw_ver = payload.get("version")
    if (
        isinstance(raw_ver, bool)
        or not isinstance(raw_ver, int)
        or raw_ver != STRATEGY_STATE_VERSION
    ):
        raise CheckpointCompatibilityError(
            f"Unsupported strategy checkpoint version {raw_ver!r}; "
            f"expected {STRATEGY_STATE_VERSION}."
        )

    saved_name = payload.get("strategy_name")
    if not isinstance(saved_name, str) or saved_name != plan.strategy_name:
        raise CheckpointCompatibilityError(
            f"Checkpoint strategy_name mismatch: checkpoint has {saved_name!r}, "
            f"current strategy is {plan.strategy_name!r}."
        )

    saved_tf = payload.get("timeframe")
    if saved_tf is not None and saved_tf != plan.base_timeframe:
        raise CheckpointCompatibilityError(
            f"Checkpoint timeframe mismatch: checkpoint has {saved_tf!r}, "
            f"current strategy uses {plan.base_timeframe!r}."
        )

    expected_tfs = [sub.timeframe for sub in tape.sub_tapes]
    saved_tfs = payload.get("timeframes")
    if saved_tfs is not None and saved_tfs != expected_tfs:
        raise CheckpointCompatibilityError(
            f"Checkpoint timeframes mismatch: checkpoint has {saved_tfs!r}, "
            f"current strategy uses {expected_tfs!r}."
        )

    expected_hash = compute_plan_fingerprint(plan, tape, portfolio_model=portfolio_model, spec=spec)
    saved_hash = payload.get("plan_hash")
    if saved_hash is not None and saved_hash != expected_hash:
        raise CheckpointCompatibilityError(
            f"Checkpoint AST/slot plan_hash mismatch for strategy {plan.strategy_name!r}: "
            f"checkpoint={saved_hash!r}, current={expected_hash!r}. "
            "The strategy definition changed since this state_dir was written; "
            "use a fresh state_dir or explicitly reset incompatible state."
        )

    # Determine optional symbol remapping for dynamic-universe additions/delistings
    saved_all_raw = payload.get("all_symbols")
    saved_all_syms: list[str] | None = (
        [str(s) for s in saved_all_raw]
        if isinstance(saved_all_raw, list) and all(isinstance(s, str) for s in saved_all_raw)
        else None
    )
    saved_trad_raw = payload.get("tradable_symbols")
    saved_trad_syms: list[str] | None = (
        [str(s) for s in saved_trad_raw]
        if isinstance(saved_trad_raw, list) and all(isinstance(s, str) for s in saved_trad_raw)
        else None
    )

    col_map: tuple[int | None, ...] | None = None
    saved_cols: int | None = None
    if saved_all_syms is not None and tuple(saved_all_syms) != tape.all_symbols:
        col_map = _build_symbol_remap(saved_all_syms, tape.all_symbols)
        saved_cols = len(saved_all_syms)

    tradable_lane_map: tuple[int | None, ...] | None = None
    if saved_trad_syms is not None and tuple(saved_trad_syms) != tradable_symbols:
        tradable_lane_map = _build_symbol_remap(saved_trad_syms, tradable_symbols)

    array_specs: tuple[tuple[str, np.ndarray, Callable[[Any], Any]], ...] = (
        ("prev_close", tape.prev_close, _decode_opt_float),
        ("has_init_bar", tape.has_init_bar, bool),
        ("step_active", tape.step_active, bool),
        ("missing_streak", tape.missing_streak, int),
        ("bar_is_ffilled", tape.bar_is_ffilled, bool),
        ("stale_expired", tape.stale_expired, bool),
        ("active_age", tape.active_age, int),
        ("first_valid_ts_ns", tape.first_valid_ts_ns, int),
        ("valid_bars_seen", tape.valid_bars_seen, int),
    )
    exp_rows = int(tape.prev_close.shape[0])
    exp_cols = int(saved_cols) if saved_cols is not None else int(tape.prev_close.shape[1])
    for field_name, _, _ in array_specs:
        _validate_2d_array(
            payload.get(field_name),
            field_name=field_name,
            expected_rows=exp_rows,
            expected_cols=exp_cols,
        )

    # Validate stateful slot IDs before mutating any state
    for key, exec_map in (
        ("hold_latches", tape.hold_execs),
        ("cooldown_states", tape.cooldown_execs),
        ("value_when_latches", tape.value_when_execs),
        ("session_range_states", tape.session_range_execs),
        ("udf_states", tape.udf_execs),
        ("universe_select_states", tape.universe_select_execs),
    ):
        section = payload.get(key)
        if section is None:
            continue
        if not isinstance(section, Mapping):
            raise CheckpointCompatibilityError(
                f"Checkpoint section {key!r} must be an object, got {type(section).__name__}."
            )
        for sid_str in section:
            try:
                sid = int(sid_str)
            except (TypeError, ValueError) as exc:
                raise CheckpointCompatibilityError(
                    f"Checkpoint section {key!r} has non-integer slot_id {sid_str!r}."
                ) from exc
            if sid not in exec_map:
                raise CheckpointCompatibilityError(
                    f"Checkpoint section {key!r} references slot_id {sid} which does not exist "
                    f"in the compiled strategy tape (valid: {sorted(exec_map)})."
                )

    # --- 2. All validations passed -> apply state restore ---
    last_ts = int(payload.get("last_flushed_ts_event", -1))
    barrier.ctx.last_flushed_ts_event = last_ts
    if last_ts >= 0:
        barrier.ctx.phase = BarrierPhase.FLUSHED

    for field_name, target_arr, cast_fn in array_specs:
        _load_2d_array(
            payload.get(field_name),
            target_arr,
            cast_fn,
            field_name=field_name,
            col_map=col_map,
            saved_cols=saved_cols,
        )

    try:
        tape.load_stateful_slots(payload, strict=True, tradable_lane_map=tradable_lane_map)
    except ValueError as exc:
        raise CheckpointCompatibilityError(str(exc)) from exc
    sync_timeframe_bridges(tape)

    lc_map = payload.get("lifecycles")
    order_to_tradable_idx.clear()
    if isinstance(lc_map, Mapping):
        for idx, (sym, lfsm) in enumerate(zip(tradable_symbols, lifecycles, strict=True)):
            sym_raw = lc_map.get(sym)
            if isinstance(sym_raw, Mapping):
                lfsm.ctx = LifecycleContext.from_dict(sym_raw)
                for cid in lfsm.ctx.tracked_order_ids():
                    order_to_tradable_idx[cid] = idx

    reb_raw = payload.get("rebalancer")
    if isinstance(reb_raw, Mapping):
        rebalancer.ctx.load_from_dict(reb_raw, lane_map=tradable_lane_map)
        rebalancer.rebuild_stop_index()

    mode_b_next_flatten_ns = _parse_opt_int(payload.get("mode_b_next_flatten_ns"))

    diag_raw = payload.get("diagnostics")
    if isinstance(diag_raw, Mapping):
        for k in (*_DIAGNOSTIC_KEYS, "universe_drop_exits"):
            if k in diag_raw:
                diagnostics[k] = int(diag_raw[k])
        barrier.late_bars = diagnostics["late_bars"]

    if portfolio_model is not None:
        pm_raw = payload.get("portfolio_model")
        if isinstance(pm_raw, Mapping):
            portfolio_model.load_state(pm_raw)

    if risk_guard is not None:
        rg_raw = payload.get("risk_guard")
        if isinstance(rg_raw, Mapping):
            risk_guard.load_from_dict(rg_raw)

    if valuation is not None:
        val_raw = payload.get("valuation")
        if isinstance(val_raw, Mapping):
            valuation.load_state(val_raw)

    halted = bool(payload.get("halted", False))
    raw_halt_reason = payload.get("halt_reason")
    halt_reason = (
        str(raw_halt_reason) if isinstance(raw_halt_reason, str) and raw_halt_reason else None
    )
    return True, last_ts, mode_b_next_flatten_ns, halted, halt_reason


def reconcile_open_state(
    *,
    mode: StrategyMode,
    tradable_inst_ids: tuple[InstrumentId, ...],
    lifecycles: tuple[LifecycleFSM, ...],
    order_to_tradable_idx: dict[ClientOrderId, int],
    rebalancer: RebalancerFSM,
    loaded_from_state: bool,
    cache: Any,
    portfolio: Any,
    clock: Any,
    strategy_id: StrategyId,
    cancel_order_cb: Callable[[ClientOrderId | None], None] | None = None,
    protect_position_cb: Callable[[int], None] | None = None,
    track_canceling_oco_cb: Callable[[ClientOrderId, int], None] | None = None,
) -> None:
    """Reconcile persisted/fresh OMS FSM state against live venue open positions and orders."""
    del loaded_from_state
    if mode is StrategyMode.MODE_B:
        ctx = rebalancer.ctx
        if ctx.phase is not RebalancePhase.IDLE:
            ctx.pending_p1_ids = {cid for cid in ctx.pending_p1_ids if cache.is_order_open(cid)}
            ctx.pending_p2_ids = {cid for cid in ctx.pending_p2_ids if cache.is_order_open(cid)}
            if (ctx.phase is RebalancePhase.PHASE1_REDUCING and not ctx.pending_p1_ids) or (
                ctx.phase is RebalancePhase.PHASE2_INCREASING and not ctx.pending_p2_ids
            ):
                rebalancer.reset_to_idle()
        changed_stops = False
        for leg in ctx.legs:
            if leg.stop_close_order_id is not None and not cache.is_order_open(
                leg.stop_close_order_id
            ):
                leg.stop_close_order_id = None
                changed_stops = True
            if leg.resting_stop_order_id is not None and not cache.is_order_open(
                leg.resting_stop_order_id
            ):
                leg.resting_stop_order_id = None
                leg.resting_stop_px = math.nan
                leg.resting_stop_qty = 0.0
                leg.resting_stop_side = 0
                changed_stops = True
        if changed_stops:
            rebalancer.rebuild_stop_index()
        check_mode_b_rebalancer_invariant(ctx)
        return

    resolved_track_oco = track_canceling_oco_cb or getattr(
        getattr(cancel_order_cb, "__self__", None), "track_canceling_oco_sibling", None
    )
    track_oco_fn = resolved_track_oco if callable(resolved_track_oco) else None

    def _cancel_stale(cid: ClientOrderId, sym_idx: int, *, track_oco: bool) -> None:
        if track_oco and track_oco_fn is not None:
            track_oco_fn(cid, sym_idx)
        if cancel_order_cb is not None:
            cancel_order_cb(cid)

    for idx, iid in enumerate(tradable_inst_ids):
        lfsm = lifecycles[idx]
        lctx = lfsm.ctx
        net_qty = float(portfolio.net_position(iid))
        open_orders = cache.orders_open(instrument_id=iid, strategy_id=strategy_id)
        open_by_cid = {o.client_order_id: o for o in open_orders}

        if abs(net_qty) > _QTY_EPS:
            side = OrderSide.BUY if net_qty > 0.0 else OrderSide.SELL
            open_pos = cache.positions_open(instrument_id=iid, strategy_id=strategy_id)
            avg_px = float(open_pos[0].avg_px_open) if open_pos else lctx.avg_entry_px
            parsed_ts = _parse_opt_int(
                getattr(open_pos[0], "ts_opened", None) if open_pos else None
            )
            opened_ts = (
                parsed_ts if parsed_ts is not None and parsed_ts > 0 else int(clock.timestamp_ns())
            )
            was_entry_working = lctx.state is LifecycleState.ENTRY_WORKING
            recovered_from_exit = False

            if was_entry_working:
                sibling_cid = (
                    lfsm.promote_oco_entry()
                    if (lctx.oco_side is side and lctx.oco_entry_order_id is not None)
                    else lfsm.clear_oco_entry()
                )
                if sibling_cid is not None and sibling_cid in open_by_cid:
                    _cancel_stale(sibling_cid, idx, track_oco=True)
                lctx.opened_ts_event = opened_ts
                lctx.hold_bars_elapsed = 0
                if lfsm._session_flatten is not None and opened_ts > 0:
                    lctx.flatten_deadline_ns = _next_flatten_ts_ns(opened_ts, lfsm._session_flatten)
                lctx.state = LifecycleState.OPEN_PROTECTED
            elif lctx.state in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT):
                lctx.lockout_side = None
                lctx.opened_ts_event = opened_ts
                lctx.state = LifecycleState.OPEN_PROTECTED
            elif lctx.state in (LifecycleState.EXITING, LifecycleState.REVERSING):
                if lctx.exit_order_id is not None and lctx.exit_order_id in open_by_cid:
                    lctx.side = side
                    lctx.filled_qty = abs(net_qty)
                    lctx.avg_entry_px = avg_px
                    order_to_tradable_idx[lctx.exit_order_id] = idx
                    for o in open_orders:
                        if o.client_order_id != lctx.exit_order_id:
                            _cancel_stale(
                                o.client_order_id, idx, track_oco=not bool(o.is_reduce_only)
                            )
                    check_mode_a_lifecycle_invariant(lctx, symbol=lfsm.symbol)
                    continue
                # Exit order disappeared offline while position remains open: recover protection
                lctx.exit_order_id = None
                lctx.pending_reverse_side = None
                lctx.state = LifecycleState.OPEN_PROTECTED
                recovered_from_exit = True

            lctx.side = side
            lctx.filled_qty = abs(net_qty)
            lctx.avg_entry_px = avg_px

            had_sl = lctx.sl_order_id is not None
            had_tp = lctx.tp_order_id is not None
            had_trail = lctx.trail_order_id is not None

            for attr in (
                "entry_order_id",
                "sl_order_id",
                "tp_order_id",
                "trail_order_id",
                "scale_out_order_id",
            ):
                cid = getattr(lctx, attr)
                if cid is not None and cid not in open_by_cid:
                    setattr(lctx, attr, None)

            for o in open_orders:
                cid = o.client_order_id
                order_to_tradable_idx[cid] = idx
                if not bool(o.is_reduce_only):
                    if cid != lctx.entry_order_id:
                        _cancel_stale(cid, idx, track_oco=True)
                elif o.order_type is OrderType.STOP_MARKET:
                    lctx.sl_order_id = cid
                elif o.order_type is OrderType.LIMIT:
                    lctx.tp_order_id = cid
                elif o.order_type is OrderType.TRAILING_STOP_MARKET:
                    lctx.trail_order_id = cid

            lost_protection = (
                (had_sl and lctx.sl_order_id is None)
                or (had_tp and lctx.tp_order_id is None)
                or (had_trail and lctx.trail_order_id is None)
            )
            if (
                was_entry_working or recovered_from_exit or lost_protection
            ) and protect_position_cb is not None:
                protect_position_cb(idx)
        elif lctx.state is LifecycleState.ENTRY_WORKING:
            primary_open = lctx.entry_order_id is not None and lctx.entry_order_id in open_by_cid
            oco_open = (
                lctx.oco_entry_order_id is not None and lctx.oco_entry_order_id in open_by_cid
            )
            if primary_open and oco_open:
                assert lctx.entry_order_id is not None and lctx.oco_entry_order_id is not None
                order_to_tradable_idx[lctx.entry_order_id] = idx
                order_to_tradable_idx[lctx.oco_entry_order_id] = idx
            elif primary_open or oco_open:
                should_cancel = oco_open or lctx.oco_entry_order_id is not None
                if oco_open:
                    lfsm.promote_oco_entry()
                else:
                    lfsm.clear_oco_entry()
                assert lctx.entry_order_id is not None
                order_to_tradable_idx[lctx.entry_order_id] = idx
                if should_cancel and cancel_order_cb is not None:
                    cancel_order_cb(lctx.entry_order_id)
            else:
                if cancel_order_cb is not None:
                    for stale_cid in (lctx.sl_order_id, lctx.tp_order_id, lctx.trail_order_id):
                        if stale_cid is not None and stale_cid in open_by_cid:
                            cancel_order_cb(stale_cid)
                lctx.clear_position_fields()
                lctx.state = LifecycleState.FLAT_READY
        else:
            for o in open_orders:
                _cancel_stale(o.client_order_id, idx, track_oco=not bool(o.is_reduce_only))
            if lctx.state not in (LifecycleState.FLAT_READY, LifecycleState.FLAT_LOCKOUT):
                lfsm.on_position_flat()

        check_mode_a_lifecycle_invariant(lctx, symbol=lfsm.symbol)
