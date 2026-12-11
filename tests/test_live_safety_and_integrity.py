"""Tests for live real-capital safety: risk breakers, emergency flatten, checkpoint integrity,
SQLite ledger v1->v2 migration, live funding attribution, and shared-account isolation.
"""

import json
import sqlite3
import sys
from types import SimpleNamespace
from typing import Any
lazy from collections.abc import Sequence
lazy from pathlib import Path

import pytest
from nautilus_trader.model import ClientOrderId, InstrumentId, Venue

import naughty as nt
from conftest import start_ledger_session, upsert_open_position
from naughty.cli import main as cli_main
from naughty.compiler.lifecycle import LifecycleState
from naughty.compiler.persistence import (
    STRATEGY_STATE_VERSION,
    CheckpointCompatibilityError,
)
from naughty.compiler.rebalancer import RebalancerFSM
from naughty.compiler.risk import RiskGuard, RiskLimits, RiskOnTrip
from naughty.compiler.valuation import _PortfolioValuation
from naughty.expr import InvalidExprError
from naughty.funding import FundingLedgerFSM
from naughty.live.bridge import _CapitalFlowTracker, _LiveAuxBridgeActor
from naughty.live.ledger import (
    LEDGER_FILENAME,
    LEDGER_SCHEMA_VERSION,
    LiveLedger,
    LiveLedgerObserver,
    LiveLedgerReader,
)
from naughty.live.report import build_run_report, format_run_report
from naughty.live.service import (
    CommandResult,
    RunManifest,
    RunStatus,
    StopResult,
    build_service_exec_start,
    flatten_run,
    save_run_manifest,
    stop_run,
)
from naughty.live.state import (
    FLATTEN_REQUEST_FILENAME,
    consume_flatten_request,
    has_flatten_request,
    write_flatten_request,
)
from naughty.live.state import load_strategy_state as load_envelope_state
from naughty.live.state import save_strategy_state as save_envelope_state
from naughty.strategy.specs import StopCooldown

_NS_PER_SEC = 1_000_000_000
_NS_PER_HOUR = 3_600 * _NS_PER_SEC
_NS_PER_DAY = 86_400 * _NS_PER_SEC
_BTC_IID = "BTC-USD-PERP.HYPERLIQUID"
_SOL_IID = "SOL-USD-PERP.HYPERLIQUID"


def _simple_long_strategy(
    name: str = "risk_test",
    *,
    size: float = 0.5,
    ema_period: int = 3,
) -> nt.Strategy:
    fast = nt.close.ema(ema_period)
    return (
        nt.Strategy(name)
        .size(pct_equity=size)
        .long(
            enter=nt.close > fast,
            exit=nt.hold(nt.close > fast, nt.close < fast * 0.5) & (nt.close < fast * 0.5),
        )
    )


# =============================================================================
# 1. Risk Circuit Breakers
# =============================================================================


class TestRiskLimitsAndGuard:
    def test_limits_validation(self) -> None:
        with pytest.raises(InvalidExprError, match="max_drawdown_pct"):
            RiskLimits(max_drawdown_pct=0.0)
        with pytest.raises(InvalidExprError, match="max_drawdown_pct"):
            RiskLimits(max_drawdown_pct=1.5)
        with pytest.raises(InvalidExprError, match="max_daily_loss_pct"):
            RiskLimits(max_daily_loss_pct=-0.1)
        with pytest.raises(InvalidExprError, match="max_daily_loss_usd"):
            RiskLimits(max_daily_loss_usd=0.0)
        with pytest.raises(InvalidExprError, match="max_order_notional_usd"):
            RiskLimits(max_order_notional_usd=float("nan"))
        with pytest.raises(InvalidExprError, match="max_gross_leverage"):
            RiskLimits(max_gross_leverage=-1.0)
        with pytest.raises(InvalidExprError, match="max_consecutive_rejections"):
            RiskLimits(max_consecutive_rejections=0)
        bad_trip: Any = "invalid_mode"
        with pytest.raises(InvalidExprError, match="on_trip"):
            RiskLimits(on_trip=bad_trip)

        limits = RiskLimits(
            max_drawdown_pct=0.10,
            max_daily_loss_pct=0.05,
            max_daily_loss_usd=500.0,
            max_order_notional_usd=10_000.0,
            max_gross_leverage=2.0,
            max_consecutive_rejections=3,
            on_trip="halt",
            stop_on_trip=True,
        )
        assert limits.on_trip == RiskOnTrip.HALT
        assert limits.stop_on_trip is True

    def test_drawdown_breaker_and_capital_flow_adjustment(self) -> None:
        guard = RiskGuard(RiskLimits(max_drawdown_pct=0.10))
        t0 = 1_700_000_000 * _NS_PER_SEC
        assert guard.evaluate_equity(10_000.0, t0) is None
        assert guard.evaluate_equity(11_000.0, t0 + _NS_PER_HOUR) is None

        # A $3,000 external withdrawal drops equity from 11k to 8k; after flow adjustment
        # HWM and daily anchor shift down so no false drawdown trip fires.
        guard.adjust_for_capital_flow(-3_000.0, equity_before=11_000.0)
        assert guard.evaluate_equity(8_000.0, t0 + 2 * _NS_PER_HOUR) is None
        assert not guard.is_tripped

        # A real 12.5% trading loss from the adjusted 8k HWM trips max_drawdown.
        trip = guard.evaluate_equity(7_000.0, t0 + 3 * _NS_PER_HOUR)
        assert trip is not None
        assert trip.reason == "max_drawdown"
        assert guard.is_tripped

    def test_daily_loss_pct_and_usd_and_utc_day_rollover(self) -> None:
        guard = RiskGuard(RiskLimits(max_daily_loss_pct=0.05, max_daily_loss_usd=1_000.0))
        day0 = 1_700_006_400 * _NS_PER_SEC  # 00:00 UTC
        assert guard.evaluate_equity(10_000.0, day0) is None
        # 4% loss (-400 USD) does not trip either 5% or $1,000 limit
        assert guard.evaluate_equity(9_600.0, day0 + _NS_PER_HOUR) is None

        # Next UTC day anchors at 9_600.0
        day1 = day0 + _NS_PER_DAY
        assert guard.evaluate_equity(9_600.0, day1) is None
        # 5.5% intraday drop from 9_600 -> 9_072 trips max_daily_loss_pct
        trip = guard.evaluate_equity(9_072.0, day1 + _NS_PER_HOUR)
        assert trip is not None
        assert trip.reason == "max_daily_loss_pct"

        # USD limit trips independently when pct limit is looser
        guard_usd = RiskGuard(RiskLimits(max_daily_loss_usd=250.0))
        assert guard_usd.evaluate_equity(100_000.0, day0) is None
        trip_usd = guard_usd.evaluate_equity(99_700.0, day0 + _NS_PER_HOUR)
        assert trip_usd is not None
        assert trip_usd.reason == "max_daily_loss_usd"

    def test_order_notional_gross_leverage_and_reduce_only_bypass(self) -> None:
        guard = RiskGuard(
            RiskLimits(max_order_notional_usd=5_000.0, max_gross_leverage=1.5)
        )
        # Fat-finger notional cap
        notional_block = guard.check_new_order(
            order_notional=6_000.0, current_gross_notional=0.0, equity=100_000.0
        )
        assert notional_block is not None and notional_block.startswith("max_order_notional_usd")

        # Within notional cap, exceeds gross leverage (12k + 4k = 16k > 15k)
        lev_block = guard.check_new_order(
            order_notional=4_000.0, current_gross_notional=12_000.0, equity=10_000.0
        )
        assert lev_block is not None and lev_block.startswith("max_gross_leverage")

        # Within both caps
        assert (
            guard.check_new_order(
                order_notional=2_000.0, current_gross_notional=12_000.0, equity=10_000.0
            )
            is None
        )
        # Reduce-only ALWAYS passes even when oversized or tripped
        guard_trip = RiskGuard(RiskLimits(max_drawdown_pct=0.05))
        guard_trip.evaluate_equity(10_000.0, _NS_PER_DAY)
        guard_trip.evaluate_equity(9_000.0, _NS_PER_DAY + _NS_PER_HOUR)
        assert guard_trip.is_tripped
        assert (
            guard_trip.check_new_order(
                order_notional=50_000.0,
                current_gross_notional=50_000.0,
                equity=9_000.0,
                is_reduce_only=True,
            )
            is None
        )
        trip_block = guard_trip.check_new_order(
            order_notional=100.0,
            current_gross_notional=0.0,
            equity=9_000.0,
            is_reduce_only=False,
        )
        assert trip_block is not None and trip_block.startswith("risk_breaker_tripped:max_drawdown")

    def test_consecutive_rejections_and_persistence_round_trip(self) -> None:
        guard = RiskGuard(RiskLimits(max_consecutive_rejections=3))
        assert guard.on_order_rejected(ts_event=1_000, reason="insufficient_margin") is None
        assert guard.on_order_rejected(ts_event=2_000, reason="insufficient_margin") is None
        # Accepted order resets streak
        guard.on_order_accepted()
        assert guard.consecutive_rejections == 0

        assert guard.on_order_rejected(ts_event=3_000, reason="err1") is None
        assert guard.on_order_rejected(ts_event=4_000, reason="err2") is None
        trip = guard.on_order_rejected(ts_event=5_000, reason="err3")
        assert trip is not None
        assert trip.reason == "max_consecutive_rejections"
        assert guard.is_tripped

        # Persist and restore into a fresh guard
        payload = guard.to_dict()
        restored = RiskGuard(RiskLimits(max_consecutive_rejections=3))
        restored.load_from_dict(payload)
        assert restored.is_tripped
        assert restored.trip_record is not None
        assert restored.trip_record.reason == "max_consecutive_rejections"
        assert restored.consecutive_rejections == 3


class TestStrategyRiskIntegration:
    def test_mode_a_fat_finger_blocks_entries_and_gross_leverage_gates(self) -> None:
        strat = _simple_long_strategy("fat_finger", size=0.5)

        compiled = strat.compile(
            instruments={"BTC": _BTC_IID},
            timeframe="1h",
            risk_limits=RiskLimits(max_order_notional_usd=1_000.0),
        )
        events: list[tuple[str, dict[str, Any]]] = []
        compiled.naughty_set_risk_callback(lambda ev, fields: events.append((ev, fields)))
        assert (
            compiled.naughty_check_new_order(
                "BTC", order_notional=5_000.0, current_gross_notional=0.0, equity=10_000.0
            )
            is False
        )
        assert compiled.naughty_diagnostics()["risk_blocks"] == 1
        assert any(ev == "risk_order_blocked" for ev, _ in events)

        # Gross leverage gate blocks when current_gross + order_notional > equity * lev
        compiled_lev = strat.compile(
            instruments={"BTC": _BTC_IID},
            timeframe="1h",
            risk_limits=RiskLimits(max_gross_leverage=1.0),
        )
        assert (
            compiled_lev.naughty_check_new_order(
                "BTC", order_notional=4_000.0, current_gross_notional=7_000.0, equity=10_000.0
            )
            is False
        )
        assert (
            compiled_lev.naughty_check_new_order(
                "BTC", order_notional=2_000.0, current_gross_notional=7_000.0, equity=10_000.0
            )
            is True
        )

    def test_risk_trip_triggers_flatten_and_stop_callback_without_double_flatten(self) -> None:
        strat = _simple_long_strategy("trip_stop")
        compiled = strat.compile(
            instruments={"BTC": _BTC_IID},
            timeframe="1h",
            risk_limits=RiskLimits(
                max_drawdown_pct=0.10,
                on_trip=RiskOnTrip.FLATTEN_AND_HALT,
                stop_on_trip=True,
            ),
            flatten_on_stop=True,
        )
        events: list[tuple[str, dict[str, Any]]] = []
        stopped = {"called": 0}
        compiled.naughty_set_risk_callback(lambda ev, fields: events.append((ev, fields)))
        compiled.naughty_set_stop_callback(
            lambda: stopped.__setitem__("called", stopped["called"] + 1)
        )

        # First equity sets HWM; second drops 15% -> trips breaker, flattens, calls stop_callback
        assert compiled.naughty_evaluate_risk_equity(10_000.0, _NS_PER_DAY) is None
        trip = compiled.naughty_evaluate_risk_equity(8_500.0, _NS_PER_DAY + _NS_PER_HOUR)
        assert trip is not None
        assert trip.reason == "max_drawdown"
        assert stopped["called"] == 1
        assert compiled.naughty_can_open_positions() is False
        assert compiled.naughty_diagnostics()["emergency_flattens"] == 1
        assert any(ev == "risk_breaker_tripped" for ev, _ in events)
        assert any(ev == "emergency_flatten" for ev, _ in events)

        # Calling on_stop() afterward must NOT double-flatten since _flatten_halted is already True
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(type(compiled), "clock", property(lambda _self: None))
            compiled.on_stop()
        assert compiled.naughty_diagnostics()["emergency_flattens"] == 1

    def test_on_stop_consumes_flatten_request_even_without_flatten_on_stop(
        self, tmp_path: Path
    ) -> None:
        strat = _simple_long_strategy("req_flatten")
        compiled = strat.compile(
            instruments={"BTC": _BTC_IID}, timeframe="1h", flatten_on_stop=False
        )
        write_flatten_request(tmp_path, reason="operator_emergency")
        assert has_flatten_request(tmp_path)
        compiled.naughty_set_flatten_request_checker(lambda: consume_flatten_request(tmp_path))

        events: list[tuple[str, dict[str, Any]]] = []
        compiled.naughty_set_risk_callback(lambda ev, fields: events.append((ev, fields)))

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(type(compiled), "clock", property(lambda _self: None))
            compiled.on_stop()
        assert not has_flatten_request(tmp_path)
        assert compiled.flattened_on_stop is True
        assert compiled.naughty_diagnostics()["emergency_flattens"] == 1
        flatten_ev = [f for ev, f in events if ev == "emergency_flatten"]
        assert flatten_ev and flatten_ev[0]["reason"] == "operator_emergency"

    def test_strategy_on_save_on_load_persists_risk_guard_state(self) -> None:
        strat = _simple_long_strategy("persist_risk")
        c1 = strat.compile(
            instruments={"BTC": _BTC_IID},
            timeframe="1h",
            risk_limits=RiskLimits(max_drawdown_pct=0.05),
        )
        c1.naughty_evaluate_risk_equity(10_000.0, _NS_PER_DAY)
        c1.naughty_evaluate_risk_equity(9_000.0, _NS_PER_DAY + _NS_PER_HOUR)
        assert c1._risk_guard is not None and c1._risk_guard.is_tripped is True

        saved = c1.on_save()
        c2 = strat.compile(
            instruments={"BTC": _BTC_IID},
            timeframe="1h",
            risk_limits=RiskLimits(max_drawdown_pct=0.05),
        )
        c2.on_load(saved)
        assert c2._risk_guard is not None
        assert c2._risk_guard.is_tripped is True
        assert c2._risk_guard.trip_record is not None
        assert c2._risk_guard.trip_record.reason == "max_drawdown"
        assert c2.naughty_can_open_positions() is False


# =============================================================================
# 2. Emergency Flatten, Service & CLI
# =============================================================================


class TestEmergencyFlattenAndCli:
    def test_flatten_request_atomic_helpers(self, tmp_path: Path) -> None:
        assert not has_flatten_request(tmp_path)
        assert consume_flatten_request(tmp_path) is None

        req_path = write_flatten_request(tmp_path, reason="panic_button")
        assert req_path == tmp_path / FLATTEN_REQUEST_FILENAME
        assert has_flatten_request(tmp_path)

        payload = consume_flatten_request(tmp_path)
        assert payload is not None
        assert payload["reason"] == "panic_button"
        assert not has_flatten_request(tmp_path)
        assert consume_flatten_request(tmp_path) is None

    def test_build_service_exec_start_serializes_risk_and_allocation_flags(
        self, tmp_path: Path
    ) -> None:
        cmd = build_service_exec_start(
            mode="live",
            target="strategies/demo.py:strat",
            state_dir=tmp_path,
            name="demo-live",
            risk_limits=RiskLimits(
                max_drawdown_pct=0.12,
                max_daily_loss_pct=0.04,
                max_daily_loss_usd=500.0,
                max_order_notional_usd=2500.0,
                max_gross_leverage=2.0,
                max_consecutive_rejections=4,
                on_trip=RiskOnTrip.HALT,
                stop_on_trip=True,
            ),
            flatten_on_stop=True,
            allocated_capital=25_000.0,
            isolate_positions=True,
            confirm_live=True,
        )
        assert "--flatten-on-stop" in cmd
        assert "--max-drawdown-pct 0.12" in cmd
        assert "--max-daily-loss-pct 0.04" in cmd
        assert "--max-daily-loss-usd 500.0" in cmd
        assert "--max-order-notional-usd 2500.0" in cmd
        assert "--max-gross-leverage 2.0" in cmd
        assert "--max-consecutive-rejections 4" in cmd
        assert "--risk-on-trip halt" in cmd
        assert "--stop-on-trip" in cmd
        assert "--allocated-capital 25000.0" in cmd
        assert "--isolate-positions" in cmd

    def test_flatten_run_active_systemd_and_stopped_with_open_positions(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        # Case A: active systemd service that consumes .flatten_request on stop
        active_dir = tmp_path / "active_run"
        active_dir.mkdir()
        save_run_manifest(
            active_dir,
            RunManifest(
                name="active-run",
                mode="live",
                strategy_name="demo",
                target="demo:strat",
                timeframe="1h",
                symbols=("BTC",),
                state_dir=str(active_dir),
                unit_name="naughty-active-run.service",
            ),
        )
        unit_dir = tmp_path / "systemd"
        unit_dir.mkdir()
        (unit_dir / "naughty-active-run.service").write_text("[Unit]\nDescription=test\n")

        state = {"active": True}

        def fake_runner(argv: Sequence[str]) -> CommandResult:
            cmd = [str(x) for x in argv]
            if cmd[2:3] == ["is-active"]:
                return (
                    CommandResult(0, stdout="active\n")
                    if state["active"]
                    else CommandResult(3, stdout="inactive\n")
                )
            if cmd[2:3] == ["stop"]:
                # Simulate running NaughtyStrategy.on_stop() consuming .flatten_request
                assert has_flatten_request(active_dir)
                consume_flatten_request(active_dir)
                state["active"] = False
                return CommandResult(0)
            return CommandResult(0)

        res = flatten_run(
            active_dir,
            reason="operator_test",
            systemd_dir=unit_dir,
            command_runner=fake_runner,
        )
        assert res.flattened is True
        assert res.stopped_via == "systemd"
        assert res.status == RunStatus.STOPPED
        assert not has_flatten_request(active_dir)

        # Case B: already-stopped run with an open position in ledger.db
        stopped_dir = tmp_path / "stopped_run"
        stopped_dir.mkdir()
        save_run_manifest(
            stopped_dir,
            RunManifest(
                name="stopped-run",
                mode="live",
                strategy_name="demo",
                target="demo:strat",
                timeframe="1h",
                symbols=("BTC",),
                state_dir=str(stopped_dir),
            ),
        )
        with LiveLedger(stopped_dir / LEDGER_FILENAME) as ledger:
            start_ledger_session(ledger, "stopped-run", 10_000.0, _NS_PER_DAY, mode="live")
            upsert_open_position(
                ledger,
                "pos-1",
                "BTC",
                0.25,
                50_000.0,
                0.0,
                1.0,
                _NS_PER_DAY,
                _NS_PER_DAY + _NS_PER_HOUR,
                mark_px=50_100.0,
            )

        res_stopped = flatten_run(stopped_dir)
        assert res_stopped.flattened is False
        assert res_stopped.stopped_via == "not_running"
        assert res_stopped.ledger_open_positions == 1
        assert not has_flatten_request(stopped_dir)

        # CLI `naughty flatten <state_dir> --json` returns exit code 1 when stopped with open pos
        rc = cli_main(["flatten", str(stopped_dir), "--json"])
        assert rc == 1
        out = json.loads(capsys.readouterr().out)
        assert out["stopped_via"] == "not_running"
        assert out["ledger_open_positions"] == 1

        # CLI `naughty stop <state_dir> --flatten --json` succeeds cleanly on already-stopped run
        rc_stop = cli_main(["stop", str(stopped_dir), "--flatten", "--json"])
        assert rc_stop == 0
        out_stop = json.loads(capsys.readouterr().out)
        assert out_stop["stopped_via"] == "already_stopped"
        assert out_stop["flatten_requested"] is False

    def test_stop_run_flatten_flag_cleans_up_when_already_stopped(self, tmp_path: Path) -> None:
        save_run_manifest(
            tmp_path,
            RunManifest(
                name="idle",
                mode="paper",
                strategy_name="demo",
                target="demo:strat",
                timeframe="1h",
                symbols=("BTC",),
                state_dir=str(tmp_path),
            ),
        )
        res = stop_run(tmp_path, flatten=True)
        assert res.stopped_via == "already_stopped"
        assert res.flatten_requested is False
        assert not has_flatten_request(tmp_path)


# =============================================================================
# 3. Checkpoint Integrity & SQLite Ledger Migration
# =============================================================================


class TestCheckpointIntegrityAndMigration:
    def test_plan_fingerprint_detects_strategy_edits(self) -> None:
        s1 = _simple_long_strategy("alpha", ema_period=3)
        s1_same = _simple_long_strategy("alpha", ema_period=3)
        s2_edited = _simple_long_strategy("alpha", ema_period=5)

        c1 = s1.compile(instruments={"BTC": _BTC_IID}, timeframe="1h")
        c1_same = s1_same.compile(instruments={"BTC": _BTC_IID}, timeframe="1h")
        c2_edited = s2_edited.compile(instruments={"BTC": _BTC_IID}, timeframe="1h")
        c1_diff_tf = s1.compile(instruments={"BTC": _BTC_IID}, timeframe="4h")

        assert c1.naughty_plan_fingerprint() == c1_same.naughty_plan_fingerprint()
        assert c1.naughty_plan_fingerprint() != c2_edited.naughty_plan_fingerprint()
        assert c1.naughty_plan_fingerprint() != c1_diff_tf.naughty_plan_fingerprint()

    def test_compiled_checkpoint_rejects_version_name_tf_hash_and_shape_drift(self) -> None:
        s1 = _simple_long_strategy("alpha", ema_period=3)
        c1 = s1.compile(instruments={"BTC": _BTC_IID}, timeframe="1h")
        saved = c1.on_save()
        key = next(iter(saved))
        payload = json.loads(saved[key].decode("utf-8"))
        assert payload["version"] == STRATEGY_STATE_VERSION
        assert payload["plan_hash"] == c1.naughty_plan_fingerprint()

        # 1) Wrong version rejected
        bad_ver = {key: json.dumps({**payload, "version": 99}).encode("utf-8")}
        with pytest.raises(CheckpointCompatibilityError, match="version"):
            c1.on_load(bad_ver)

        # 2) Strategy rename rejected
        c_renamed = _simple_long_strategy("beta", ema_period=3).compile(
            instruments={"BTC": _BTC_IID}, timeframe="1h"
        )
        with pytest.raises(CheckpointCompatibilityError, match="strategy_name"):
            c_renamed.on_load(saved)

        # 3) Timeframe drift rejected
        c_tf = s1.compile(instruments={"BTC": _BTC_IID}, timeframe="4h")
        with pytest.raises(CheckpointCompatibilityError, match="timeframe"):
            c_tf.on_load(saved)

        # 4) Edited strategy (AST/slot plan hash drift) rejected WITHOUT mutating target tape
        c_edited = _simple_long_strategy("alpha", ema_period=7).compile(
            instruments={"BTC": _BTC_IID}, timeframe="1h"
        )
        c_edited._tape.prev_close[0, 0] = 12_345.0
        with pytest.raises(CheckpointCompatibilityError, match="plan_hash"):
            c_edited.on_load(saved)
        assert c_edited._tape.prev_close[0, 0] == pytest.approx(12_345.0)

        # 5) Corrupted 2D array shape rejected (previously silently skipped by _load_2d_array)
        bad_shape_payload = json.loads(saved[key].decode("utf-8"))
        bad_shape_payload["prev_close"] = [[1.0, 2.0, 3.0]]  # wrong shape
        bad_shape_state = {key: json.dumps(bad_shape_payload).encode("utf-8")}
        with pytest.raises(CheckpointCompatibilityError, match="prev_close"):
            c1.on_load(bad_shape_state)

    def test_live_state_envelope_validates_metadata(self, tmp_path: Path) -> None:
        state_path = tmp_path / "strategy_state.json"
        compiled = _simple_long_strategy("strat_a").compile(
            instruments={"BTC": _BTC_IID}, timeframe="1h"
        )
        fp = compiled.naughty_plan_fingerprint()
        save_envelope_state(state_path, compiled)

        raw, fl = load_envelope_state(
            state_path,
            expected_strategy_name="strat_a",
            expected_timeframe="1h",
            expected_plan_hash=fp,
        )
        assert raw is not None and "naughty_state_v1" in raw
        assert fl is None

        with pytest.raises(CheckpointCompatibilityError, match="strategy_name"):
            load_envelope_state(state_path, expected_strategy_name="strat_b")
        with pytest.raises(CheckpointCompatibilityError, match="timeframe"):
            load_envelope_state(state_path, expected_timeframe="4h")
        with pytest.raises(CheckpointCompatibilityError, match="plan_hash"):
            load_envelope_state(state_path, expected_plan_hash="deadbeef")

    def test_ledger_schema_v1_migrates_to_v2_preserving_data(self, tmp_path: Path) -> None:
        db_path = tmp_path / LEDGER_FILENAME
        t0 = 1_700_000_000 * _NS_PER_SEC
        # Create a genuine v1 ledger.db by seeding a fresh ledger, dropping capital_flows,
        # and setting PRAGMA user_version = 1.
        with LiveLedger(db_path) as seed:
            start_ledger_session(seed, "v1-sess", 50_000.0, t0, mode="live")
            seed.record_equity_snapshot(ts_event=t0, equity=50_000.0)
        with sqlite3.connect(str(db_path)) as conn:
            conn.execute("DROP TABLE capital_flows")
            conn.execute("PRAGMA user_version = 1")
            conn.commit()

        # Opening with LiveLedger must migrate v1 -> v2 cleanly and preserve v1 rows
        with LiveLedger(db_path) as ledger:
            ledger.record_capital_flow(ts_event=t0 + _NS_PER_HOUR, amount=5_000.0, note="deposit")

        with sqlite3.connect(str(db_path)) as conn:
            assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == LEDGER_SCHEMA_VERSION

        with LiveLedgerReader(db_path) as reader:
            report = reader.query_report()
            assert report.meta is not None
            assert report.meta.run_name == "v1-sess"
            assert report.meta.initial_capital == pytest.approx(50_000.0)
            assert report.summary.net_capital_flows == pytest.approx(5_000.0)
            assert len(report.capital_flows) == 1

        # Future unsupported schema version still fails loudly
        future_db = tmp_path / "future.db"
        with sqlite3.connect(str(future_db)) as conn:
            conn.execute("PRAGMA user_version = 99")
            conn.commit()
        with pytest.raises(RuntimeError, match=r"Unsupported ledger\.db schema version"):
            LiveLedger(future_db)


# =============================================================================
# 4. Live Funding Attribution, Capital Flows & Shared-Account Isolation
# =============================================================================


class TestLiveFundingAndSharedAccount:
    def test_live_observer_records_funding_without_double_counting_equity(
        self, tmp_path: Path
    ) -> None:
        db_live = tmp_path / "live_ledger.db"
        db_paper = tmp_path / "paper_ledger.db"
        t0 = 1_700_000_000 * _NS_PER_SEC

        def _fake_strategy(eq: float) -> Any:
            return SimpleNamespace(
                _valuation=SimpleNamespace(
                    allocated_capital=None,
                    compute_portfolio_equity=lambda **_kw: eq,
                ),
                portfolio=None,
                cache=None,
                _tape=None,
                _precomp=None,
            )

        # Live mode: add_funding_to_equity=False (exchange equity already includes funding)
        fsm_live = FundingLedgerFSM()
        with LiveLedger(db_live) as ledger:
            start_ledger_session(ledger, "live-1", 10_000.0, t0, mode="live")
            rec = fsm_live.settle(
                ts_event=t0 + _NS_PER_HOUR,
                symbol="BTC",
                rate=0.0001,
                mark_price=50_000.0,
                current_qty={"BTC": 1.0},
            )
            assert rec is not None
            ledger.record_funding(rec)
            obs = LiveLedgerObserver(
                ledger, symbol_by_inst_id={}, funding_ledger=fsm_live, add_funding_to_equity=False
            )
            obs._snapshot_equity(_fake_strategy(9_995.0), t0 + _NS_PER_HOUR)

        with LiveLedgerReader(db_live) as reader:
            rep = reader.query_report()
            assert rep.summary.funding_pnl == pytest.approx(-5.0)
            assert rep.equity_snapshots[-1].equity == pytest.approx(9_995.0)
            assert rep.equity_snapshots[-1].funding_pnl == pytest.approx(-5.0)

        # Paper mode: add_funding_to_equity=True (paper simulator does not deduct funding from cash)
        fsm_paper = FundingLedgerFSM()
        with LiveLedger(db_paper) as ledger:
            start_ledger_session(ledger, "paper-1", 10_000.0, t0, mode="paper")
            rec_p = fsm_paper.settle(
                ts_event=t0 + _NS_PER_HOUR,
                symbol="BTC",
                rate=0.0001,
                mark_price=50_000.0,
                current_qty={"BTC": 1.0},
            )
            assert rec_p is not None
            ledger.record_funding(rec_p)
            obs_p = LiveLedgerObserver(
                ledger, symbol_by_inst_id={}, funding_ledger=fsm_paper, add_funding_to_equity=True
            )
            obs_p._snapshot_equity(_fake_strategy(10_000.0), t0 + _NS_PER_HOUR)

        with LiveLedgerReader(db_paper) as reader:
            rep_p = reader.query_report()
            assert rep_p.summary.funding_pnl == pytest.approx(-5.0)
            assert rep_p.equity_snapshots[-1].equity == pytest.approx(9_995.0)

    def test_seed_initial_capital_and_flow_adjusted_drawdown_and_report(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / LEDGER_FILENAME
        t0 = 1_700_000_000 * _NS_PER_SEC
        with LiveLedger(db_path) as ledger:
            start_ledger_session(ledger, "live-flows", 0.0, t0, mode="live")
            assert ledger.seed_initial_capital(20_000.0) is True
            # Second call does not overwrite already-seeded initial_capital
            assert ledger.seed_initial_capital(99_999.0) is False

            ledger.record_equity_snapshot(ts_event=t0, equity=20_000.0)
            # External withdrawal of $5,000 -> equity drops to $15,000, NOT a 25% trading drawdown!
            ledger.record_capital_flow(ts_event=t0 + _NS_PER_HOUR, amount=-5_000.0, note="withdraw")
            ledger.record_equity_snapshot(ts_event=t0 + _NS_PER_HOUR, equity=15_000.0)

        with LiveLedgerReader(db_path) as reader:
            rep = reader.query_report()
            assert rep.meta is not None
            assert rep.meta.initial_capital == pytest.approx(20_000.0)
            assert rep.summary.net_capital_flows == pytest.approx(-5_000.0)
            assert rep.summary.max_drawdown == pytest.approx(0.0, abs=1e-9)

        run_rep = build_run_report(tmp_path)
        rendered = format_run_report(run_rep, color=False)
        assert "Capital Flows" in rendered

    def test_valuation_allocated_capital_and_foreign_position_isolation(self) -> None:
        btc_id = InstrumentId.from_str(_BTC_IID)
        sol_id = InstrumentId.from_str(_SOL_IID)

        strat_pos = SimpleNamespace(
            id="POS-BTC",
            instrument_id=btc_id,
            strategy_id="STRAT-1",
            signed_qty=0.1,
            avg_px_open=50_000.0,
        )
        foreign_pos = SimpleNamespace(
            id="POS-SOL",
            instrument_id=sol_id,
            strategy_id="OTHER-STRAT",
            signed_qty=100.0,
            avg_px_open=200.0,
        )

        class _FakePrice:
            def __init__(self, v: float) -> None:
                self._v = v

            def as_double(self) -> float:
                return self._v

        class _FakeCache:
            def positions_open(
                self, *, instrument_id: Any = None, strategy_id: Any = None
            ) -> list[Any]:
                items = [strat_pos, foreign_pos]
                if strategy_id is not None:
                    items = [p for p in items if p.strategy_id == strategy_id]
                if instrument_id is not None:
                    items = [p for p in items if p.instrument_id == instrument_id]
                return items

            def price(self, inst_id: Any, _pt: Any) -> Any:
                return _FakePrice(52_000.0) if inst_id == btc_id else _FakePrice(210.0)

            def instrument(self, _inst_id: Any) -> Any:
                return None

        class _FakePortfolio:
            def net_position(self, inst_id: Any) -> float:
                return 0.1 if inst_id == btc_id else 100.0

            def unrealized_pnl(self, inst_id: Any) -> Any:
                return _FakePrice(200.0) if inst_id == btc_id else _FakePrice(1_000.0)

        val = _PortfolioValuation(
            inst_map={"BTC": btc_id},
            tradable_symbols=("BTC",),
            tradable_inst_ids=(btc_id,),
            venues=(Venue("HYPERLIQUID"),),
            allocated_capital=10_000.0,
            isolate_positions=True,
            strategy_id="STRAT-1",
        )
        cache = _FakeCache()
        portfolio = _FakePortfolio()

        # Foreign position detected
        foreign = val.detect_foreign_positions(cache=cache)
        assert len(foreign) == 1
        assert foreign[0]["instrument_id"] == _SOL_IID

        # Strategy-only gross notional ignores foreign SOL ($21,000) and only counts BTC ($5,200)
        gross = val.current_gross_notional(portfolio=portfolio, cache=cache)
        assert gross == pytest.approx(5_200.0)

        # Allocated equity = 10_000 + realized(300) + funding(-20) + unrealized(+200) = 10_480
        # Completely independent of foreign SOL position or shared account balance!
        val.record_strategy_realized_pnl(300.0)
        val.set_strategy_funding_pnl(-20.0)
        eq = val.compute_portfolio_equity(portfolio=portfolio, cache=cache, is_live=True)
        assert eq == pytest.approx(10_480.0)


# =============================================================================
# 5. Review Hardening Regressions (8 fixes)
# =============================================================================


class TestReviewHardeningRegressions:
    def test_flatten_run_unconfirmed_when_open_ledger_positions_remain(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        state_dir = tmp_path / "open-pos-run"
        state_dir.mkdir()
        t0 = 1_700_000_000 * _NS_PER_SEC
        with LiveLedger(state_dir / "ledger.db") as ledger:
            start_ledger_session(ledger, "open-pos-run", 10_000.0, t0, mode="live")
            upsert_open_position(
                ledger,
                "POS-1",
                "BTC",
                1.0,
                50_000.0,
                0.0,
                0.0,
                t0,
                t0,
            )

        def _fake_stop_run(
            _target: Any,
            *,
            clean: bool = False,
            timeout_s: float = 15.0,
            flatten: bool = False,
            flatten_reason: str = "cli_stop",
        ) -> StopResult:
            del clean, timeout_s, flatten_reason
            consume_flatten_request(state_dir)
            return StopResult(
                name="open-pos-run",
                state_dir=state_dir,
                previous_status=RunStatus.RUNNING,
                status=RunStatus.STOPPED,
                stopped_via="sigterm",
                pid=99999,
                unit_name=None,
                cleaned=False,
                removed_unit_path=None,
                flatten_requested=flatten,
            )

        monkeypatch.setattr(sys.modules["naughty.live.service"], "stop_run", _fake_stop_run)
        res = flatten_run(state_dir)
        assert res.ledger_open_positions == 1
        assert res.flattened is False

    def test_mode_a_resting_entry_notional_counts_toward_gross_leverage(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        strat = (
            nt.Strategy("resting_lev")
            .long(enter=nt.close > 0.0, exit=nt.close < 0.0)
            .size(pct_equity=0.5, max_gross=2.0)
        )
        compiled = strat.compile(
            instruments={"BTC": _BTC_IID, "SOL": _SOL_IID},
            timeframe="1h",
            risk_limits=RiskLimits(max_gross_leverage=1.0),
        )
        cid = ClientOrderId("O-REST-1")
        compiled._lifecycles[0].ctx.state = LifecycleState.ENTRY_WORKING
        compiled._lifecycles[0].ctx.entry_order_id = cid

        fake_order = SimpleNamespace(
            is_closed=False,
            is_reduce_only=False,
            leaves_qty=1.0,
            quantity=1.0,
            price=SimpleNamespace(as_double=lambda: 9_000.0),
            trigger_price=None,
        )
        fake_meta = SimpleNamespace(multiplier=1.0, is_inverse=False)

        monkeypatch.setattr(
            type(compiled._valuation),
            "get_inst_meta",
            lambda _self, _idx, _cache: fake_meta,
        )
        fake_cache = SimpleNamespace(order=lambda c: fake_order if c == cid else None)
        monkeypatch.setattr(type(compiled), "cache", property(lambda _self: fake_cache))
        resting = compiled._mode_a._resting_entry_notional(compiled._precomp)
        assert resting == pytest.approx(9_000.0)
        # Skipping idx=0 avoids double-counting same-bar entries
        assert compiled._mode_a._resting_entry_notional(
            compiled._precomp, skip_idxs={0}
        ) == pytest.approx(0.0)

    def test_risk_halt_cancels_resting_entry_orders(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        strat = (
            nt.Strategy("halt_cancel")
            .long(enter=nt.close > 0.0, exit=nt.close < 0.0)
            .size(pct_equity=0.5)
        )
        compiled = strat.compile(
            instruments={"BTC": _BTC_IID},
            timeframe="1h",
            risk_limits=RiskLimits(max_drawdown_pct=0.05, on_trip="halt"),
        )
        cid = ClientOrderId("O-ENTRY-HALT")
        compiled._lifecycles[0].ctx.state = LifecycleState.ENTRY_WORKING
        compiled._lifecycles[0].ctx.entry_order_id = cid

        canceled: list[Any] = []
        monkeypatch.setattr(
            type(compiled._mode_a),
            "cancel_lifecycle_orders",
            lambda _self, lctx, **_kw: canceled.append(lctx.entry_order_id),
        )
        compiled.naughty_evaluate_risk_equity(10_000.0, ts_event=1_000)
        trip = compiled.naughty_evaluate_risk_equity(9_000.0, ts_event=2_000)
        assert trip is not None
        assert cid in canceled

    def test_mode_b_allows_reduce_only_exit_during_risk_halt(self) -> None:
        rg = RiskGuard(RiskLimits(max_drawdown_pct=0.05, on_trip="halt"))
        rg.evaluate_equity(10_000.0, ts_event=1_000)
        assert rg.evaluate_equity(9_000.0, ts_event=2_000) is not None
        assert rg.is_tripped is True
        # Reduce-only exit orders remain permitted even while halted; new opens are blocked
        assert (
            rg.check_new_order(
                order_notional=5_000.0,
                current_gross_notional=5_000.0,
                equity=9_000.0,
                is_reduce_only=True,
            )
            is None
        )
        assert (
            rg.check_new_order(
                order_notional=1_000.0,
                current_gross_notional=0.0,
                equity=9_000.0,
                is_reduce_only=False,
            )
            is not None
        )

    def test_live_capital_flow_ignores_funding_before_cash_update(self, tmp_path: Path) -> None:
        db_path = tmp_path / "cf_funding.db"
        t0 = 1_700_000_000 * _NS_PER_SEC
        cash_box = [10_000.0]
        fsm = FundingLedgerFSM()
        with LiveLedger(db_path) as ledger:
            start_ledger_session(ledger, "cf-fund", 10_000.0, t0, mode="live")
            actor_stub: Any = SimpleNamespace(
                _mode="live",
                _capital_flow=_CapitalFlowTracker(),
                _record_event=lambda *_a, **_kw: None,
            )
            fake_val = SimpleNamespace(
                allocated_capital=None,
                compute_account_cash_balance=lambda **_kw: cash_box[0],
            )
            fake_strat = SimpleNamespace(
                portfolio=None,
                cache=None,
                naughty_notify_capital_flow=lambda _amt, **_kw: None,
            )
            # First snapshot seeds baseline cash = 10_000, funding = 0
            _LiveAuxBridgeActor._detect_live_capital_flow(
                actor_stub,
                compiled=fake_strat,
                valuation=fake_val,
                ledger=ledger,
                eff_eq=10_000.0,
                ts_event=t0,
            )
            # Funding settlement attributed (-50) BEFORE venue cash updates (still 10_000)
            rec = fsm.settle(
                ts_event=t0 + _NS_PER_HOUR,
                symbol="BTC",
                rate=0.001,
                mark_price=50_000.0,
                current_qty={"BTC": 1.0},
            )
            assert rec is not None
            ledger.record_funding(rec)
            _LiveAuxBridgeActor._detect_live_capital_flow(
                actor_stub,
                compiled=fake_strat,
                valuation=fake_val,
                ledger=ledger,
                eff_eq=10_000.0,
                ts_event=t0 + _NS_PER_HOUR,
            )
            # Venue cash now reflects the -50 funding settlement (cash = 9_950)
            cash_box[0] = 9_950.0
            _LiveAuxBridgeActor._detect_live_capital_flow(
                actor_stub,
                compiled=fake_strat,
                valuation=fake_val,
                ledger=ledger,
                eff_eq=9_950.0,
                ts_event=t0 + 2 * _NS_PER_HOUR,
            )

        with LiveLedgerReader(db_path) as reader:
            report = reader.query_report()
            assert report.capital_flows == ()
            assert report.summary.net_capital_flows == pytest.approx(0.0)

    def test_allocated_capital_tracks_partial_exit_realized_pnl_deltas(self) -> None:
        strat = (
            nt.Strategy("partial_rpnl")
            .long(enter=nt.close > 0.0, exit=nt.close < 0.0)
            .size(pct_equity=0.5)
        )
        compiled = strat.compile(
            instruments={"BTC": _BTC_IID},
            timeframe="1h",
            allocated_capital=10_000.0,
        )
        # Entry commission realized on open (-5), then partial exit (+100 cumulative),
        # then final close (+250 cumulative). Net strategy realized PnL must be +250 (not +350).
        compiled._record_position_realized_pnl_delta(
            SimpleNamespace(position_id="P-1", realized_pnl=-5.0), closed=False
        )
        assert compiled._valuation.strategy_realized_pnl == pytest.approx(-5.0)
        compiled._record_position_realized_pnl_delta(
            SimpleNamespace(position_id="P-1", realized_pnl=100.0), closed=False
        )
        assert compiled._valuation.strategy_realized_pnl == pytest.approx(100.0)
        compiled._record_position_realized_pnl_delta(
            SimpleNamespace(position_id="P-1", realized_pnl=250.0), closed=True
        )
        assert compiled._valuation.strategy_realized_pnl == pytest.approx(250.0)
        assert "P-1" not in compiled._pos_realized_pnl_seen

    def test_mode_b_rebalancer_leg_state_remaps_on_symbol_reorder(self) -> None:
        old_fsm = RebalancerFSM(num_legs=2, cooldown_policy=StopCooldown.NEXT_REBALANCE)
        old_fsm.ctx.legs[0].rebalance_px = 50_000.0  # BTC
        old_fsm.ctx.legs[1].rebalance_px = 3_000.0  # ETH
        old_fsm.ctx.pending_p2_targets = [(0, 0.4), (1, 0.6)]
        raw = old_fsm.ctx.to_dict()

        # Reordered universe: [ETH, BTC] -> lane_map = (1, 0)
        new_fsm = RebalancerFSM(num_legs=2, cooldown_policy=StopCooldown.NEXT_REBALANCE)
        new_fsm.ctx.load_from_dict(raw, lane_map=(1, 0))
        assert new_fsm.ctx.legs[0].rebalance_px == pytest.approx(3_000.0)  # ETH
        assert new_fsm.ctx.legs[1].rebalance_px == pytest.approx(50_000.0)  # BTC
        assert new_fsm.ctx.pending_p2_targets == [(1, 0.4), (0, 0.6)]

    def test_plan_fingerprint_changes_on_stop_rule_kind_change(self) -> None:
        strat_pct = (
            nt.Strategy("stop_kind_fp")
            .long(enter=nt.close > 0.0, exit=nt.close < 0.0)
            .stop_loss(pct=0.02)
            .size(pct_equity=0.5)
        )
        strat_offset = (
            nt.Strategy("stop_kind_fp")
            .long(enter=nt.close > 0.0, exit=nt.close < 0.0)
            .stop_loss(offset=0.02)
            .size(pct_equity=0.5)
        )
        c1 = strat_pct.compile(instruments={"BTC": _BTC_IID}, timeframe="1h")
        c2 = strat_offset.compile(instruments={"BTC": _BTC_IID}, timeframe="1h")
        assert c1.naughty_plan_fingerprint() != c2.naughty_plan_fingerprint()

