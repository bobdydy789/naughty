"""Live and paper runners (``nt.paper()`` and ``nt.live()``) on NautilusTrader v2 ``LiveNode``.

Design invariants:
- ZERO implicit state machine: runtime subscriptions, funding settlement, and snapshots use
  frozen ``slots=True`` dataclasses (``LiveResult``, ``LiveSubscriptionPlan``,
  ``FundingLedgerFSM``) with explicit atomic temp-file-then-``os.replace`` JSON state
  persistence, an exclusive advisory ``.lock`` guard, and structured JSONL logs.
- Capability-driven subscriptions: ``_LiveAuxBridgeActor`` (a ``DataActor``) subscribes only
  to the market data feeds (quotes, trades, mark/index prices, funding rates, native Rust WS
  ``HyperliquidAllDexsAssetCtxs``) actually required by ``plan.required_streams``,
  ``plan.min_resolution``, and ``settle_funding`` — scaling cleanly to 200+ perpetuals on bar
  timeframes.
- Native Nautilus v2 Rust execution & data:
  * ``nt.paper()`` wires Nautilus ``HyperliquidDataClient`` (real mainnet/testnet market
    data) + Nautilus ``SandboxExecutionClient`` (realistic paper fills + fees) +
    ``FundingLedgerFSM`` for hourly ``:00`` perpetual funding attribution.
  * ``nt.live()`` wires Nautilus ``HyperliquidDataClient`` + ``HyperliquidExecutionClient``
    and requires an explicit ``confirm_live=True`` safety flag.
"""

from __future__ import annotations

from nautilus_trader.live import LiveNode as LiveNode

from naughty.live.bridge import (
    LiveSubscriptionPlan,
    build_live_subscription_plan,
)
from naughty.live.bridge import (
    _CoalescingPollBuffer as _CoalescingPollBuffer,
)
from naughty.live.bridge import (
    _LiveAuxBridgeActor as _LiveAuxBridgeActor,
)
from naughty.live.bridge import (
    _LiveAuxBridgeStrategy as _LiveAuxBridgeStrategy,
)
from naughty.live.bridge import (
    _PollPayloadKind as _PollPayloadKind,
)
from naughty.live.bridge import (
    _PollQueueItem as _PollQueueItem,
)
from naughty.live.node import (
    CacheDatabaseConfig,
    LiveModeLiteral,
    LiveResult,
    live,
    paper,
)
from naughty.live.node import _build_live_instrument_map as _build_live_instrument_map
from naughty.live.parity import ParityReport, verify_parity
from naughty.live.state import (
    StateDirLock,
    StateDirLockError,
    load_live_state,
    load_strategy_state,
    save_strategy_state,
)
from naughty.live.state import (
    _atomic_write_json as _atomic_write_json,
)
from naughty.live.state import (
    _JsonlEventLogger as _JsonlEventLogger,
)

__all__ = [
    "CacheDatabaseConfig",
    "LiveModeLiteral",
    "LiveResult",
    "LiveSubscriptionPlan",
    "ParityReport",
    "StateDirLock",
    "StateDirLockError",
    "build_live_subscription_plan",
    "live",
    "load_live_state",
    "load_strategy_state",
    "paper",
    "save_strategy_state",
    "verify_parity",
]
