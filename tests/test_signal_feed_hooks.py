import asyncio
import base64
import json
import logging
from typing import Any

import pytest
from websockets.asyncio.client import connect

from naughty.live.feed import TradeGwSignalFeed


def _decode_token(token: str) -> dict[str, Any]:
    prefix = "naughty-import:v1:"
    assert token.startswith(prefix)
    b64 = token.removeprefix(prefix)
    b64 += "=" * (-len(b64) % 4)
    return json.loads(base64.urlsafe_b64decode(b64).decode("utf-8"))


class _CustomFeed(TradeGwSignalFeed):
    def _import_mapping(self) -> dict[str, Any]:
        mapping = super()._import_mapping()
        mapping["intent_type"] = "custom_quote"
        return mapping

    def publish_custom(self, wire_symbol: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self._publish_frame(wire_symbol, payload)


def test_import_mapping_hook_customizes_import_token() -> None:
    feed = _CustomFeed(strategy="quote_probe", port=0, announce=False)
    bundle = _decode_token(feed.import_token())
    assert bundle["mapping"]["intent_type"] == "custom_quote"
    assert bundle["mapping"]["symbol_pointer"] == "/symbol"


def test_publish_frame_hook_stamps_without_aliasing_caller_dict() -> None:
    feed = _CustomFeed(strategy="frame_probe", port=0, announce=False)
    caller_payload: dict[str, Any] = {"type": "quote", "symbol": "BTC", "bid": 100.0}

    published = feed.publish_custom("BTC", caller_payload)
    assert "seq" not in caller_payload
    assert published["seq"] == 1
    assert published["source_seq"] == 1
    assert published["source_epoch"] == feed.source_epoch

    # Mutating caller input or returned dict must not corrupt feed.latest()
    caller_payload["bid"] = -1.0
    published["bid"] = -2.0
    assert feed.latest()["BTC"]["bid"] == 100.0


@pytest.mark.asyncio
async def test_signal_feed_logs_startup_connect_and_disconnect(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="naughty.live.feed")
    with _CustomFeed(strategy="log_probe", account="acct-1", port=0, announce=False) as feed:
        async with connect(feed.url, open_timeout=5) as ws:
            hello = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
            assert hello["type"] == "hello"
            feed.publish_custom("BTC", {"type": "quote", "symbol": "BTC", "bid": 42.0})
            frame = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
            assert (frame["type"], frame["symbol"], frame["source_seq"]) == ("quote", "BTC", 1)

        # Wait briefly for server-side disconnect handler to log before stopping
        for _ in range(40):
            if any("disconnected from the signal feed" in r.message for r in caplog.records):
                break
            await asyncio.sleep(0.025)

    messages = [r.message for r in caplog.records]
    assert any(
        "trade-gw signal feed listening on" in m and "strategy=log_probe" in m and "acct-1" in m
        for m in messages
    )
    assert any("trade-gw connected to the signal feed" in m and "clients=1" in m for m in messages)
    assert any(
        "trade-gw disconnected from the signal feed" in m and "clients=0" in m for m in messages
    )
