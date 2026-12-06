"""Shared HTTP retry/backoff, pooled client lifecycle, and atomic persistence helpers."""

from __future__ import annotations

import email.utils
import json
import logging
import math
import os
import random
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC
from typing import TYPE_CHECKING, Any, Final, Self

import httpx

from naughty.adapters.base import AdapterRequestError, TokenBucket

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

logger = logging.getLogger("naughty.adapters.http")

DEFAULT_RETRY_STATUS_CODES: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504})


def parse_retry_after(
    header_value: str | None,
    *,
    now: float | None = None,
) -> float | None:
    """Parse an HTTP ``Retry-After`` header (numeric seconds or RFC-7231 HTTP-date).

    Returns a non-negative delay in seconds, or ``None`` if the header is absent or malformed.
    """
    if header_value is None:
        return None
    raw = header_value.strip()
    if not raw:
        return None

    try:
        numeric = float(raw)
    except ValueError:
        numeric = math.nan
    if math.isfinite(numeric):
        return max(0.0, numeric)

    try:
        dt = email.utils.parsedate_to_datetime(raw)
    except TypeError, ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    current = time.time() if now is None else float(now)
    return max(0.0, dt.timestamp() - current)


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """Configuration for bounded HTTP retries with optional exponential backoff and jitter."""

    retries: int = 3
    status_codes: frozenset[int] = DEFAULT_RETRY_STATUS_CODES
    status_backoff_factor: float = 1.2
    transport_backoff_factor: float = 0.8
    exponential: bool = False
    jitter: float = 0.0
    min_delay: float = 0.1
    max_delay: float = 10.0

    def __post_init__(self) -> None:
        if self.retries < 1:
            raise ValueError(f"retries must be >= 1, got {self.retries!r}")
        if self.min_delay < 0.0 or self.max_delay < self.min_delay:
            raise ValueError(
                f"Invalid delay bounds: min_delay={self.min_delay!r}, max_delay={self.max_delay!r}"
            )
        if self.jitter < 0.0:
            raise ValueError(f"jitter must be >= 0, got {self.jitter!r}")


def compute_retry_delay(
    policy: RetryPolicy,
    attempt: int,
    *,
    retry_after: str | None = None,
    is_transport: bool = False,
    now: float | None = None,
) -> float:
    """Compute bounded retry delay honoring ``Retry-After`` when present."""
    parsed_ra = None if is_transport else parse_retry_after(retry_after, now=now)
    if parsed_ra is not None:
        return min(max(parsed_ra, policy.min_delay), policy.max_delay)

    factor = policy.transport_backoff_factor if is_transport else policy.status_backoff_factor
    base = factor * (2**attempt) if policy.exponential else factor * (attempt + 1)
    if policy.jitter > 0.0:
        base += random.uniform(0.0, base * policy.jitter)
    return min(max(base, policy.min_delay), policy.max_delay)


def request_with_retry(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    policy: RetryPolicy,
    bucket: TokenBucket | None = None,
    sleeper: Callable[[float], None] | None = None,
    on_request: Callable[[], None] | None = None,
    service_label: str = "adapter",
    **request_kwargs: Any,
) -> httpx.Response:
    """Execute an HTTP request with token-bucket pacing, bounded retries, and structured errors."""
    sleep_fn = sleeper if sleeper is not None else time.sleep
    last_err: Exception | None = None

    for attempt in range(policy.retries):
        if bucket is not None:
            bucket.acquire()
        if on_request is not None:
            on_request()
        try:
            resp = client.request(method, url, **request_kwargs)
            if 200 <= resp.status_code < 300:
                return resp
            if resp.status_code in policy.status_codes and attempt < policy.retries - 1:
                delay = compute_retry_delay(
                    policy,
                    attempt,
                    retry_after=resp.headers.get("Retry-After"),
                    is_transport=False,
                )
                logger.warning(
                    "%s HTTP %d on %s (attempt %d/%d); retrying in %.2fs",
                    service_label,
                    resp.status_code,
                    url,
                    attempt + 1,
                    policy.retries,
                    delay,
                )
                sleep_fn(delay)
                continue
            raise AdapterRequestError(
                f"{service_label} HTTP {resp.status_code} on {url}: {resp.text[:200]}",
                status_code=resp.status_code,
                url=url,
            )
        except httpx.TransportError as exc:
            last_err = exc
            if attempt < policy.retries - 1:
                delay = compute_retry_delay(policy, attempt, is_transport=True)
                logger.warning(
                    "%s transport error on %s (attempt %d/%d): %s; retrying in %.2fs",
                    service_label,
                    url,
                    attempt + 1,
                    policy.retries,
                    exc,
                    delay,
                )
                sleep_fn(delay)
                continue
            raise AdapterRequestError(
                f"{service_label} transport failure on {url}: {exc}",
                url=url,
            ) from exc

    raise AdapterRequestError(
        f"{service_label} exhausted retries on {url}",
        url=url,
    ) from last_err


class PooledHttpClientMixin:
    """Thread-safe lazy ``httpx.Client`` pooling + context-manager cleanup mixin."""

    _http_lock: threading.Lock
    _http_client: httpx.Client | None
    _http_default_timeout: float
    _http_headers: Mapping[str, str] | None
    _http_transport: httpx.BaseTransport | None

    def _init_http_pool(
        self,
        *,
        timeout: float = 20.0,
        headers: Mapping[str, str] | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._http_lock = threading.Lock()
        self._http_client = None
        self._http_default_timeout = float(timeout)
        self._http_headers = dict(headers) if headers is not None else None
        self._http_transport = transport

    def _get_http_client(self, timeout: float | None = None) -> httpx.Client:
        eff_timeout = self._http_default_timeout if timeout is None else float(timeout)
        with self._http_lock:
            if self._http_client is None or self._http_client.is_closed:
                kwargs: dict[str, Any] = {"http2": False, "timeout": eff_timeout}
                if self._http_headers is not None:
                    kwargs["headers"] = self._http_headers
                if self._http_transport is not None:
                    kwargs["transport"] = self._http_transport
                self._http_client = httpx.Client(**kwargs)
            return self._http_client

    def close(self) -> None:
        """Close the pooled HTTP client if one was opened."""
        lock = getattr(self, "_http_lock", None)
        if lock is None:
            return
        with lock:
            client = self._http_client
            self._http_client = None
        if client is not None and not client.is_closed:
            client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def __del__(self) -> None:
        client = getattr(self, "_http_client", None)
        if client is not None and not client.is_closed:
            with suppress(Exception):
                client.close()


def atomic_write_file(path: Path, writer: Callable[[Path], None]) -> None:
    """Atomically write ``path`` via a unique sibling temp file and ``Path.replace()``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        writer(tmp_path)
        tmp_path.replace(path)
    except BaseException:
        with suppress(OSError):
            tmp_path.unlink()
        raise


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically write a JSON mapping via temp sibling + ``fsync`` + ``Path.replace()``."""
    data = json.dumps(payload, indent=2, sort_keys=True) + "\n"

    def _write(tmp: Path) -> None:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())

    atomic_write_file(path, _write)


__all__ = [
    "DEFAULT_RETRY_STATUS_CODES",
    "PooledHttpClientMixin",
    "RetryPolicy",
    "atomic_write_file",
    "atomic_write_json",
    "compute_retry_delay",
    "parse_retry_after",
    "request_with_retry",
]
