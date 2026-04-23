"""
Tracks outbound Azure OpenAI / LLM chat.completions requests for capacity planning and 429 diagnosis.
Each record_* call corresponds to one HTTP round-trip to the completions API (including failed/429 responses).
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional

logger = logging.getLogger(__name__)

_metrics_lock = threading.Lock()
_timestamps: Deque[float] = deque()
_RETENTION_SEC = 600.0


def _prune_locked(now: float) -> None:
    while _timestamps and _timestamps[0] < now - _RETENTION_SEC:
        _timestamps.popleft()


def record_outgoing_chat_completion(source: str = "unknown") -> None:
    """Call immediately before each chat.completions.create (counts retries as separate requests)."""
    now = time.time()
    with _metrics_lock:
        _timestamps.append(now)
        _prune_locked(now)


def _count_in_window(times: List[float], now: float, window_sec: float) -> int:
    cutoff = now - window_sec
    return sum(1 for t in times if t >= cutoff)


def _peak_in_any_60s_window(times: List[float], now: float, horizon_sec: float = 300) -> int:
    """Max number of requests in any 60s window within [now - horizon, now]."""
    recent = [t for t in times if t >= now - horizon_sec]
    if not recent:
        return 0
    peak = 0
    for t0 in recent:
        cnt = sum(1 for t in recent if t0 <= t < t0 + 60)
        peak = max(peak, cnt)
    return peak


def get_metrics_snapshot() -> Dict[str, Any]:
    """Snapshot for /health and logs (safe for IT: requests per minute style counts)."""
    now = time.time()
    with _metrics_lock:
        _prune_locked(now)
        times = list(_timestamps)
    c60 = _count_in_window(times, now, 60)
    c300 = _count_in_window(times, now, 300)
    peak60_in_5m = _peak_in_any_60s_window(times, now, 300)
    return {
        "outbound_chat_completions_last_60s": c60,
        "outbound_chat_completions_last_5m": c300,
        "approx_peak_requests_any_60s_window_in_last_5m": peak60_in_5m,
        "note": "Each value counts chat.completions API round-trips (includes retries).",
    }


def log_rate_limit_context(source: str, exc: Optional[BaseException] = None) -> None:
    """Structured log when Azure returns 429 — share with IT for quota discussions."""
    snap = get_metrics_snapshot()
    msg = (
        "LLM rate-limit context (share with IT/Azure quota): source=%s snapshot=%s error=%s"
        % (source, snap, repr(exc) if exc else "n/a")
    )
    logger.warning(msg)


def is_likely_rate_limit_error(exc: BaseException) -> bool:
    """Detect OpenAI / Azure 429 without hard dependency on exception class layout."""
    try:
        from openai import RateLimitError

        if isinstance(exc, RateLimitError):
            return True
    except ImportError:
        pass
    code = getattr(exc, "status_code", None)
    if code == 429:
        return True
    body = str(exc).lower()
    return "429" in body or "too_many_requests" in body or "rate limit" in body
