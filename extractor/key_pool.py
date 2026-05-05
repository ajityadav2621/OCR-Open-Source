"""
KeyPool — per-key token usage tracker with proactive switching.

Tracks remaining tokens per key using Groq response headers.
Switches to the next key BEFORE hitting exhaustion (proactive),
not after getting a 429 (reactive).

Groq headers used:
  x-ratelimit-remaining-tokens    — tokens left in current window
  x-ratelimit-remaining-requests  — requests left in current window
  x-ratelimit-reset-tokens        — when token window resets (e.g. "1m30s")
  x-ratelimit-limit-tokens        — total token limit for this key

Gemini does not expose these headers, so for Gemini we stay reactive only.
"""

import time
import re
from dataclasses import dataclass, field
from typing import Optional
from config import TOKEN_SAFETY_THRESHOLD
from utils.logger import logger


def _parse_reset_seconds(reset_str: str) -> float:
    """
    Parse Groq's reset string into seconds.
    Examples: "1m30s" → 90.0,  "45s" → 45.0,  "2m" → 120.0
    """
    if not reset_str:
        return 60.0  # safe default
    total = 0.0
    for value, unit in re.findall(r"(\d+(?:\.\d+)?)([ms])", reset_str):
        total += float(value) * (60 if unit == "m" else 1)
    return total or 60.0


@dataclass
class KeyStats:
    key: str
    index: int                          # position in pool (0-based)

    # Token tracking (updated from response headers)
    remaining_tokens: Optional[int] = None   # None = unknown (never used yet)
    remaining_requests: Optional[int] = None
    limit_tokens: Optional[int] = None      # total capacity of this key
    reset_at: Optional[float] = None        # epoch time when window resets

    # Lifetime counters
    total_requests: int = 0
    total_tokens_used: int = 0

    # State
    exhausted: bool = False             # hard-exhausted (429 or below threshold)
    exhausted_reason: str = ""

    @property
    def label(self) -> str:
        return f"key{self.index + 1}(...{self.key[-6:]})"

    @property
    def is_available(self) -> bool:
        if self.exhausted:
            return False
        # If we've seen token counts and they're below threshold → proactive switch
        if self.remaining_tokens is not None:
            if self.remaining_tokens < TOKEN_SAFETY_THRESHOLD:
                return False
        return True

    @property
    def reset_in_seconds(self) -> Optional[float]:
        if self.reset_at is None:
            return None
        return max(0.0, self.reset_at - time.time())

    def update_from_headers(self, headers: dict):
        """Parse Groq rate-limit headers and update stats."""
        rt = headers.get("x-ratelimit-remaining-tokens")
        rr = headers.get("x-ratelimit-remaining-requests")
        lt = headers.get("x-ratelimit-limit-tokens")
        rs = headers.get("x-ratelimit-reset-tokens")

        if rt is not None:
            self.remaining_tokens = int(rt)
        if rr is not None:
            self.remaining_requests = int(rr)
        if lt is not None:
            self.limit_tokens = int(lt)
        if rs is not None:
            self.reset_at = time.time() + _parse_reset_seconds(rs)

        self.total_requests += 1

        # Proactive check — log a warning if getting close
        if self.remaining_tokens is not None:
            if self.remaining_tokens < TOKEN_SAFETY_THRESHOLD:
                self.exhausted = True
                self.exhausted_reason = (
                    f"proactive: remaining_tokens={self.remaining_tokens} "
                    f"< threshold={TOKEN_SAFETY_THRESHOLD}"
                )
                logger.warning(
                    f"[KeyPool] {self.label} — proactively exhausted. "
                    f"Remaining: {self.remaining_tokens} tokens "
                    f"(threshold={TOKEN_SAFETY_THRESHOLD}). "
                    f"Resets in: {self.reset_in_seconds:.0f}s"
                )
            elif self.remaining_tokens < TOKEN_SAFETY_THRESHOLD * 3:
                logger.warning(
                    f"[KeyPool] {self.label} — tokens running low: "
                    f"{self.remaining_tokens} remaining "
                    f"(threshold={TOKEN_SAFETY_THRESHOLD})"
                )
            else:
                logger.info(
                    f"[KeyPool] {self.label} — "
                    f"tokens remaining: {self.remaining_tokens}"
                )

    def mark_rate_limited(self, reason: str = ""):
        """Hard-exhaust this key after a 429."""
        self.exhausted = True
        self.exhausted_reason = f"rate_limited: {reason}"
        logger.warning(
            f"[KeyPool] {self.label} — hard rate-limited (429). "
            f"Marking exhausted."
        )

    def reset(self):
        self.exhausted = False
        self.exhausted_reason = ""
        self.remaining_tokens = None
        self.remaining_requests = None
        self.reset_at = None
        logger.info(f"[KeyPool] {self.label} — reset to available")

    def to_dict(self) -> dict:
        return {
            "label":               self.label,
            "status":              "exhausted" if not self.is_available else "available",
            "exhausted_reason":    self.exhausted_reason or None,
            "remaining_tokens":    self.remaining_tokens,
            "remaining_requests":  self.remaining_requests,
            "limit_tokens":        self.limit_tokens,
            "reset_in_seconds":    round(self.reset_in_seconds, 1) if self.reset_in_seconds is not None else None,
            "total_requests_made": self.total_requests,
        }


class KeyPool:
    """
    Manages a pool of API keys for one engine.
    Picks the next available key, updates stats from headers,
    and proactively switches when tokens run low.
    """

    def __init__(self, engine_name: str, keys: list[str]):
        self.engine_name = engine_name
        self.stats: list[KeyStats] = [
            KeyStats(key=k, index=i) for i, k in enumerate(keys)
        ]

    def next_available(self) -> Optional[KeyStats]:
        """Return the next available KeyStats, or None if all exhausted."""
        for ks in self.stats:
            if ks.is_available:
                return ks
        return None

    @property
    def all_exhausted(self) -> bool:
        return all(not ks.is_available for ks in self.stats)

    def reset_all(self):
        for ks in self.stats:
            ks.reset()

    def reset_one(self, index: int):
        if 0 <= index < len(self.stats):
            self.stats[index].reset()

    def status(self) -> dict:
        all_stats = [ks.to_dict() for ks in self.stats]
        overall = "exhausted" if self.all_exhausted else "available"
        return {
            "overall": overall,
            "threshold": TOKEN_SAFETY_THRESHOLD,
            "keys": all_stats,
        }
