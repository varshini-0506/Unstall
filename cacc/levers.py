"""Cache-lifetime levers: per-turn TTL choice and keep-warm pings.

Keep-warm: just before the cache entry expires, re-send the current prompt with max_tokens=1.
It costs a cache read of the prefix (~0.1x) and keeps the entry alive; letting it expire costs a
rewrite (1.25x-2x) if the user comes back. Ping iff
    P(user returns within the next TTL window | idle so far) * (write - read) * P  >  read * P + o
i.e. roughly when that probability exceeds read / (write - read) (about 9% for the 5-minute TTL).

TTL choice (Anthropic): a 1h write costs 2.0x instead of 1.25x but survives gaps of 5-60 min.
Pick 1h for this turn's new tokens iff the expected rewrite it avoids exceeds its premium.
"""
from __future__ import annotations

from dataclasses import dataclass

from .horizon import GapModel
from .pricing import PriceModel


@dataclass
class KeepWarmPolicy:
    price: PriceModel
    gaps: GapModel
    margin_s: float = 20.0
    max_pings: int = 12
    ping_output_tokens: int = 1
    min_prefix_tokens: int = 4096

    def ping_times(self, prefix_tokens: int, ttl_s: float, write_mult: float,
                   gap_actual: float, t0: float = 0.0) -> list[float]:
        """Times (relative to the last request) at which pings fire, given the real gap.
        Decisions only use elapsed idle time, never gap_actual (which only stops the loop)."""
        out: list[float] = []
        if prefix_tokens < self.min_prefix_tokens:
            return out
        t = ttl_s - self.margin_s
        for _ in range(self.max_pings):
            if t >= gap_actual:
                break
            if not self.should_ping(prefix_tokens, elapsed=t, ttl_s=ttl_s, write_mult=write_mult):
                break
            out.append(t0 + t)
            t += ttl_s - self.margin_s
        return out

    def should_ping(self, prefix_tokens: int, elapsed: float, ttl_s: float, write_mult: float) -> bool:
        q = self.gaps.p_return_by(elapsed, ttl_s)
        gain = q * (write_mult - self.price.read) * prefix_tokens
        cost = self.price.read * prefix_tokens + self.ping_output_tokens * self.price.output
        return gain > cost


@dataclass
class TTLChooser:
    price: PriceModel
    gaps: GapModel

    def choose(self, new_tokens: int, prefix_tokens: int, keep_warm: bool = False) -> str:
        if not self.price.has_write_premium or self.price.write_1h == self.price.write_5m:
            return "5m"
        s, l = self.price.ttl_5m, self.price.ttl_1h
        premium = (self.price.write_1h - self.price.write_5m) * new_tokens
        p_mid = self.gaps.p_gap_between(s, l)          # gaps that only the 1h TTL survives
        if keep_warm:
            p_mid *= 0.3     # keep-warm already rescues many mid-length gaps more cheaply
        avoided = p_mid * (self.price.write_5m - self.price.read) * (prefix_tokens + new_tokens)
        return "1h" if avoided > premium else "5m"
