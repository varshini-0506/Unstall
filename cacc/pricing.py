"""Provider price models, in units of one base (uncached) input token.

All costs in this package are "token-equivalents": 1.0 == one uncached input token.
Multiply by the provider's $/token to get dollars; percentages are price-independent.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PriceModel:
    name: str
    read: float          # cache read multiplier
    write_5m: float      # cache write multiplier, short TTL
    write_1h: float      # cache write multiplier, long TTL (== write_5m if provider has one TTL)
    uncached: float = 1.0
    output: float = 5.0
    ttl_5m: float = 300.0
    ttl_1h: float = 3600.0
    has_write_premium: bool = True

    def write(self, ttl: str) -> float:
        return self.write_1h if ttl == "1h" else self.write_5m

    def ttl_seconds(self, ttl: str) -> float:
        return self.ttl_1h if ttl == "1h" else self.ttl_5m

    def usage_cost(self, input_tokens: int = 0, cache_read: int = 0, write_5m: int = 0,
                   write_1h: int = 0, output_tokens: int = 0) -> float:
        return (input_tokens * self.uncached + cache_read * self.read + write_5m * self.write_5m
                + write_1h * self.write_1h + output_tokens * self.output)


ANTHROPIC = PriceModel("anthropic", read=0.1, write_5m=1.25, write_1h=2.0, output=5.0)
# OpenAI automatic caching: no write premium (writes billed as normal input), reads ~0.1x on
# current GPT-5-class models, TTL is best-effort (~5-10 min idle, up to 1h off-peak).
OPENAI = PriceModel("openai", read=0.1, write_5m=1.0, write_1h=1.0, output=8.0,
                    ttl_5m=600.0, ttl_1h=600.0, has_write_premium=False)

MODELS = {"anthropic": ANTHROPIC, "openai": OPENAI}
