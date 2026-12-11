"""Cache tracker / simulator: a provider-style exact-prefix prompt cache with per-entry TTL.

Model (matches Anthropic's documented behaviour closely enough for cost accounting):
  * A request's prompt is a sequence of segments (block ids with token sizes).
  * Cache entries exist only at breakpoints that earlier requests wrote (the end of each
    earlier prompt, plus optional extra breakpoints such as the end of the system prompt).
  * A request reads the longest unexpired cached prefix, refreshes that entry's lifetime, and
    writes everything after it (at the chosen TTL's write price).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .pricing import PriceModel

Seq = list[tuple[str, int]]


@dataclass
class CacheResult:
    hit_tokens: int
    write_tokens: int
    total_tokens: int
    cost: float          # input-side cost only (reads + writes)


@dataclass
class _Entry:
    expiry: float
    ttl_s: float


@dataclass
class PrefixCache:
    price: PriceModel
    entries: dict[int, _Entry] = field(default_factory=dict)
    _calls: int = 0

    @staticmethod
    def _prefix_hashes(seq: Seq) -> tuple[list[int], list[int]]:
        hs, cum = [0], [0]
        h, t = 0, 0
        for sid, tok in seq:
            h = hash((h, sid))
            t += tok
            hs.append(h)
            cum.append(t)
        return hs, cum

    def lookup(self, seq: Seq, now: float) -> int:
        hs, cum = self._prefix_hashes(seq)
        for i in range(len(seq), 0, -1):
            e = self.entries.get(hs[i])
            if e is not None and e.expiry >= now:
                return cum[i]
        return 0

    def request(self, seq: Seq, now: float, ttl: str = "5m",
                extra_breakpoints: tuple[int, ...] = ()) -> CacheResult:
        hs, cum = self._prefix_hashes(seq)
        total = cum[-1]
        hit_i = 0
        for i in range(len(seq), 0, -1):
            e = self.entries.get(hs[i])
            if e is not None and e.expiry >= now:
                hit_i = i
                e.expiry = max(e.expiry, now + e.ttl_s)   # reads refresh the entry they hit
                break
        hit = cum[hit_i]
        write = total - hit
        ttl_s = self.price.ttl_seconds(ttl)
        for i in (len(seq), *extra_breakpoints):
            if 0 < i <= len(seq):
                e = self.entries.get(hs[i])
                if e is None or e.expiry < now or i > hit_i:
                    self.entries[hs[i]] = _Entry(now + ttl_s, ttl_s)
                else:
                    e.expiry = max(e.expiry, now + ttl_s)
        self._calls += 1
        if self._calls % 256 == 0:
            self.entries = {k: v for k, v in self.entries.items() if v.expiry >= now}
        cost = hit * self.price.read + write * self.price.write(ttl)
        return CacheResult(hit, write, total, cost)
