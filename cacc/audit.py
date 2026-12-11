"""Agent cost audit: where the bill went, which part was avoidable, and what each lever saves."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from .predictor import annotate
from .pricing import ANTHROPIC, PriceModel
from .transcripts import Session


@dataclass
class Audit:
    sessions: int = 0
    requests: int = 0
    cost: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    waste: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    counts: Counter = field(default_factory=Counter)
    gaps_over: Counter = field(default_factory=Counter)

    @property
    def total(self) -> float:
        return sum(self.cost.values())


def audit_sessions(sessions: list[Session], price: PriceModel = ANTHROPIC,
                   stale_after: int = 10) -> Audit:
    a = Audit(sessions=len(sessions))
    for s in sessions:
        ann = annotate(s.blocks)
        a.requests += s.n
        key_count: Counter = Counter()
        for b in s.blocks:
            if b.kind == "tool_use" and b.content_key:
                key_count[b.content_key] += 1
        a.counts["repeated_tool_calls"] += sum(c - 1 for c in key_count.values() if c > 1)
        a.counts["tool_calls"] += sum(key_count.values())
        prev = None
        for k, r in enumerate(s.requests):
            u = r.usage
            cc = u.get("cache_creation") or {}
            w1h = cc.get("ephemeral_1h_input_tokens", 0) or 0
            w5 = cc.get("ephemeral_5m_input_tokens", 0) or (0 if cc else u.get("cache_creation_input_tokens", 0) or 0)
            rd = u.get("cache_read_input_tokens", 0) or 0
            a.cost["output"] += r.output_tokens * price.output
            a.cost["uncached input"] += (u.get("input_tokens", 0) or 0) * price.uncached
            a.cost["cache reads"] += rd * price.read
            a.cost["cache writes (5m)"] += w5 * price.write_5m
            a.cost["cache writes (1h)"] += w1h * price.write_1h
            a.waste["1h TTL premium over 5m"] += w1h * (price.write_1h - price.write_5m)
            writes = w1h + w5
            if prev is not None:
                gap = r.ts - prev.ts
                grow = max(0, r.prompt_tokens - prev.prompt_tokens)
                rewrite = max(0, writes - grow)
                wm = price.write(r.ttl)
                ttl_s = price.ttl_seconds(prev.ttl)
                if rewrite > 0.2 * r.prompt_tokens:
                    if gap > ttl_s:
                        a.waste["rewrites after idle expiry"] += rewrite * wm
                        a.counts["idle_expiries"] += 1
                    else:
                        a.waste["rewrites from cache busts"] += rewrite * wm
                        a.counts["cache_busts"] += 1
                for lim in (300, 3600):
                    if gap > lim:
                        a.gaps_over[lim] += 1
            # stale tool output carried in this prompt (hindsight: superseded, or not needed again)
            stale = 0
            for b in s.blocks[:r.n_blocks]:
                if b.kind != "tool_result" or k - b.arrive < stale_after:
                    continue
                sup = ann.superseded_at.get(b.id)
                future = any(x >= k for x in ann.refs.get(b.id, ()))
                if (sup is not None and sup <= k) or not future:
                    stale += b.tokens
            a.waste["reads of stale tool output"] += stale * price.read
            prev = r
    return a


def render(a: Audit, replay_rows: list[tuple[str, float, float]] | None = None) -> str:
    t = a.total
    lines = ["# Agent cost audit", "",
             f"{a.sessions} sessions, {a.requests} model calls, total {t / 1e6:.2f}M token-equivalents "
             "(1 = one uncached input token).", "", "## Where the bill went", "",
             "| Component | Cost | Share |", "|---|---:|---:|"]
    for k, v in sorted(a.cost.items(), key=lambda kv: -kv[1]):
        lines.append(f"| {k} | {v / 1e6:.2f}M | {100 * v / t:.1f}% |")
    lines += ["", "## Avoidable or reducible spend (overlapping categories)", "",
              "| Category | Cost | Share of bill |", "|---|---:|---:|"]
    for k, v in sorted(a.waste.items(), key=lambda kv: -kv[1]):
        lines.append(f"| {k} | {v / 1e6:.2f}M | {100 * v / t:.1f}% |")
    lines += ["", f"- Idle gaps > 5 min: {a.gaps_over[300]}; > 1 h: {a.gaps_over[3600]}",
              f"- Full rewrites after idle expiry: {a.counts['idle_expiries']}; "
              f"after cache busts: {a.counts['cache_busts']}",
              f"- Repeated identical tool calls: {a.counts['repeated_tool_calls']} of {a.counts['tool_calls']}"]
    if replay_rows:
        lines += ["", "## What each policy would have cost (replay)", "",
                  "| Policy | Cost | vs no edits |", "|---|---:|---:|"]
        for name, cost, delta in replay_rows:
            lines.append(f"| {name} | {cost / 1e6:.2f}M | {delta:+.1f}% |")
    return "\n".join(lines) + "\n"
