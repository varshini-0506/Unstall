"""Offline replay: recompute each recorded session's bill under different context policies.

The trajectory is held fixed (same requests, same outputs, same timing). Removing a block the
model later referenced is charged as a refetch: one extra request that re-reads the prefix,
writes the retrieved block and produces a short reply. That makes the replay an estimate, not a
proof - live A/B (quality guard) is what proves task success held.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .blocks import Block
from .cachesim import PrefixCache
from .horizon import GapModel, HorizonEstimator
from .levers import KeepWarmPolicy, TTLChooser
from .planner import STUB_TOKENS, PlannerConfig, plan_edits
from .predictor import Annotations, ValuePredictor, annotate
from .pricing import ANTHROPIC, PriceModel
from .quality import ErrorBudget
from .transcripts import Session

POLICIES = ("none", "trim_on_arrival", "rolling_mask", "batched_mask", "anthropic_clear",
            "planner", "levers_only", "autopilot", "autopilot_oracle_n", "autopilot_oracle", "autopilot_free_only")


class OraclePredictor(ValuePredictor):
    """Upper bound: knows whether a block will be referenced again."""
    def p_reuse(self, b, ann, now):
        return 1.0 if any(r >= now for r in ann.refs.get(b.id, ())) else 0.0


@dataclass
class PolicyConfig:
    name: str
    trim_limit: int = 2000
    mask_window: int = 10
    mask_every: int = 10
    clear_trigger: int = 150_000
    clear_keep: int = 3
    clear_at_least: int = 20_000
    edits: bool = False
    keep_warm: bool = False
    choose_ttl: bool = False
    oracle_n: bool = False
    oracle_p: bool = False
    free_only: bool = False


def policy_config(name: str) -> PolicyConfig:
    c = PolicyConfig(name)
    if name in ("planner", "autopilot", "autopilot_oracle_n"):
        c.edits = True
    if name in ("levers_only", "autopilot", "autopilot_oracle_n"):
        c.keep_warm = c.choose_ttl = True
    if name == "autopilot_free_only":
        c.edits = c.keep_warm = c.choose_ttl = c.free_only = True
    if name == "autopilot_oracle":
        c.edits = c.keep_warm = c.choose_ttl = True
    c.oracle_n = name in ("autopilot_oracle_n", "autopilot_oracle")
    c.oracle_p = name == "autopilot_oracle"
    return c


@dataclass
class SimResult:
    policy: str
    session: str
    input_cost: float = 0.0
    output_cost: float = 0.0
    refetch_cost: float = 0.0
    ping_cost: float = 0.0
    read_tokens: int = 0
    write_tokens: int = 0
    n_requests: int = 0
    n_removed: int = 0
    n_edit_events: int = 0
    n_refetch: int = 0
    n_pings: int = 0
    removed_tokens: int = 0
    final_caution: float = 1.0
    ttl_1h_share: float = 0.0

    @property
    def total(self) -> float:
        return self.input_cost + self.output_cost + self.refetch_cost + self.ping_cost


@dataclass
class Models:
    predictor: ValuePredictor = field(default_factory=ValuePredictor)
    horizon: HorizonEstimator = field(default_factory=HorizonEstimator)
    gaps: GapModel = field(default_factory=GapModel)


def session_gaps(s: Session) -> list[float]:
    return [s.requests[k].ts - s.requests[k - 1].ts for k in range(1, s.n)]


def train_models(train: list[Session], anns: dict[str, Annotations]) -> Models:
    pred = ValuePredictor.learn([(s.blocks, anns[s.id], s.n) for s in train])
    hz = HorizonEstimator([s.n for s in train])
    gaps = GapModel([g for s in train for g in session_gaps(s)])
    return Models(pred, hz, gaps)


def simulate(s: Session, pc: PolicyConfig, models: Models, ann: Annotations,
             price: PriceModel = ANTHROPIC, planner_cfg: PlannerConfig | None = None) -> SimResult:
    res = SimResult(pc.name, s.id, n_requests=s.n)
    cache = PrefixCache(price)
    removed: dict[str, int] = {}          # block id -> request index it was removed at
    trimmed: dict[str, int] = {}          # block id -> tokens kept (trim_on_arrival)
    budget = ErrorBudget()
    cfg = planner_cfg or PlannerConfig()
    kw = KeepWarmPolicy(price, models.gaps)
    chooser = TTLChooser(price, models.gaps)
    refs = ann.refs
    restored_ids: set[str] = set()
    prev_seq = None
    prev_ttl = "5m"
    n1h = 0

    shared = s.shared_prefix
    if shared:
        cache.request([("base_shared", shared)], -1e12, "1h")
        cache.entries[next(iter(cache.entries))].expiry = float("inf")   # provider-wide warm prefix
    restored: dict[int, list[Block]] = {}  # insert position (n_blocks) -> blocks re-added after a refetch

    bps = (1, 2) if shared else (1,)

    def build(blocks: list[Block]) -> list[tuple[str, int]]:
        seq = [("base_shared", shared)] if shared else []
        seq.append(("base", s.base_tokens - shared))
        for i, b in enumerate(blocks):
            for rb in restored.get(i, ()):
                seq.append(("re:" + rb.id, rb.tokens))
            if b.id in removed:
                seq.append(("stub:" + b.id, STUB_TOKENS))
            elif b.id in trimmed:
                seq.append(("trim:" + b.id, trimmed[b.id]))
            else:
                seq.append((b.id, b.tokens))
        for rb in restored.get(len(blocks), ()):
            seq.append(("re:" + rb.id, rb.tokens))
        return seq

    for k, r in enumerate(s.requests):
        prompt = s.blocks[:r.n_blocks]
        # ---- keep-warm pings during the idle gap before this request
        if pc.keep_warm and prev_seq is not None:
            gap = r.ts - s.requests[k - 1].ts
            prefix = sum(t for _, t in prev_seq)
            for t in kw.ping_times(prefix, price.ttl_seconds(prev_ttl), price.write(prev_ttl), gap):
                pr = cache.request(prev_seq, s.requests[k - 1].ts + t, prev_ttl, extra_breakpoints=bps)
                res.ping_cost += pr.cost + kw.ping_output_tokens * price.output
                res.n_pings += 1
        # ---- arrival-time trimming (RTK-style)
        if pc.name == "trim_on_arrival":
            for b in prompt:
                if b.kind == "tool_result" and b.arrive == k and b.tokens > pc.trim_limit:
                    trimmed[b.id] = pc.trim_limit
        # ---- context edits
        new_removals: list[str] = []
        if pc.name in ("rolling_mask", "batched_mask"):
            if pc.name == "rolling_mask" or k % pc.mask_every == 0:
                new_removals = [b.id for b in prompt if b.kind == "tool_result" and b.id not in removed
                                and b.arrive <= k - pc.mask_window and b.tokens > STUB_TOKENS]
        elif pc.name == "anthropic_clear":
            total = s.base_tokens + sum(t for _, t in build(prompt)[1:])
            if total >= pc.clear_trigger:
                live = [b for b in prompt if b.kind == "tool_result" and b.id not in removed]
                cand = live[:-pc.clear_keep] if pc.clear_keep else live
                if sum(b.tokens - STUB_TOKENS for b in cand) >= pc.clear_at_least:
                    new_removals = [b.id for b in cand]
        elif pc.edits:
            seq0 = build(prompt)
            hit = cache.lookup(seq0, r.ts)
            n_hat = (s.n - k) if pc.oracle_n else models.horizon.expected_remaining(k)
            ttl = (prev_ttl if k else "5m") if pc.choose_ttl else r.ttl
            ttl_s = price.ttl_seconds(ttl)
            gaps = models.gaps.gaps
            exp_rate = (sum(1 for g in gaps if g > ttl_s) / len(gaps)) if gaps else 0.0
            cfg.caution = budget.caution
            cfg.free_window_only = pc.free_only
            plan = plan_edits(prompt, set(removed), ann, k, base_tokens=s.base_tokens,
                              expected_hit=hit, n_hat=n_hat, expiry_rate=exp_rate, price=price,
                              ttl=ttl, predictor=OraclePredictor() if pc.oracle_p else models.predictor,
                              cfg=cfg)
            new_removals = plan.remove
        if new_removals:
            res.n_edit_events += 1
            for bid in new_removals:
                removed[bid] = k
                res.n_removed += 1
                res.removed_tokens += next(b.tokens for b in prompt if b.id == bid)
        # error budget bookkeeping: removals that survived 10 turns without being needed
        for bid, at in removed.items():
            if at == k - 10 and not any(at <= x < k for x in refs.get(bid, ())):
                budget.record_removal(False)
        # ---- the request itself
        seq = build(prompt)
        total_tokens = sum(t for _, t in seq)
        if pc.choose_ttl:
            new_tok = total_tokens - cache.lookup(seq, r.ts)
            ttl = chooser.choose(new_tok, total_tokens - new_tok, keep_warm=pc.keep_warm)
        elif pc.name == "none" or not pc.edits:
            ttl = r.ttl
        else:
            ttl = r.ttl
        n1h += ttl == "1h"
        cr = cache.request(seq, r.ts, ttl, extra_breakpoints=bps)
        res.input_cost += cr.cost + (r.usage.get("input_tokens") or 0) * price.uncached
        res.read_tokens += cr.hit_tokens
        res.write_tokens += cr.write_tokens
        res.output_cost += r.output_tokens * price.output
        # ---- refetches: the model needed a removed/trimmed block at this request. The proxy
        # answers cc_retrieve with one extra request and keeps that exchange in the history
        # (inserted after this prompt), so later references to the block are free.
        hit_blocks = [b for b in prompt if b.id in removed and k in refs.get(b.id, ())
                      and removed[b.id] <= k and b.id not in restored_ids]
        if hit_blocks:
            restored.setdefault(r.n_blocks, []).extend(hit_blocks)
            restored_ids.update(b.id for b in hit_blocks)
            rr = cache.request(build(prompt), r.ts + 1.0, ttl, extra_breakpoints=bps)
            res.refetch_cost += rr.cost + cfg.refetch_output_tokens * price.output
            res.n_refetch += len(hit_blocks)
            for _ in hit_blocks:
                budget.record_removal(True)
        for b in prompt:
            if b.id in trimmed and k in refs.get(b.id, ()):
                lost = 1 - trimmed[b.id] / b.tokens
                res.n_refetch += lost
                res.refetch_cost += lost * (total_tokens * price.read + b.tokens * price.write(ttl)
                                            + cfg.refetch_output_tokens * price.output)
        prev_seq, prev_ttl = seq, ttl
    res.final_caution = budget.caution
    res.ttl_1h_share = n1h / max(1, s.n)
    return res


def run_all(sessions: list[Session], policies=POLICIES, price: PriceModel = ANTHROPIC,
            planner_cfg: PlannerConfig | None = None) -> tuple[list[SimResult], dict[str, Annotations]]:
    anns = {s.id: annotate(s.blocks) for s in sessions}
    out: list[SimResult] = []
    for s in sessions:
        train = [t for t in sessions if t.source != s.source] or [t for t in sessions if t is not s]
        models = train_models(train, anns)
        for p in policies:
            out.append(simulate(s, policy_config(p), models, anns[s.id], price, planner_cfg))
    return out, anns
