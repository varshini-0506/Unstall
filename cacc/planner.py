"""Edit planner: decide which stale blocks to swap for retrieve stubs, and when.

For a batch S of candidate blocks whose earliest member starts at token position p:

  net(S) = N_hat * sum_S saved_b * (read + expiry_rate * (write - read))     future savings
           - [cost_now(edited) - cost_now(unedited)]                         one-time rewrite
           - sum_S p_reuse(b) * C_refetch                                    expected refetches

cost_now uses the tokens the cache would actually hit this turn, so an expired cache (a free
edit window) makes the rewrite term negative, and edits near the end of the prompt are cheap.
The planner evaluates every "cut" (remove all good candidates at or after position p), picks the
best, and requires future savings to beat caution * (rewrite + refetch) - the quality guard
raises `caution` when retrieve calls or other warning signals rise.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .blocks import Block
from .predictor import Annotations, ValuePredictor
from .pricing import PriceModel

STUB_TOKENS = 32


def stub_text(b: Block) -> str:
    what = b.tool_name or "tool"
    return (f"[{what} output, ~{b.tokens} tokens, removed by context compiler (stale). "
            f"Call cc_retrieve with id \"{b.tool_use_id or b.id}\" to see it again.]")


@dataclass
class PlannerConfig:
    protect_recent: int = 2         # never touch results that arrived in the last N requests
    min_block_tokens: int = 300     # ignore tiny results
    caution: float = 1.0            # >=1; raised by the quality guard
    refetch_output_tokens: int = 150
    max_p_reuse: float = 0.5
    free_window_only: bool = False   # only edit when the cache has expired anyway


@dataclass
class Plan:
    remove: list[str] = field(default_factory=list)
    saved_tokens: int = 0
    future_savings: float = 0.0
    rewrite_delta: float = 0.0
    refetch_cost: float = 0.0

    @property
    def net(self) -> float:
        return self.future_savings - self.rewrite_delta - self.refetch_cost


def plan_edits(prompt: list[Block], removed: set[str], ann: Annotations, now: int, *,
               base_tokens: int, expected_hit: int, n_hat: float, expiry_rate: float,
               price: PriceModel, ttl: str, predictor: ValuePredictor,
               cfg: PlannerConfig = PlannerConfig()) -> Plan:
    """prompt: blocks after the stable top, in order. expected_hit: tokens (from position 0,
    including base) the cache would serve for the unedited prompt this turn."""
    read, write = price.read, price.write(ttl)
    pos = base_tokens
    cands: list[tuple[int, Block, float, int]] = []   # (start position, block, p_reuse, saved)
    total = base_tokens
    for b in prompt:
        eff = STUB_TOKENS if b.id in removed else b.tokens
        if (b.removable and b.id not in removed and b.arrive <= now - cfg.protect_recent
                and b.tokens >= cfg.min_block_tokens):
            p = predictor.p_reuse(b, ann, now)
            cands.append((pos, b, p, b.tokens - STUB_TOKENS))
        pos += eff
        total += eff
    if not cands:
        return Plan()
    refetch_unit = total * read + cfg.refetch_output_tokens * price.output
    free_window = expected_hit <= base_tokens
    if cfg.free_window_only and not free_window:
        return Plan()
    # Option value of waiting: at the next cache expiry the edit is free, so a paid edit now only
    # buys savings until then. In a free window the edit buys savings for the whole horizon.
    if not free_window and expiry_rate > 0:
        n_hat = min(n_hat, 1.0 / expiry_rate)
    per_turn = read

    def worth_alone(p: float, saved: int, tok: int) -> bool:
        return (saved * per_turn * n_hat > cfg.caution * p * (refetch_unit + tok * write)
                and p <= cfg.max_p_reuse)

    good = [c for c in cands if worth_alone(c[2], c[3], c[1].tokens)]
    if not good:
        return Plan()
    unedited_now = min(expected_hit, total) * read + (total - min(expected_hit, total)) * write
    best = Plan()
    best_score = 0.0
    for j in range(len(good)):
        p0 = good[j][0]
        sel = good[j:]
        saved = sum(c[3] for c in sel)
        new_total = total - saved
        hit = min(expected_hit, p0)
        edited_now = hit * read + (new_total - hit) * write
        rewrite = edited_now - unedited_now
        refetch = sum(c[2] * (refetch_unit + c[1].tokens * write) for c in sel)
        future = saved * per_turn * n_hat
        plan = Plan([c[1].id for c in sel], saved, future, rewrite, refetch)
        ok = plan.net > 0 and future > cfg.caution * (max(rewrite, 0.0) + refetch)
        if ok and plan.net > best_score:
            best, best_score = plan, plan.net
    return best
