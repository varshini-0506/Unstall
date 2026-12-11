"""Value predictor: will a context block be needed again?

Two layers:
  * annotate(): derives, from a block list, when each tool result was superseded and at which
    requests the model referenced it (distinctive identifiers from the result reappearing in
    later model text or tool-call inputs). Only past information is used at decision time.
  * ValuePredictor: rules first (superseded / never referenced / age), optionally sharpened by a
    learned table P(future reference | family, age, recency), trained on other sessions.
"""
from __future__ import annotations

import math
import re
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field

from .blocks import Block

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_./:-]{7,}|\d{5,}")


@dataclass
class Annotations:
    superseded_at: dict[str, int] = field(default_factory=dict)   # block id -> request index
    refs: dict[str, list[int]] = field(default_factory=dict)      # block id -> request indices


def annotate(blocks: list[Block], max_df: int = 3) -> Annotations:
    ann = Annotations()
    results = [b for b in blocks if b.kind == "tool_result"]
    # --- supersession: same content key re-fetched later, or the content was written to
    last_by_key: dict[str, Block] = {}
    for b in blocks:
        if b.kind == "tool_result" and b.content_key:
            prev = last_by_key.get(b.content_key)
            if prev is not None and prev.id not in ann.superseded_at:
                ann.superseded_at[prev.id] = b.arrive
            last_by_key[b.content_key] = b
        elif b.kind == "tool_use" and b.writes_key:
            prev = last_by_key.get(b.writes_key)
            if prev is not None and prev.id not in ann.superseded_at:
                # the edit is issued by the model at request arrive-1; result becomes stale after it
                ann.superseded_at[prev.id] = b.arrive
    # --- references: distinctive words of a result reappearing in later model-generated text.
    # Words are attributed to the most recent block that contains them, counting the model's own
    # earlier messages too: if the model already restated a fact, the raw tool output is not needed.
    holders = [b for b in blocks if b.fp and b.kind in ("tool_result", "assistant_text", "user_text")]
    df: dict[str, int] = defaultdict(int)
    for b in holders:
        for w in b.fp:
            df[w] += 1
    index: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for order, b in enumerate(blocks):
        if b.fp and b.kind in ("tool_result", "assistant_text", "user_text"):
            for w in b.fp:
                if df[w] <= max_df:
                    index[w].append((b.arrive, order, b.id))
    result_ids = {b.id for b in results}
    for order, b in enumerate(blocks):
        if not b.refs_text:
            continue
        gen_at = b.arrive - 1          # model produced this text while serving request arrive-1
        hits: dict[str, set[str]] = defaultdict(set)
        for m in _WORD.finditer(b.refs_text):
            w = m.group(0).strip(".:/-")
            lst = index.get(w)
            if not lst:
                continue
            i = bisect_right(lst, (gen_at, 10**12, ""))
            while i > 0 and lst[i - 1][1] >= order:   # skip the referencing block itself
                i -= 1
            if i == 0:
                continue
            _, _, bid = lst[i - 1]
            if bid in result_ids:
                hits[bid].add(w)
        for bid, ws in hits.items():
            if len(ws) >= 2 or any(len(w) >= 16 for w in ws):
                ann.refs.setdefault(bid, []).append(gen_at)
    for bid in ann.refs:
        ann.refs[bid] = sorted(set(ann.refs[bid]))
    return ann


AGE_BUCKETS = (2, 5, 10, 20, 40, 10**9)
PRIOR = {"read": 0.30, "shell": 0.15, "search": 0.12, "web": 0.25, "mcp": 0.25, "write": 0.05,
         "other": 0.2, None: 0.2}


def _age_bucket(age: int) -> int:
    for i, lim in enumerate(AGE_BUCKETS):
        if age <= lim:
            return i
    return len(AGE_BUCKETS) - 1


@dataclass
class ValuePredictor:
    """p_reuse(block, now): probability the model needs the block at any later request."""
    table: dict[tuple, tuple[float, float]] = field(default_factory=dict)  # key -> (pos, n)
    prior_weight: float = 4.0
    superseded_p: float = 0.02

    def _features(self, b: Block, ann: Annotations, now: int) -> tuple:
        past = [r for r in ann.refs.get(b.id, ()) if r < now]
        since = now - (past[-1] if past else b.arrive)
        return (b.family, _age_bucket(now - b.arrive), _age_bucket(since), bool(past))

    def p_reuse(self, b: Block, ann: Annotations, now: int) -> float:
        sup = ann.superseded_at.get(b.id)
        if sup is not None and sup <= now:
            return self.superseded_p
        key = self._features(b, ann, now)
        prior = self._rule_prior(b, ann, now)
        pos, n = self.table.get(key, (0.0, 0.0))
        return (pos + self.prior_weight * prior) / (n + self.prior_weight)

    def _rule_prior(self, b: Block, ann: Annotations, now: int) -> float:
        past = [r for r in ann.refs.get(b.id, ()) if r < now]
        since = now - (past[-1] if past else b.arrive)
        p = PRIOR.get(b.family, 0.2) * math.exp(-since / 12.0)
        if not past and now - b.arrive >= 5:
            p *= 0.5       # never referenced in 5+ turns
        if b.is_error:
            p *= 0.5
        return min(max(p, 0.005), 0.95)

    @classmethod
    def learn(cls, sessions: list[tuple[list[Block], Annotations, int]], stride: int = 1) -> "ValuePredictor":
        """sessions: (blocks, annotations, number_of_requests)."""
        pred = cls()
        acc: dict[tuple, list[float]] = defaultdict(lambda: [0.0, 0.0])
        for blocks, ann, n_req in sessions:
            for b in blocks:
                if b.kind != "tool_result":
                    continue
                end = ann.superseded_at.get(b.id, n_req)
                refs = ann.refs.get(b.id, [])
                for now in range(b.arrive + 1, end, stride):
                    label = any(r >= now for r in refs if r < end)
                    a = acc[pred._features(b, ann, now)]
                    a[0] += label
                    a[1] += 1
        pred.table = {k: (v[0], v[1]) for k, v in acc.items()}
        return pred
