"""Load Claude Code transcripts (~/.claude/projects/*/*.jsonl) into replayable sessions.

Each assistant message id is one API request. The request's prompt is the stable top (system +
tools, "base") followed by every block logged before it. Block sizes are character estimates,
then calibrated so that each request's total prompt size equals what the API actually billed
(input + cache read + cache write): the growth between two requests is split between the
previous reply (its exact output_tokens) and the new user-side blocks (the remainder).
A large drop in prompt size (compaction) starts a new segment.
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field
from datetime import datetime

from .blocks import Block, blocks_from_content
from .pricing import ANTHROPIC, PriceModel


@dataclass
class Request:
    idx: int
    ts: float
    n_blocks: int              # prompt = base + blocks[:n_blocks]
    output_tokens: int
    prompt_tokens: int         # billed input + cache read + cache write
    usage: dict
    ttl: str

    def actual_cost(self, price: PriceModel = ANTHROPIC) -> float:
        u = self.usage
        cc = u.get("cache_creation") or {}
        w1h = cc.get("ephemeral_1h_input_tokens", 0) or 0
        w5 = cc.get("ephemeral_5m_input_tokens", 0) or 0
        if not cc:
            w5 = u.get("cache_creation_input_tokens", 0) or 0
        return price.usage_cost(u.get("input_tokens", 0) or 0, u.get("cache_read_input_tokens", 0) or 0,
                                w5, w1h, self.output_tokens)


@dataclass
class Session:
    id: str
    source: str
    base_tokens: int = 0
    shared_prefix: int = 0     # part of the base the provider already caches across sessions
    blocks: list[Block] = field(default_factory=list)
    requests: list[Request] = field(default_factory=list)
    calib_mismatch: int = 0

    @property
    def n(self) -> int:
        return len(self.requests)


def _ts(s: str) -> float:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def _usage_total(u: dict) -> int:
    return int((u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0)
               + (u.get("cache_creation_input_tokens") or 0))


def load_file(path: str, min_requests: int = 3) -> list[Session]:
    raw: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                raw.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    sid = os.path.splitext(os.path.basename(path))[0]
    sessions: list[Session] = []
    cur = Session(f"{sid}#0", path)
    tool_index: dict[str, Block] = {}
    seen_msg: dict[str, int] = {}
    last_total = 0

    def close():
        nonlocal cur
        if cur.n >= min_requests:
            _calibrate(cur)
            sessions.append(cur)

    for o in raw:
        t = o.get("type")
        if o.get("isSidechain"):
            continue
        if t == "system" and o.get("subtype") == "compact_boundary":
            close()
            cur = Session(f"{sid}#{len(sessions) + 1}", path)
            seen_msg.clear()
            last_total = 0
            continue
        if t == "user":
            msg = o.get("message") or {}
            arrive = cur.n
            cur.blocks.extend(blocks_from_content("user", msg.get("content"), arrive,
                                                  o.get("uuid", "u"), tool_index))
        elif t == "assistant":
            msg = o.get("message") or {}
            mid = msg.get("id") or o.get("uuid")
            usage = msg.get("usage") or {}
            if msg.get("model") == "<synthetic>" or not usage:
                continue
            if mid not in seen_msg:
                total = _usage_total(usage)
                if last_total and total < 0.6 * last_total:   # context shrank: compaction
                    close()
                    cur = Session(f"{sid}#{len(sessions) + 1}", path)
                    seen_msg.clear()
                    # keep the newest user-side blocks? the compacted prompt is opaque; start fresh
                cc = usage.get("cache_creation") or {}
                ttl = "1h" if (cc.get("ephemeral_1h_input_tokens") or 0) > 0 else "5m"
                req = Request(cur.n, _ts(o["timestamp"]), len(cur.blocks),
                              int(usage.get("output_tokens") or 0), total, usage, ttl)
                seen_msg[mid] = req.idx
                cur.requests.append(req)
                last_total = total
            idx = seen_msg[mid]
            cur.blocks.extend(blocks_from_content("assistant", msg.get("content"), idx + 1,
                                                  f"{mid}", tool_index))
    close()
    return sessions


def _calibrate(s: Session) -> None:
    by_arrive: dict[int, list[Block]] = {}
    for b in s.blocks:
        by_arrive.setdefault(b.arrive, []).append(b)
    # drop blocks that arrived after the last request (never sent)
    s.blocks = [b for b in s.blocks if b.arrive < s.n]
    r0 = s.requests[0]
    first = [b for b in by_arrive.get(0, [])]
    est0 = sum(b.tokens for b in first)
    s.base_tokens = max(0, r0.prompt_tokens - est0)
    s.shared_prefix = min(s.base_tokens, int(r0.usage.get("cache_read_input_tokens") or 0))
    for k in range(1, s.n):
        new = by_arrive.get(k, [])
        delta = s.requests[k].prompt_tokens - s.requests[k - 1].prompt_tokens
        out = s.requests[k - 1].output_tokens
        asst = [b for b in new if b.kind in ("assistant_text", "thinking", "tool_use")]
        user = [b for b in new if b not in asst]
        ea = sum(b.tokens for b in asst)
        if asst and ea > 0:
            for b in asst:
                b.tokens = max(1, round(out * b.tokens / ea))
        rem = delta - (out if asst else 0)
        eu = sum(b.tokens for b in user)
        if rem > 0 and eu > 0:
            for b in user:
                b.tokens = max(1, round(rem * b.tokens / eu))
        elif rem > 0 and not user:
            inj = Block(f"inj.{k}", "other", rem, k)
            s.blocks.insert(s.requests[k].n_blocks if s.requests[k].n_blocks <= len(s.blocks) else len(s.blocks), inj)
            for r in s.requests[k:]:
                r.n_blocks += 1
        elif rem < 0:
            s.calib_mismatch += 1
    # re-sort to keep list order consistent with arrival (inj insertions are already in place)


def load_dir(root: str = os.path.expanduser("~/.claude/projects"), exclude: tuple[str, ...] = (),
             min_requests: int = 3) -> list[Session]:
    out: list[Session] = []
    for p in sorted(glob.glob(os.path.join(root, "*", "*.jsonl"))):
        if any(x in p for x in exclude):
            continue
        out.extend(load_file(p, min_requests))
    return out
