"""The context compiler as an Anthropic-compatible HTTP proxy.

Point an agent at it (Claude Code: ANTHROPIC_BASE_URL=http://127.0.0.1:8787). Per session it:
  * keeps the stable top byte-identical and reports volatile content (layout stabilizer),
  * swaps stale tool outputs for retrieve stubs when the edit pays for itself (edit planner),
    byte-identically on every later turn,
  * injects a `cc_retrieve` tool and answers it itself, re-inserting that hidden exchange into
    later requests so the retrieved text stays cached,
  * chooses the cache TTL for the newest breakpoint and keeps the cache warm across idle gaps,
  * runs a deterministic holdout share untouched and records cost/outcomes (quality guard).
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from .blocks import Block, blocks_from_content, est_tokens
from .horizon import GapModel, HorizonEstimator
from .levers import KeepWarmPolicy, TTLChooser
from .planner import PlannerConfig, plan_edits, stub_text
from .predictor import ValuePredictor, annotate
from .pricing import ANTHROPIC, PriceModel
from .quality import ErrorBudget, Outcome, compare, in_holdout
from .sse import SSEAccumulator, message_to_sse
from .stabilizer import LayoutStabilizer

log = logging.getLogger("cacc.proxy")

RETRIEVE_TOOL = {
    "name": "cc_retrieve",
    "description": ("Fetch the full text of an earlier tool output that was replaced with a "
                    "'removed by context compiler' stub. Pass the id shown in the stub."),
    "input_schema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
}
FORWARD_HEADERS = ("x-api-key", "authorization", "anthropic-version", "anthropic-beta",
                   "anthropic-dangerous-direct-browser-access", "user-agent", "x-app")
SESSION_HEADERS = ("x-cacc-session", "x-claude-code-session-id", "anthropic-session-id")


@dataclass
class ProxyConfig:
    upstream: str = "https://api.anthropic.com"
    holdout_share: float = 0.1
    edits: bool = True
    free_window_only: bool = True
    keep_warm: bool = True
    choose_ttl: bool = True
    canonicalize: bool = False
    min_requests_before_edits: int = 3
    price: PriceModel = ANTHROPIC
    timeout: float = 600.0


@dataclass
class SessionState:
    key: str
    holdout: bool
    n: int = 0
    first_seen: dict[str, int] = field(default_factory=dict)     # block key -> request index
    removed: dict[str, str] = field(default_factory=dict)        # tool_use_id -> stub text
    originals: dict[str, Any] = field(default_factory=dict)      # tool_use_id -> original content
    removed_at: dict[str, int] = field(default_factory=dict)
    inserted: list[tuple[int, list[dict]]] = field(default_factory=list)
    retrieved: set[str] = field(default_factory=set)
    last_ts: float = 0.0
    last_total: int = 0
    last_ttl: str = "5m"
    last_body: dict | None = None
    last_headers: dict | None = None
    chars_per_token: float = 3.6
    cost: float = 0.0
    usage_totals: dict[str, int] = field(default_factory=lambda: {"read": 0, "write": 0, "input": 0, "output": 0})
    edit_events: int = 0
    retrieve_calls: int = 0
    pings: int = 0
    keep_warm_ok: bool = True
    budget: ErrorBudget = field(default_factory=ErrorBudget)
    gaps: list[float] = field(default_factory=list)
    warm_task: asyncio.Task | None = None
    started: float = 0.0


class ContextCompiler:
    def __init__(self, cfg: ProxyConfig | None = None, transport: httpx.AsyncBaseTransport | None = None,
                 clock: Callable[[], float] = time.time, sleep=asyncio.sleep):
        self.cfg = cfg or ProxyConfig()
        self.client = httpx.AsyncClient(base_url=self.cfg.upstream, transport=transport,
                                        timeout=self.cfg.timeout)
        self.clock = clock
        self.sleep = sleep
        self.sessions: dict[str, SessionState] = {}
        self.stabilizer = LayoutStabilizer(canonicalize=self.cfg.canonicalize)
        self.predictor = ValuePredictor()
        self.horizon = HorizonEstimator()
        self.gap_model = GapModel([])
        self.outcomes: list[Outcome] = []
        self.events: list[dict] = []

    # ------------------------------------------------------------------ session identity
    def session_key(self, headers, body: dict) -> str:
        for h in SESSION_HEADERS:
            if headers.get(h):
                return headers[h]
        msgs = body.get("messages") or []
        first = msgs[0] if msgs else {}
        seed = json.dumps([str(body.get("system"))[:4000], first], sort_keys=True, default=str)
        return hashlib.sha256(seed.encode()).hexdigest()[:16]

    def state(self, key: str) -> SessionState:
        st = self.sessions.get(key)
        if st is None:
            st = self.sessions[key] = SessionState(key, in_holdout(key, self.cfg.holdout_share),
                                                   started=self.clock())
        return st

    # ------------------------------------------------------------------ request rewriting
    def _blocks(self, st: SessionState, body: dict) -> tuple[list[Block], int]:
        tool_index: dict[str, Block] = {}
        blocks: list[Block] = []
        for i, m in enumerate(body.get("messages") or []):
            content = m.get("content")
            for b in blocks_from_content(m.get("role", "user"), content, 0, f"m{i}", tool_index):
                key = b.tool_use_id if b.kind == "tool_result" and b.tool_use_id else f"{b.id}:{b.kind}"
                b.arrive = st.first_seen.setdefault(key, st.n)
                b.tokens = max(1, int(b.chars / st.chars_per_token)) if b.chars else b.tokens
                blocks.append(b)
        top = json.dumps([body.get("system"), body.get("tools")], default=str)
        return blocks, int(len(top) / st.chars_per_token)

    def _apply_removals(self, st: SessionState, body: dict) -> None:
        for m in body.get("messages") or []:
            if m.get("role") != "user" or not isinstance(m.get("content"), list):
                continue
            new = []
            for c in m["content"]:
                if isinstance(c, dict) and c.get("type") == "tool_result" and c.get("tool_use_id") in st.removed:
                    tid = c["tool_use_id"]
                    st.originals.setdefault(tid, c.get("content"))
                    c = {k: v for k, v in c.items() if k not in ("content", "cache_control")} | {
                        "content": st.removed[tid]} | ({"cache_control": c["cache_control"]}
                                                       if "cache_control" in c else {})
                new.append(c)
            m["content"] = new

    def _reinsert(self, st: SessionState, body: dict) -> None:
        msgs = body.get("messages") or []
        for pos, exchange in sorted(st.inserted, key=lambda x: -x[0]):
            if pos <= len(msgs) - 1:      # only once the client's history has moved past it
                msgs[pos:pos] = copy.deepcopy(exchange)
        body["messages"] = msgs

    def _choose_ttl(self, st: SessionState, body: dict, now: float) -> None:
        if not (self.cfg.choose_ttl and self.cfg.price.has_write_premium):
            return
        msgs = body.get("messages") or []
        bps = [c for m in msgs if isinstance(m.get("content"), list) for c in m["content"]
               if isinstance(c, dict) and isinstance(c.get("cache_control"), dict)]
        if not bps:
            return
        alive = st.last_total and (now - st.last_ts) <= self.cfg.price.ttl_seconds(st.last_ttl)
        total = sum(len(json.dumps(m, default=str)) for m in msgs) / st.chars_per_token
        new = total - (st.last_total if alive else 0)
        ttl = TTLChooser(self.cfg.price, self.gap_model).choose(int(max(new, 0)), int(total - max(new, 0)),
                                                                keep_warm=self.cfg.keep_warm)
        last = bps[-1]["cache_control"]
        if ttl == "5m" and last.get("ttl") == "1h":
            last["ttl"] = "5m"       # longer TTLs must precede shorter ones, so only downgrade the last
        st.last_ttl = last.get("ttl", "5m")

    def _plan(self, st: SessionState, body: dict, now: float) -> None:
        if not self.cfg.edits or st.n < self.cfg.min_requests_before_edits:
            return
        blocks, base = self._blocks(st, body)
        alive = st.last_total and (now - st.last_ts) <= self.cfg.price.ttl_seconds(st.last_ttl)
        expected_hit = st.last_total if alive else 0
        gaps = self.gap_model.gaps or st.gaps
        ttl_s = self.cfg.price.ttl_seconds(st.last_ttl)
        exp_rate = (sum(g > ttl_s for g in gaps) / len(gaps)) if gaps else 0.05
        ann = annotate(blocks)
        cfg = PlannerConfig(caution=st.budget.caution, free_window_only=self.cfg.free_window_only)
        removed_ids = {f"res:{t}" for t in st.removed}
        plan = plan_edits(blocks, removed_ids, ann, st.n, base_tokens=base, expected_hit=expected_hit,
                          n_hat=self.horizon.expected_remaining(st.n), expiry_rate=exp_rate,
                          price=self.cfg.price, ttl=st.last_ttl, predictor=self.predictor, cfg=cfg)
        if plan.remove:
            st.edit_events += 1
            byid = {b.id: b for b in blocks}
            for bid in plan.remove:
                b = byid[bid]
                st.removed[b.tool_use_id] = stub_text(b)
                st.removed_at[b.tool_use_id] = st.n
            self.events.append({"t": now, "session": st.key, "event": "edit", "removed": len(plan.remove),
                                "saved_tokens": plan.saved_tokens, "net": round(plan.net)})

    def rewrite(self, st: SessionState, body: dict, now: float) -> dict:
        body = copy.deepcopy(body)
        body = self.stabilizer.apply(body)
        self._reinsert(st, body)
        self._apply_removals(st, body)    # earlier decisions first: byte-stable stubs
        self._plan(st, body, now)
        self._apply_removals(st, body)    # this turn's batch
        tools = list(body.get("tools") or [])
        if not any(t.get("name") == RETRIEVE_TOOL["name"] for t in tools):
            tools.append(RETRIEVE_TOOL)
        body["tools"] = tools
        self._choose_ttl(st, body, now)
        return body

    # ------------------------------------------------------------------ upstream calls
    def _headers(self, headers) -> dict:
        h = {k: headers[k] for k in FORWARD_HEADERS if k in headers}
        h["content-type"] = "application/json"
        return h

    def _record_usage(self, st: SessionState, msg: dict) -> None:
        u = msg.get("usage") or {}
        rd = u.get("cache_read_input_tokens") or 0
        cc = u.get("cache_creation") or {}
        w1h = cc.get("ephemeral_1h_input_tokens") or 0
        w5 = cc.get("ephemeral_5m_input_tokens") or (0 if cc else (u.get("cache_creation_input_tokens") or 0))
        inp = u.get("input_tokens") or 0
        out = u.get("output_tokens") or 0
        p = self.cfg.price
        st.cost += p.usage_cost(inp, rd, w5, w1h, out)
        st.usage_totals["read"] += rd
        st.usage_totals["write"] += w1h + w5
        st.usage_totals["input"] += inp
        st.usage_totals["output"] += out
        total = inp + rd + w1h + w5
        if total:
            st.last_total = total

    def _calibrate(self, st: SessionState, body: dict) -> None:
        if st.last_total:
            chars = len(json.dumps([body.get("system"), body.get("tools"), body.get("messages")], default=str))
            st.chars_per_token = 0.7 * st.chars_per_token + 0.3 * max(1.5, chars / st.last_total)

    async def _post(self, body: dict, headers: dict) -> httpx.Response:
        return await self.client.post("/v1/messages", json=body, headers=headers)

    async def _resolve_retrieves(self, st: SessionState, body: dict, headers: dict, n_client: int) -> dict:
        """Call upstream (non-streaming) and answer cc_retrieve calls until the model stops asking."""
        msg: dict = {}
        exchange: list[dict] = []
        work = copy.deepcopy(body)
        work["stream"] = False
        for _ in range(4):
            r = await self._post(work, headers)
            if r.status_code != 200:
                return {"__error__": r}
            msg = r.json()
            self._record_usage(st, msg)
            calls = [c for c in msg.get("content") or [] if c.get("type") == "tool_use"
                     and c.get("name") == RETRIEVE_TOOL["name"]]
            if not calls:
                break
            st.retrieve_calls += len(calls)
            keep = [c for c in msg["content"] if c.get("type") in ("thinking", "redacted_thinking", "text")
                    or c in calls]
            results = []
            for c in calls:
                rid = str((c.get("input") or {}).get("id", ""))
                if rid in st.originals:
                    content = st.originals[rid]
                    if rid not in st.retrieved:
                        st.retrieved.add(rid)
                        st.budget.record_removal(True)
                else:
                    content = f"No stored output with id {rid!r}."
                results.append({"type": "tool_result", "tool_use_id": c["id"], "content": content})
            step = [{"role": "assistant", "content": keep}, {"role": "user", "content": results}]
            exchange.extend(step)
            work["messages"] = work["messages"] + step
        if exchange:
            st.inserted.append((n_client, exchange))
            self.events.append({"t": self.clock(), "session": st.key, "event": "retrieve",
                                "n": len(exchange) // 2})
        return msg

    # ------------------------------------------------------------------ keep-warm
    def _schedule_keep_warm(self, st: SessionState, body: dict, headers: dict) -> None:
        if not (self.cfg.keep_warm and st.keep_warm_ok and not st.holdout):
            return
        if st.warm_task and not st.warm_task.done():
            st.warm_task.cancel()
        st.last_body, st.last_headers = body, headers
        st.warm_task = asyncio.ensure_future(self._keep_warm_loop(st, st.n))

    async def _keep_warm_loop(self, st: SessionState, at_n: int) -> None:
        p = self.cfg.price
        policy = KeepWarmPolicy(p, self.gap_model if self.gap_model.gaps else GapModel(st.gaps or [60.0]))
        ttl_s = p.ttl_seconds(st.last_ttl)
        elapsed = 0.0
        for _ in range(policy.max_pings):
            wait = ttl_s - policy.margin_s
            await self.sleep(wait)
            elapsed += wait
            if st.n != at_n:
                return
            if not policy.should_ping(st.last_total, elapsed, ttl_s, p.write(st.last_ttl)):
                return
            ping = copy.deepcopy(st.last_body)
            ping["max_tokens"] = 1
            ping["stream"] = False
            try:
                r = await self._post(ping, st.last_headers or {})
            except httpx.HTTPError:
                return
            if r.status_code != 200:
                st.keep_warm_ok = False       # e.g. thinking settings reject max_tokens=1
                self.events.append({"t": self.clock(), "session": st.key, "event": "keep_warm_disabled",
                                    "status": r.status_code})
                return
            st.pings += 1
            self._record_usage(st, r.json())

    # ------------------------------------------------------------------ HTTP handlers
    async def messages(self, request: Request) -> Response:
        body = await request.json()
        headers = self._headers(request.headers)
        st = self.state(self.session_key(request.headers, body))
        now = self.clock()
        if st.n:
            st.gaps.append(now - st.last_ts)
        self.stabilizer.observe(st.key, body)
        want_stream = bool(body.get("stream"))
        n_client = len(body.get("messages") or [])
        if st.holdout:
            out_body = body
        else:
            out_body = self.rewrite(st, body, now)
        st.n += 1
        st.last_ts = now
        if st.holdout or not st.removed:
            # nothing can be retrieved yet: stream straight through
            return await self._forward(st, out_body, headers, want_stream)
        msg = await self._resolve_retrieves(st, out_body, headers, n_client)
        if "__error__" in msg:
            r = msg["__error__"]
            return Response(r.content, status_code=r.status_code, media_type="application/json")
        self._calibrate(st, out_body)
        self._schedule_keep_warm(st, out_body, headers)
        if want_stream:
            return StreamingResponse(iter(list(message_to_sse(msg))), media_type="text/event-stream")
        return JSONResponse(msg)

    async def _forward(self, st: SessionState, body: dict, headers: dict, stream: bool) -> Response:
        if not stream:
            r = await self._post(body, headers)
            if r.status_code == 200:
                self._record_usage(st, r.json())
                self._calibrate(st, body)
                self._schedule_keep_warm(st, body, headers)
            return Response(r.content, status_code=r.status_code, media_type="application/json")
        req = self.client.build_request("POST", "/v1/messages", json=body, headers=headers)
        r = await self.client.send(req, stream=True)
        if r.status_code != 200:
            data = await r.aread()
            await r.aclose()
            return Response(data, status_code=r.status_code, media_type="application/json")
        acc = SSEAccumulator()

        async def gen():
            try:
                async for chunk in r.aiter_raw():
                    acc.feed(chunk)
                    yield chunk
            finally:
                await r.aclose()
                if acc.message:
                    self._record_usage(st, acc.message)
                    self._calibrate(st, body)
                    self._schedule_keep_warm(st, body, headers)

        return StreamingResponse(gen(), media_type="text/event-stream")

    async def outcome(self, request: Request) -> Response:
        d = await request.json()
        st = self.sessions.get(d.get("session", ""))
        if st is None:
            return JSONResponse({"error": "unknown session"}, status_code=404)
        self.outcomes.append(Outcome(st.key, st.holdout, bool(d.get("success")), st.cost,
                                     self.clock() - st.started))
        self.horizon.lengths.append(st.n)
        self.gap_model = GapModel(self.gap_model.gaps + st.gaps)
        return JSONResponse({"ok": True})

    async def stats(self, request: Request) -> Response:
        sess = {k: {"holdout": s.holdout, "requests": s.n, "cost": round(s.cost), "removed": len(s.removed),
                    "edit_events": s.edit_events, "retrieve_calls": s.retrieve_calls, "pings": s.pings,
                    "caution": round(s.budget.caution, 2), "usage": s.usage_totals}
                for k, s in self.sessions.items()}
        return JSONResponse({"sessions": sess, "quality": compare(self.outcomes),
                             "layout_findings": [f.__dict__ for f in self.stabilizer.findings[-50:]],
                             "events": self.events[-200:]})

    def app(self) -> Starlette:
        return Starlette(routes=[Route("/v1/messages", self.messages, methods=["POST"]),
                                 Route("/cc/outcome", self.outcome, methods=["POST"]),
                                 Route("/cc/stats", self.stats, methods=["GET"])])
