"""A fake Anthropic Messages API with exact-prefix caching, TTLs and scripted replies."""
from __future__ import annotations

import json
from typing import Callable

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

from cacc.cachesim import PrefixCache
from cacc.pricing import ANTHROPIC, PriceModel
from cacc.sse import message_to_sse


class Clock:
    def __init__(self, t: float = 1_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def _strip_cc(o):
    """cache_control is a marker, not part of the cached content."""
    if isinstance(o, dict):
        return {k: _strip_cc(v) for k, v in o.items() if k != "cache_control"}
    if isinstance(o, list):
        return [_strip_cc(v) for v in o]
    return o


def segments(body: dict) -> list[tuple[str, int]]:
    body = _strip_cc(body)
    top = json.dumps([body.get("system"), body.get("tools")], sort_keys=True)
    seq = [("top:" + top, len(top) // 4 + 1)]
    for m in body.get("messages") or []:
        s = json.dumps(m, sort_keys=True)
        seq.append((s, len(s) // 4 + 1))
    return seq


def last_ttl(body: dict) -> str:
    ttl = "5m"
    for m in body.get("messages") or []:
        if isinstance(m.get("content"), list):
            for c in m["content"]:
                if isinstance(c, dict) and isinstance(c.get("cache_control"), dict):
                    ttl = c["cache_control"].get("ttl", "5m")
    return ttl


class MockAnthropic:
    def __init__(self, clock: Clock, price: PriceModel = ANTHROPIC,
                 responder: Callable[[dict], list[dict]] | None = None):
        self.clock = clock
        self.cache = PrefixCache(price)
        self.bodies: list[dict] = []
        self.usages: list[dict] = []
        self.responder = responder or (lambda body: [{"type": "text", "text": "ok"}])
        self.reject_max_tokens_1 = False

    async def messages(self, request: Request):
        body = await request.json()
        self.bodies.append(body)
        if self.reject_max_tokens_1 and body.get("max_tokens") == 1:
            return JSONResponse({"type": "error", "error": {"type": "invalid_request_error",
                                                            "message": "max_tokens too small"}}, status_code=400)
        ttl = last_ttl(body)
        cr = self.cache.request(segments(body), self.clock(), ttl)
        content = self.responder(body)
        out = sum(len(json.dumps(c)) // 4 + 1 for c in content)
        usage = {"input_tokens": 0, "cache_read_input_tokens": cr.hit_tokens,
                 "cache_creation_input_tokens": cr.write_tokens, "output_tokens": out,
                 "cache_creation": {"ephemeral_5m_input_tokens": cr.write_tokens if ttl == "5m" else 0,
                                    "ephemeral_1h_input_tokens": cr.write_tokens if ttl == "1h" else 0}}
        self.usages.append(usage)
        stop = "tool_use" if any(c.get("type") == "tool_use" for c in content) else "end_turn"
        msg = {"id": f"msg_{len(self.bodies)}", "type": "message", "role": "assistant",
               "model": body.get("model", "mock"), "content": content, "stop_reason": stop,
               "stop_sequence": None, "usage": usage}
        if body.get("stream"):
            return StreamingResponse(iter(list(message_to_sse(msg))), media_type="text/event-stream")
        return JSONResponse(msg)

    def app(self) -> Starlette:
        return Starlette(routes=[Route("/v1/messages", self.messages, methods=["POST"])])
