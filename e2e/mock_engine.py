"""A CPU mock of an OpenAI/Anthropic-compatible engine, for testing the gateway end to end without a GPU.

Speaks /v1/chat/completions, /v1/messages, /v1/responses (stream and non-stream), /v1/models,
/health, /tokenize. It plays a coding agent's model on the toy tasks (agentbench/tasks.py):

  * it answers with a correct function (a lookup table of every test input) or a wrong one
  * fresh context: correct with p = 0.45 (+0.15 at temperature >= 1.0)
  * after failures in the context it anchors on its mistakes: p = 0.12
so fresh restarts genuinely help, like with the real models in the testbed. Seeded requests draw
from (seed, context), so they are reproducible; unseeded requests sample randomly.

Usage reports simulate automatic prefix caching: the cached part of a prompt is the longest prefix
(in whole messages) seen before. Token counts are characters / 4.

    python -m e2e.mock_engine --port 18100
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import re
import time

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, StreamingResponse
from starlette.routing import Route

from agentbench.tasks import TASKS

BY_FN = {t.signature.split("(")[0].replace("def ", "").strip(): t for t in TASKS}
SEEN_PREFIXES: set[str] = set()
STATS = {"requests": 0}


def _text(c) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        out = []
        for b in c:
            if isinstance(b, dict):
                out.append(str(b.get("text") or b.get("content") or b.get("output") or ""))
        return "\n".join(out)
    return "" if c is None else str(c)


def _code(task, correct: bool) -> str:
    fn = task.signature.split("(")[0].replace("def ", "").strip()
    if not correct:
        return f"```python\ndef {fn}(*args):\n    return None\n```"
    table = {repr(tuple(a)): task.ref(*a) for a in list(task.visible) + list(task.hidden)}
    body = "{" + ", ".join(f"{k!r}: {v!r}" for k, v in table.items()) + "}"
    return f"```python\ndef {fn}(*args):\n    table = {body}\n    return table[repr(tuple(args))]\n```"


def model_reply(texts: list[str], seed, temperature: float) -> str:
    joined = "\n".join(texts)
    task = None
    for fn, t in BY_FN.items():
        if re.search(rf"\b{re.escape(fn)}\(", joined):
            task = t
            break
    if task is None:
        return "OK"
    fails = len(re.findall(r"\d+ failed", joined))
    p = 0.12 if fails else 0.45 + (0.15 if temperature >= 1.0 else 0.0)
    if seed is None:                       # unseeded request: sample like a real engine
        return _code(task, random.random() < p)
    h = hashlib.sha256(f"{seed}|{len(texts)}|{fails}|{joined[-200:]}".encode()).hexdigest()
    return _code(task, random.Random(int(h[:8], 16)).random() < p)


def usage_for(texts: list[str], reply: str) -> tuple[int, int, int]:
    prompt = sum(len(t) for t in texts) // 4 + 4 * len(texts)
    cached, acc = 0, ""
    for t in texts:
        acc += t + "\x00"
        k = hashlib.sha1(acc.encode()).hexdigest()
        if k in SEEN_PREFIXES:
            cached = len(acc) // 4
        SEEN_PREFIXES.add(k)
    return prompt, min(cached, prompt), len(reply) // 4 + 1


def _lp(reply: str) -> list[dict]:
    return [{"token": w, "logprob": -0.05 - 0.01 * (i % 7)} for i, w in enumerate(reply.split()[:200])]


async def chat(req: Request):
    b = await req.json()
    STATS["requests"] += 1
    texts = []
    for m in b.get("messages", []):
        texts.append(_text(m.get("content")) + json.dumps(m.get("tool_calls") or ""))
    reply = model_reply(texts, b.get("seed"), float(b.get("temperature", 0.7)))
    pt, ct_cached, ct = usage_for(texts, reply)
    usage = {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct,
             "prompt_tokens_details": {"cached_tokens": ct_cached}}
    await asyncio.sleep(0.002 * (pt - ct_cached) / 100 + 0.01)
    lp = {"content": _lp(reply)} if b.get("logprobs") else None
    if not b.get("stream"):
        return JSONResponse({"id": "chatcmpl-mock", "object": "chat.completion", "created": int(time.time()),
                             "model": b.get("model"), "choices": [{"index": 0, "message": {"role": "assistant", "content": reply},
                                                                   "logprobs": lp, "finish_reason": "stop"}],
                             "usage": usage})

    async def gen():
        parts = [reply[i:i + 40] for i in range(0, len(reply), 40)] or [""]
        for i, p in enumerate(parts):
            ch = {"index": 0, "delta": {"content": p} if i else {"role": "assistant", "content": p}, "finish_reason": None}
            if lp:
                ch["logprobs"] = {"content": _lp(p)}
            yield "data: " + json.dumps({"id": "c", "object": "chat.completion.chunk", "choices": [ch]}) + "\n\n"
        yield "data: " + json.dumps({"id": "c", "object": "chat.completion.chunk",
                                     "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}) + "\n\n"
        if (b.get("stream_options") or {}).get("include_usage"):
            yield "data: " + json.dumps({"id": "c", "object": "chat.completion.chunk", "choices": [], "usage": usage}) + "\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")


async def messages(req: Request):
    b = await req.json()
    STATS["requests"] += 1
    texts = [_text(b.get("system"))] + [_text(m.get("content")) for m in b.get("messages", [])]
    reply = model_reply(texts, None, float(b.get("temperature", 0.7)))
    pt, cached, ct = usage_for(texts, reply)
    usage = {"input_tokens": pt - cached, "cache_read_input_tokens": cached, "cache_creation_input_tokens": 0,
             "output_tokens": ct}
    msg = {"id": "msg_mock", "type": "message", "role": "assistant", "model": b.get("model"),
           "content": [{"type": "text", "text": reply}], "stop_reason": "end_turn", "stop_sequence": None, "usage": usage}
    if not b.get("stream"):
        return JSONResponse(msg)

    def ev(name, data):
        return f"event: {name}\ndata: {json.dumps(data)}\n\n"

    async def gen():
        start = {**msg, "content": [], "stop_reason": None, "usage": {**usage, "output_tokens": 1}}
        yield ev("message_start", {"type": "message_start", "message": start})
        yield ev("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
        yield ev("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": reply}})
        yield ev("content_block_stop", {"type": "content_block_stop", "index": 0})
        yield ev("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": ct}})
        yield ev("message_stop", {"type": "message_stop"})
    return StreamingResponse(gen(), media_type="text/event-stream")


async def responses(req: Request):
    b = await req.json()
    STATS["requests"] += 1
    inp = b.get("input")
    items = inp if isinstance(inp, list) else [{"role": "user", "content": inp}]
    texts = [_text(b.get("instructions"))] + [_text(it.get("content") or it.get("output") or it.get("arguments")) for it in items]
    reply = model_reply(texts, None, float(b.get("temperature", 0.7)))
    pt, cached, ct = usage_for(texts, reply)
    resp = {"id": "resp_mock", "object": "response", "status": "completed", "model": b.get("model"),
            "output": [{"type": "message", "id": "m1", "role": "assistant", "status": "completed",
                        "content": [{"type": "output_text", "text": reply, "annotations": []}]}],
            "usage": {"input_tokens": pt, "output_tokens": ct, "total_tokens": pt + ct,
                      "input_tokens_details": {"cached_tokens": cached}}}
    if not b.get("stream"):
        return JSONResponse(resp)

    async def gen():
        yield "event: response.created\ndata: " + json.dumps({"type": "response.created", "response": {**resp, "status": "in_progress", "output": []}}) + "\n\n"
        yield "event: response.output_text.delta\ndata: " + json.dumps({"type": "response.output_text.delta", "delta": reply}) + "\n\n"
        yield "event: response.completed\ndata: " + json.dumps({"type": "response.completed", "response": resp}) + "\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")


async def models(_req):
    return JSONResponse({"object": "list", "data": [{"id": "mock-coder", "object": "model"}]})


async def health(_req):
    return PlainTextResponse("ok")


async def stats(_req):
    return JSONResponse(STATS)


async def tokenize(req: Request):
    b = await req.json()
    return JSONResponse({"count": len(str(b.get("prompt", ""))) // 4})


app = Starlette(routes=[
    Route("/v1/chat/completions", chat, methods=["POST"]), Route("/v1/messages", messages, methods=["POST"]),
    Route("/v1/responses", responses, methods=["POST"]), Route("/v1/models", models), Route("/health", health),
    Route("/tokenize", tokenize, methods=["POST"]), Route("/mock/stats", stats)])


if __name__ == "__main__":
    import uvicorn
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18100)
    a = ap.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
