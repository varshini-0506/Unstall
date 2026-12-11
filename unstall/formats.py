"""Wire formats: OpenAI Chat Completions, Anthropic Messages, OpenAI Responses.

Policies work on one internal shape, the Chat Completions message list. Each format converts its
request into that shape (every converted message remembers the native items it came from, `_src`),
and converts a rewritten list back. Policies only remove whole attempts (cut at assistant-message
boundaries) and insert plain user messages, so the native request is rebuilt from untouched
original items plus inserted text messages: nothing the client sent is re-encoded.

Each format also knows how to read usage (also from a stream), how to make sure a stream reports
usage, and how to answer a `stop` without calling the engine.
"""
from __future__ import annotations

import json
import time

from unstall.messages import content_text


def _norm_usage(prompt: int, completion: int, cached: int) -> dict:
    return {"prompt_tokens": int(prompt or 0), "completion_tokens": int(completion or 0),
            "prompt_tokens_details": {"cached_tokens": int(cached or 0)}}


class Format:
    name = ""
    route = ""

    def to_chat(self, body: dict) -> list[dict] | None:
        """Chat-shaped messages, or None if policies cannot apply (e.g. server-side history)."""
        raise NotImplementedError

    def from_chat(self, body: dict, chat: list[dict]) -> dict:
        raise NotImplementedError

    def has_tools(self, body: dict) -> bool:
        return bool(body.get("tools") or body.get("functions"))

    def usage(self, obj: dict) -> dict | None:
        raise NotImplementedError

    def prepare_stream(self, body: dict) -> tuple[dict, bool]:
        """(body to send, did the client itself ask for usage in the stream)."""
        return body, True

    def stream_event(self, ev: bytes, want_usage: bool, acc: dict) -> bytes | None:
        """Inspect one SSE event; update acc['usage'] / acc['logprobs']; return bytes to forward or None."""
        return ev + b"\n\n"

    def stop_json(self, body: dict, text: str) -> dict:
        raise NotImplementedError

    def stop_stream(self, body: dict, text: str):
        raise NotImplementedError

    def set_temperature(self, body: dict, t: float) -> dict:
        return {**body, "temperature": t}


def _sse(data: dict, event: str | None = None) -> str:
    head = f"event: {event}\n" if event else ""
    return head + "data: " + json.dumps(data) + "\n\n"


def _data_obj(ev: bytes):
    for line in ev.split(b"\n"):
        if line.startswith(b"data:"):
            data = line[5:].strip()
            if not data or data == b"[DONE]":
                return None
            try:
                return json.loads(data)
            except ValueError:
                return None
    return None


# ---------------------------------------------------------------- OpenAI chat completions

class ChatFormat(Format):
    name, route = "chat", "/v1/chat/completions"

    def to_chat(self, body):
        msgs = body.get("messages")
        return msgs if isinstance(msgs, list) and all(isinstance(m, dict) for m in msgs) else None

    def from_chat(self, body, chat):
        return {**body, "messages": [{k: v for k, v in m.items() if k != "_src"} for m in chat]}

    def usage(self, obj):
        return obj.get("usage") if isinstance(obj, dict) else None

    def prepare_stream(self, body):
        want = bool((body.get("stream_options") or {}).get("include_usage"))
        if not want:
            body = {**body, "stream_options": {**(body.get("stream_options") or {}), "include_usage": True}}
        return body, want

    def stream_event(self, ev, want_usage, acc):
        obj = _data_obj(ev)
        if not isinstance(obj, dict):
            return ev + b"\n\n"
        changed = False
        usage = obj.get("usage")
        if usage:
            acc["usage"] = usage
            if not want_usage:
                if not obj.get("choices"):
                    return None
                obj.pop("usage", None)
                changed = True
        for ch in obj.get("choices") or []:
            lp = ch.get("logprobs")
            if isinstance(lp, dict):
                acc.setdefault("logprobs", []).extend(x.get("logprob") for x in lp.get("content") or []
                                                      if isinstance(x, dict) and x.get("logprob") is not None)
                if acc.get("strip_logprobs"):
                    ch.pop("logprobs", None)
                    changed = True
        return (b"data: " + json.dumps(obj).encode() + b"\n\n") if changed else ev + b"\n\n"

    def stop_json(self, body, text):
        now = int(time.time())
        return {"id": f"chatcmpl-unstall-{now}", "object": "chat.completion", "created": now,
                "model": body.get("model", ""), "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}

    def stop_stream(self, body, text):
        now = int(time.time())
        rid, model = f"chatcmpl-unstall-{now}", body.get("model", "")

        def chunk(delta, finish=None, **extra):
            return _sse({"id": rid, "object": "chat.completion.chunk", "created": now, "model": model,
                         "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra})
        yield chunk({"role": "assistant", "content": ""})
        yield chunk({"content": text})
        yield chunk({}, "stop")
        if (body.get("stream_options") or {}).get("include_usage"):
            yield _sse({"id": rid, "object": "chat.completion.chunk", "created": now, "model": model, "choices": [],
                        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}})
        yield "data: [DONE]\n\n"


# ---------------------------------------------------------------- Anthropic messages

def _block_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(b.get("text", "")) for b in content if isinstance(b, dict) and b.get("type") == "text")
    return ""


class AnthropicFormat(Format):
    name, route = "anthropic", "/v1/messages"

    def to_chat(self, body):
        msgs = body.get("messages")
        if not isinstance(msgs, list):
            return None
        out: list[dict] = []
        if body.get("system"):
            out.append({"role": "system", "content": _block_text(body["system"]), "_src": []})
        for i, m in enumerate(msgs):
            if not isinstance(m, dict):
                return None
            c = m.get("content")
            if m.get("role") == "assistant":
                calls = []
                if isinstance(c, list):
                    for b in c:
                        if isinstance(b, dict) and b.get("type") == "tool_use":
                            calls.append({"id": b.get("id", ""), "type": "function",
                                          "function": {"name": b.get("name", ""), "arguments": json.dumps(b.get("input", {}))}})
                d = {"role": "assistant", "content": _block_text(c), "_src": [i]}
                if calls:
                    d["tool_calls"] = calls
                out.append(d)
            else:
                emitted = False
                if isinstance(c, list):
                    for b in c:
                        if isinstance(b, dict) and b.get("type") == "tool_result":
                            out.append({"role": "tool", "tool_call_id": b.get("tool_use_id", ""),
                                        "content": _block_text(b.get("content")) or str(b.get("content", "")),
                                        "_src": [i]})
                            emitted = True
                text = _block_text(c)
                if text or not emitted:
                    out.append({"role": "user", "content": text, "_src": [i]})
        return out

    def from_chat(self, body, chat):
        native, seen = [], set()
        src_msgs = body.get("messages") or []
        for m in chat:
            src = m.get("_src")
            if src is None:
                if m.get("role") != "system":
                    native.append({"role": "user", "content": content_text(m.get("content"))})
                continue
            for i in src:
                if i not in seen:
                    seen.add(i)
                    native.append(src_msgs[i])
        # Anthropic requires the first message to be from the user and roles to alternate in many
        # implementations: merge an inserted text message into a neighbouring user message if needed
        merged: list[dict] = []
        for m in native:
            if merged and merged[-1]["role"] == "user" and m["role"] == "user":
                a, b = merged[-1]["content"], m["content"]
                a = a if isinstance(a, list) else [{"type": "text", "text": a}]
                b = b if isinstance(b, list) else [{"type": "text", "text": b}]
                merged[-1] = {**merged[-1], "content": a + b}
            else:
                merged.append(m)
        return {**body, "messages": merged}

    def usage(self, obj):
        u = obj.get("usage") if isinstance(obj, dict) else None
        if not u:
            return None
        cached = u.get("cache_read_input_tokens") or 0
        prompt = (u.get("input_tokens") or 0) + cached + (u.get("cache_creation_input_tokens") or 0)
        return _norm_usage(prompt, u.get("output_tokens"), cached)

    def stream_event(self, ev, want_usage, acc):
        obj = _data_obj(ev)
        if isinstance(obj, dict):
            if obj.get("type") == "message_start":
                u = (obj.get("message") or {}).get("usage") or {}
                acc["a_in"] = (u.get("input_tokens") or 0) + (u.get("cache_read_input_tokens") or 0) + \
                              (u.get("cache_creation_input_tokens") or 0)
                acc["a_cached"] = u.get("cache_read_input_tokens") or 0
                acc["a_out"] = u.get("output_tokens") or 0
            elif obj.get("type") == "message_delta":
                u = obj.get("usage") or {}
                acc["a_out"] = u.get("output_tokens", acc.get("a_out", 0))
            if "a_in" in acc:
                acc["usage"] = _norm_usage(acc["a_in"], acc.get("a_out", 0), acc.get("a_cached", 0))
        return ev + b"\n\n"

    def stop_json(self, body, text):
        return {"id": f"msg_unstall_{int(time.time())}", "type": "message", "role": "assistant",
                "model": body.get("model", ""), "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn", "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}

    def stop_stream(self, body, text):
        msg = self.stop_json(body, "")
        msg["content"], msg["stop_reason"] = [], None
        yield _sse({"type": "message_start", "message": msg}, "message_start")
        yield _sse({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
                   "content_block_start")
        yield _sse({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
                   "content_block_delta")
        yield _sse({"type": "content_block_stop", "index": 0}, "content_block_stop")
        yield _sse({"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": 0}}, "message_delta")
        yield _sse({"type": "message_stop"}, "message_stop")


# ---------------------------------------------------------------- OpenAI responses

class ResponsesFormat(Format):
    name, route = "responses", "/v1/responses"

    def to_chat(self, body):
        if body.get("previous_response_id") or body.get("conversation"):
            return None                                   # history lives on the server
        inp = body.get("input")
        if not isinstance(inp, list):
            return None                                   # a single string: nothing to manage
        out: list[dict] = []
        if body.get("instructions"):
            out.append({"role": "system", "content": str(body["instructions"]), "_src": []})
        pending: list[int] = []                           # items with no chat equivalent (reasoning ...)
        for i, it in enumerate(inp):
            if not isinstance(it, dict):
                return None
            typ = it.get("type") or ("message" if "role" in it else "")
            if typ == "message":
                role = it.get("role", "user")
                out.append({"role": "system" if role in ("system", "developer") else role,
                            "content": content_text(it.get("content")), "_src": pending + [i]})
                pending = []
            elif typ == "function_call":
                prev = out[-1] if out else None
                call = {"id": it.get("call_id", ""), "type": "function",
                        "function": {"name": it.get("name", ""), "arguments": it.get("arguments", "{}")}}
                if prev is not None and prev["role"] == "assistant" and not pending and prev["_src"] \
                        and prev["_src"][-1] == i - 1:      # consecutive calls of one assistant turn
                    prev.setdefault("tool_calls", []).append(call)
                    prev["_src"].append(i)
                else:
                    out.append({"role": "assistant", "content": "", "tool_calls": [call], "_src": pending + [i]})
                pending = []
            elif typ == "function_call_output":
                out.append({"role": "tool", "tool_call_id": it.get("call_id", ""),
                            "content": it.get("output") if isinstance(it.get("output"), str) else json.dumps(it.get("output")),
                            "_src": pending + [i]})
                pending = []
            else:
                pending.append(i)
        if pending and out:
            out[-1]["_src"] += pending
        return out

    def from_chat(self, body, chat):
        inp, seen = [], set()
        src_items = body.get("input") or []
        for m in chat:
            src = m.get("_src")
            if src is None:
                if m.get("role") != "system":
                    inp.append({"role": "user", "content": content_text(m.get("content"))})
                continue
            for i in src:
                if i not in seen:
                    seen.add(i)
                    inp.append(src_items[i])
        return {**body, "input": inp}

    def usage(self, obj):
        if not isinstance(obj, dict):
            return None
        u = obj.get("usage") or (obj.get("response") or {}).get("usage")
        if not u:
            return None
        return _norm_usage(u.get("input_tokens"), u.get("output_tokens"),
                           (u.get("input_tokens_details") or {}).get("cached_tokens"))

    def stream_event(self, ev, want_usage, acc):
        obj = _data_obj(ev)
        if isinstance(obj, dict) and obj.get("type") in ("response.completed", "response.incomplete", "response.failed"):
            u = self.usage(obj)
            if u:
                acc["usage"] = u
        return ev + b"\n\n"

    def stop_json(self, body, text):
        now = int(time.time())
        return {"id": f"resp_unstall_{now}", "object": "response", "created_at": now, "status": "completed",
                "model": body.get("model", ""), "output": [
                    {"type": "message", "id": f"msg_unstall_{now}", "status": "completed", "role": "assistant",
                     "content": [{"type": "output_text", "text": text, "annotations": []}]}],
                "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}}

    def stop_stream(self, body, text):
        resp = self.stop_json(body, text)
        empty = {**resp, "status": "in_progress", "output": []}
        yield _sse({"type": "response.created", "response": empty}, "response.created")
        item = resp["output"][0]
        yield _sse({"type": "response.output_item.added", "output_index": 0,
                    "item": {**item, "status": "in_progress", "content": []}}, "response.output_item.added")
        yield _sse({"type": "response.output_text.delta", "item_id": item["id"], "output_index": 0,
                    "content_index": 0, "delta": text}, "response.output_text.delta")
        yield _sse({"type": "response.output_text.done", "item_id": item["id"], "output_index": 0,
                    "content_index": 0, "text": text}, "response.output_text.done")
        yield _sse({"type": "response.output_item.done", "output_index": 0, "item": item}, "response.output_item.done")
        yield _sse({"type": "response.completed", "response": resp}, "response.completed")


FORMATS = {f.route: f for f in (ChatFormat(), AnthropicFormat(), ResponsesFormat())}
