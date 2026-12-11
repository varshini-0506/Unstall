"""Anthropic Messages SSE helpers: synthesize a stream from a full message, and parse one back."""
from __future__ import annotations

import json
from typing import Iterator


def _ev(name: str, data: dict) -> bytes:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


def message_to_sse(msg: dict) -> Iterator[bytes]:
    usage = dict(msg.get("usage") or {})
    start = {k: v for k, v in msg.items() if k not in ("content", "stop_reason", "stop_sequence")}
    start.update(content=[], stop_reason=None, stop_sequence=None,
                 usage={**usage, "output_tokens": 1})
    yield _ev("message_start", {"type": "message_start", "message": start})
    for i, c in enumerate(msg.get("content") or []):
        t = c.get("type")
        if t == "text":
            yield _ev("content_block_start", {"type": "content_block_start", "index": i,
                                              "content_block": {"type": "text", "text": ""}})
            yield _ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                              "delta": {"type": "text_delta", "text": c.get("text", "")}})
        elif t in ("tool_use", "server_tool_use"):
            yield _ev("content_block_start", {"type": "content_block_start", "index": i,
                                              "content_block": {"type": t, "id": c["id"], "name": c["name"],
                                                                "input": {}}})
            yield _ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                              "delta": {"type": "input_json_delta",
                                                        "partial_json": json.dumps(c.get("input", {}))}})
        elif t == "thinking":
            yield _ev("content_block_start", {"type": "content_block_start", "index": i,
                                              "content_block": {"type": "thinking", "thinking": "",
                                                                "signature": ""}})
            yield _ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                              "delta": {"type": "thinking_delta", "thinking": c.get("thinking", "")}})
            if c.get("signature"):
                yield _ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                                  "delta": {"type": "signature_delta", "signature": c["signature"]}})
        else:
            yield _ev("content_block_start", {"type": "content_block_start", "index": i, "content_block": c})
        yield _ev("content_block_stop", {"type": "content_block_stop", "index": i})
    yield _ev("message_delta", {"type": "message_delta",
                                "delta": {"stop_reason": msg.get("stop_reason"),
                                          "stop_sequence": msg.get("stop_sequence")},
                                "usage": {"output_tokens": usage.get("output_tokens", 0)}})
    yield _ev("message_stop", {"type": "message_stop"})


class SSEAccumulator:
    """Feed raw SSE bytes; rebuilds the final message (used for stats on passthrough streams)."""

    def __init__(self) -> None:
        self._buf = ""
        self.message: dict = {}
        self._partial: dict[int, str] = {}

    def feed(self, chunk: bytes) -> None:
        self._buf += chunk.decode("utf-8", errors="replace")
        while "\n\n" in self._buf:
            raw, self._buf = self._buf.split("\n\n", 1)
            data = "".join(line[5:].strip() for line in raw.splitlines() if line.startswith("data:"))
            if data:
                try:
                    self._handle(json.loads(data))
                except json.JSONDecodeError:
                    pass

    def _handle(self, ev: dict) -> None:
        t = ev.get("type")
        if t == "message_start":
            self.message = dict(ev["message"])
            self.message["content"] = []
        elif t == "content_block_start":
            self.message.setdefault("content", []).append(dict(ev["content_block"]))
        elif t == "content_block_delta":
            i, d = ev["index"], ev["delta"]
            blk = self.message["content"][i]
            if d["type"] == "text_delta":
                blk["text"] = blk.get("text", "") + d["text"]
            elif d["type"] == "input_json_delta":
                self._partial[i] = self._partial.get(i, "") + d["partial_json"]
            elif d["type"] == "thinking_delta":
                blk["thinking"] = blk.get("thinking", "") + d["thinking"]
            elif d["type"] == "signature_delta":
                blk["signature"] = d["signature"]
        elif t == "content_block_stop":
            i = ev["index"]
            if i in self._partial:
                try:
                    self.message["content"][i]["input"] = json.loads(self._partial.pop(i) or "{}")
                except json.JSONDecodeError:
                    pass
        elif t == "message_delta":
            self.message.update(ev.get("delta") or {})
            u = self.message.setdefault("usage", {})
            u.update(ev.get("usage") or {})
