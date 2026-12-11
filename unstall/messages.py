"""Reading OpenAI chat-completions message lists as agent attempts.

Vocabulary:
  anchor   messages before the first assistant message: system / developer prompt + the task.
           Never changed by any policy, so it stays prefix-cached in the engine.
  turn     one assistant message plus everything up to the next assistant message
           (tool results, user feedback).
  check    a tool result (or a user feedback message) that carries a verdict: tests passed / failed,
           build failed, traceback, exit code ... (unstall.outcome.classify_result).
  attempt  the turns up to and including one failed or passed check. Policies cut at attempt
           boundaries, which are always assistant-message boundaries, so tool_call / tool message
           pairs are never split.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from .outcome import Event, classify_result, failure_signature


def content_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") in ("text", "input_text", "output_text"):
                    out.append(str(part.get("text", "")))
            elif isinstance(part, str):
                out.append(part)
        return "\n".join(out)
    return str(content)


def _args(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        v = json.loads(raw or "{}")
        return v if isinstance(v, dict) else {"value": v}
    except (TypeError, ValueError):
        return {"raw": str(raw)[:2000]}


@dataclass
class Check:
    turn: int            # index into Parsed.turns
    verdict: str         # pass | fail
    text: str
    signature: str


@dataclass
class Parsed:
    anchor_end: int
    turns: list[tuple[int, int]] = field(default_factory=list)   # (start, end) message index ranges
    events: list[Event] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)

    def trailing_failures(self) -> int:
        n = 0
        for c in reversed(self.checks):
            if c.verdict == "pass":
                break
            n += 1
        return n

    def attempts(self) -> list[tuple[int, int, Check | None]]:
        """Message ranges of attempts: (start, end, closing check). The last one may be open (no check)."""
        out, start = [], self.anchor_end
        for c in self.checks:
            end = self.turns[c.turn][1]
            if end > start:
                out.append((start, end, c))
                start = end
        if self.turns and self.turns[-1][1] > start:
            out.append((start, self.turns[-1][1], None))
        return out


def _is_feedback(text: str) -> str | None:
    """A user message that is really test output (agents without tool calling paste results as user turns)."""
    return classify_result("run_tests", text, None) if text else None


def parse(messages: list[dict]) -> Parsed:
    anchor_end = len(messages)
    for i, m in enumerate(messages):
        if m.get("role") == "assistant":
            anchor_end = i
            break
    p = Parsed(anchor_end=anchor_end)
    names: dict[str, str] = {}
    last_cmd: dict[str, str] = {}
    turn = -1
    for i, m in enumerate(messages):
        role = m.get("role")
        text = content_text(m.get("content"))
        if role in ("system", "developer"):
            continue
        if role == "assistant":
            if turn >= 0:
                p.turns[turn] = (p.turns[turn][0], i)
            p.turns.append((i, len(messages)))
            turn += 1
            p.events.append(Event("assistant", text))
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                name, args = fn.get("name", "tool"), _args(fn.get("arguments"))
                names[tc.get("id", "")] = name
                last_cmd[tc.get("id", "")] = str(args.get("command") or args.get("cmd") or name)
                p.events.append(Event("tool_call", tool=name, args=args))
            if m.get("function_call"):                       # legacy single function call
                fn = m["function_call"]
                p.events.append(Event("tool_call", tool=fn.get("name", "tool"), args=_args(fn.get("arguments"))))
        elif role in ("tool", "function"):
            tid = m.get("tool_call_id", "")
            name = names.get(tid, m.get("name", "tool"))
            p.events.append(Event("tool_result", text, tool=name))
            v = classify_result(last_cmd.get(tid, name), text, None)
            if v and turn >= 0:
                p.checks.append(Check(turn, v, text, failure_signature(text) if v == "fail" else ""))
        elif role == "user":
            v = _is_feedback(text) if turn >= 0 else None
            if v:
                p.events.append(Event("tool_call", tool="feedback", args={"command": "run_tests"}))
                p.events.append(Event("tool_result", text, tool="feedback"))
                p.checks.append(Check(turn, v, text, failure_signature(text) if v == "fail" else ""))
            else:
                p.events.append(Event("user", text))
    return p


def fingerprint(messages: list[dict]) -> str:
    """Stable hash of a message prefix (used to recognise the history a restart cut away)."""
    h = hashlib.sha256()
    for m in messages:
        h.update(json.dumps({"r": m.get("role"), "c": m.get("content"), "t": m.get("tool_calls"),
                             "i": m.get("tool_call_id")}, sort_keys=True, default=str).encode())
        h.update(b"\x00")
    return h.hexdigest()


def attempt_summary(messages: list[dict], start: int, end: int) -> str:
    """What an attempt did, for the digest: assistant text / tool calls, condensed."""
    parts = []
    for m in messages[start:end]:
        if m.get("role") != "assistant":
            continue
        t = content_text(m.get("content")).strip()
        if t:
            parts.append(t)
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") or {}
            parts.append(f"{fn.get('name')}({str(fn.get('arguments', ''))[:300]})")
    return "\n".join(parts)


def approx_tokens(messages: list[dict]) -> int:
    return sum(len(content_text(m.get("content"))) + len(json.dumps(m.get("tool_calls") or "")) for m in messages) // 4
