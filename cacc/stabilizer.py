"""Layout stabilizer: find content near the top of the prompt that changes every turn.

Each volatile byte in the stable top (system prompt, tool definitions) forces a full cache
rewrite on every request. The stabilizer diffs successive requests of a session, reports the
first differing offset, and can (opt-in) canonicalise two common causes:
  * tool definitions sent in a different order each turn  -> sort by name
  * timestamps / UUIDs inside the system prompt           -> moved to a trailing system block
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

VOLATILE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?\b"     # ISO time
    r"|\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"             # UUID
    r"|\b1[6-9]\d{8}(\d{3})?\b",                                                    # unix epoch
    re.I)


def _system_text(system: Any) -> str:
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        return "\n".join(s.get("text", "") for s in system if isinstance(s, dict))
    return ""


@dataclass
class Finding:
    where: str
    detail: str


@dataclass
class LayoutStabilizer:
    canonicalize: bool = False
    _last_top: dict[str, str] = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)

    def observe(self, session: str, body: dict) -> list[Finding]:
        """Compare this request's stable top with the previous one of the session."""
        top = json.dumps({"system": body.get("system"), "tools": body.get("tools")},
                         sort_keys=False, ensure_ascii=False)
        prev = self._last_top.get(session)
        self._last_top[session] = top
        new: list[Finding] = []
        if prev is not None and prev != top:
            pj = json.loads(prev)
            tools_prev = [t.get("name") for t in pj.get("tools") or []]
            tools_now = [t.get("name") for t in body.get("tools") or []]
            if sorted(tools_prev) == sorted(tools_now) and tools_prev != tools_now:
                new.append(Finding("tools", "tool definitions reordered between turns"))
            sp = json.dumps(pj.get("system"), ensure_ascii=False)
            sn = json.dumps(body.get("system"), ensure_ascii=False)
            if sp != sn or not new:
                a, b = (sp, sn) if sp != sn else (prev, top)
                i = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                new.append(Finding("top", f"stable top changed at byte {i}: ...{b[max(0, i - 40):i + 40]!r}"))
        for m in VOLATILE.finditer(_system_text(body.get("system"))):
            new.append(Finding("system", f"volatile value in system prompt: {m.group(0)}"))
            break
        self.findings.extend(new)
        return new

    def apply(self, body: dict) -> dict:
        if not self.canonicalize:
            return body
        body = dict(body)
        if isinstance(body.get("tools"), list):
            body["tools"] = sorted(body["tools"], key=lambda t: str(t.get("name", "")))
        sys = body.get("system")
        if isinstance(sys, list) and sys:
            moved: list[str] = []
            new_sys = []
            for s in sys:
                if isinstance(s, dict) and s.get("type") == "text":
                    txt = s["text"]
                    vals = [m.group(0) for m in VOLATILE.finditer(txt)]
                    if vals:
                        moved.extend(vals)
                        s = {**s, "text": VOLATILE.sub("<see end of system prompt>", txt)}
                new_sys.append(s)
            if moved:
                new_sys.append({"type": "text", "text": "Values referenced above: " + ", ".join(moved)})
                body["system"] = new_sys
        elif isinstance(sys, str):
            vals = [m.group(0) for m in VOLATILE.finditer(sys)]
            if vals:
                body["system"] = [{"type": "text", "text": VOLATILE.sub("<see end of system prompt>", sys)},
                                  {"type": "text", "text": "Values referenced above: " + ", ".join(vals)}]
        return body
