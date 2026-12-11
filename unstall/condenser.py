"""Failure-loop condenser.

When an agent keeps failing, its context fills with near-identical failed attempts and their
logs. Deleting them makes agents repeat the same mistakes (the context that produced the failure
comes back); keeping them costs prefill and attention. The condenser keeps the *information* and
drops the bulk: each failed attempt becomes one line saying what the attempt did differently and
what the checker answered. The latest attempt and its full feedback stay verbatim.
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

from .outcome import failure_signature


@dataclass
class Attempt:
    action: str        # code written / command run
    feedback: str      # tool output it received


def _key_line(feedback: str, limit: int = 160) -> str:
    lines = [ln.strip() for ln in feedback.splitlines() if ln.strip()]
    for ln in lines:
        if re.search(r"(expected|got|assert|Error|FAILED|error)", ln):
            return ln[:limit]
    return (lines[-1] if lines else "")[:limit]


def _change_summary(prev: str | None, cur: str, limit: int = 120) -> str:
    """Short description of what this attempt changed relative to the previous one."""
    if prev is None:
        body = [ln.strip() for ln in cur.splitlines() if ln.strip() and not ln.strip().startswith(("def ", "#", '"""'))]
        return ("first version: " + " | ".join(body[:2]))[:limit]
    added = [ln[1:].strip() for ln in difflib.unified_diff(prev.splitlines(), cur.splitlines(), lineterm="", n=0)
             if ln.startswith("+") and not ln.startswith("+++") and ln[1:].strip()]
    if not added:
        return "same code as the previous attempt"
    return ("changed: " + " | ".join(added[:2]))[:limit]


def digest(attempts: list[Attempt]) -> str:
    """One line per failed attempt; repeats of the same failure are flagged so the agent changes course."""
    if not attempts:
        return ""
    lines = [f"Summary of {len(attempts)} earlier failed attempt(s) (full code and logs removed):"]
    seen: dict[str, int] = {}
    prev = None
    for i, a in enumerate(attempts, 1):
        sig = failure_signature(a.feedback)
        rep = seen.get(sig)
        seen.setdefault(sig, i)
        tail = f" (same failure as attempt {rep})" if rep else ""
        lines.append(f"- Attempt {i}: {_change_summary(prev, a.action)} -> {_key_line(a.feedback)}{tail}")
        prev = a.action
    if len(seen) < len(attempts):
        lines.append("Repeated failures mean the approach itself is wrong: try a different approach, "
                     "do not resubmit a variant of the same idea.")
    return "\n".join(lines)
