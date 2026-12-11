"""Outcome inference from agent traffic, plus failure-loop detection.

The serving layer never sees a task's ground truth. It sees the conversation: tool calls, tool
results, user messages. Coding agents print their own verdicts into that traffic (test summaries,
exit codes, tracebacks, a user who says "still broken"). This module turns them into

  * per-turn signals   (test run passed / failed, tool error, code edit, user praise / complaint)
  * a session label    success / failure / unknown, with a confidence in [0, 1]
  * loop detection     repeated actions or the same failure signature over and over

Input is a list of Event, so the same labeler works on a proxy's live traffic, on Claude Code
transcripts (adapter below) and on the local agent testbed.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------- events


@dataclass
class Event:
    kind: str                 # "user" | "assistant" | "tool_call" | "tool_result"
    text: str = ""
    tool: str = ""            # tool name for tool_call / tool_result
    args: dict = field(default_factory=dict)
    is_error: bool | None = None


# ---------------------------------------------------------------- per-turn signals

_COUNT = {
    "passed": re.compile(r"\b(\d+) passed\b", re.I),
    "failed": re.compile(r"\b(\d+) failed\b", re.I),
    "errors": re.compile(r"\b(\d+) errors?\b", re.I),
}
_FAIL_MARKERS = re.compile(r"(^FAILED\b|^FAIL:|Traceback \(most recent call last\)|AssertionError|"
                           r"\bERROR\b|error\[E\d+\]|npm ERR!|Build FAILED|exit code [1-9]|"
                           r"Exit code [1-9]|SyntaxError|ModuleNotFoundError|command not found)", re.M)
_PASS_MARKERS = re.compile(r"(^OK$|^OK \(|All tests passed|\btests? passed\b|Build succeeded|"
                           r"compiled successfully|0 errors)", re.M | re.I)
_TEST_CMD = re.compile(r"\b(pytest|unittest|npm (run )?test|yarn test|jest|vitest|cargo test|go test|"
                       r"mvn test|gradle test|ctest|tox|make test|run_tests)\b", re.I)
_BUILD_CMD = re.compile(r"\b(tsc|npm run build|cargo build|go build|make\b|mvn package|gradle build|"
                        r"python -m py_compile|ruff|mypy|eslint)\b", re.I)
_EDIT_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit", "write_file", "apply_patch", "str_replace"}
_NEG_USER = re.compile(r"\b(still (fail|broken|not|doesn)|doesn'?t work|not working|didn'?t work|wrong|"
                       r"broken|same error|you broke|revert|undo|that'?s not|isn'?t right|fails again)\b", re.I)
_POS_USER = re.compile(r"\b(thanks|thank you|works now|it works|working now|perfect|great job|looks good|"
                       r"lgtm|awesome|nice work|ship it|that fixed)\b", re.I)


@dataclass
class Signal:
    turn: int
    kind: str          # test_pass | test_fail | build_pass | build_fail | tool_error | edit | user_pos | user_neg
    detail: str = ""


def _counts(text: str) -> dict[str, int]:
    out = {}
    for k, rx in _COUNT.items():
        m = rx.findall(text)
        if m:
            out[k] = int(m[-1])
    return out


def classify_result(cmd: str, text: str, is_error: bool | None) -> str | None:
    """Verdict of one tool result: 'pass', 'fail' or None (not a verdict)."""
    c = _counts(text)
    if c:
        if c.get("failed", 0) or c.get("errors", 0):
            return "fail"
        if c.get("passed", 0):
            return "pass"
    if is_error:
        return "fail"
    is_check = bool(_TEST_CMD.search(cmd) or _BUILD_CMD.search(cmd))
    if _FAIL_MARKERS.search(text):
        return "fail" if is_check or "Traceback" in text else None
    if is_check and (_PASS_MARKERS.search(text) or is_error is False):
        return "pass"
    return None


def failure_signature(text: str) -> str:
    """Normalized identity of a failure: the last error-looking line, numbers / paths / quotes masked."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    key = ""
    for ln in reversed(lines):
        if re.search(r"(Error|FAILED|FAIL|assert|expected|error)", ln):
            key = ln
            break
    if not key and lines:
        key = lines[-1]
    key = re.sub(r"(['\"]).*?\1", "<s>", key)
    key = re.sub(r"[A-Za-z]:?[\\/][\w\\/.\-]+", "<path>", key)
    key = re.sub(r"0x[0-9a-f]+|\d+(\.\d+)?", "<n>", key, flags=re.I)
    return key[:200]


def action_fingerprint(tool: str, args: dict) -> str:
    """Identity of an action: tool + normalized arguments (whitespace collapsed)."""
    body = json.dumps(args, sort_keys=True, default=str)
    body = re.sub(r"\s+", " ", body)
    return tool + ":" + hashlib.sha1(body.encode()).hexdigest()[:12]


def signals(events: list[Event]) -> list[Signal]:
    out: list[Signal] = []
    turn = 0
    last_cmd = ""
    for ev in events:
        if ev.kind == "user":
            turn += 1
            if _NEG_USER.search(ev.text):
                out.append(Signal(turn, "user_neg", ev.text[:80]))
            elif _POS_USER.search(ev.text):
                out.append(Signal(turn, "user_pos", ev.text[:80]))
        elif ev.kind == "tool_call":
            last_cmd = str(ev.args.get("command") or ev.args.get("cmd") or ev.tool)
            if ev.tool in _EDIT_TOOLS:
                out.append(Signal(turn, "edit", str(ev.args.get("file_path") or ev.args.get("path") or "")))
        elif ev.kind == "tool_result":
            cmd = last_cmd or ev.tool
            v = classify_result(cmd, ev.text, ev.is_error)
            is_build = bool(_BUILD_CMD.search(cmd)) and not _TEST_CMD.search(cmd)
            if v == "pass":
                out.append(Signal(turn, "build_pass" if is_build else "test_pass", cmd[:60]))
            elif v == "fail":
                kind = "build_fail" if is_build else ("test_fail" if _TEST_CMD.search(cmd) or _counts(ev.text)
                                                       else "tool_error")
                out.append(Signal(turn, kind, failure_signature(ev.text)))
    return out


# ---------------------------------------------------------------- session label


@dataclass
class Label:
    outcome: str          # success | failure | unknown
    confidence: float
    reason: str
    n_checks: int = 0     # test / build verdicts seen
    n_fail: int = 0


def label_session(events: list[Event]) -> Label:
    sig = signals(events)
    checks = [s for s in sig if s.kind in ("test_pass", "test_fail", "build_pass", "build_fail")]
    n_fail = sum(1 for s in sig if s.kind.endswith("_fail") or s.kind == "tool_error")
    users = [s for s in sig if s.kind in ("user_pos", "user_neg")]
    last_user = users[-1] if users else None

    # an explicit user reaction after the last check is the strongest evidence
    if last_user and (not checks or sig.index(last_user) > sig.index(checks[-1])):
        if last_user.kind == "user_pos":
            return Label("success", 0.8, "user confirmed: " + last_user.detail, len(checks), n_fail)
        return Label("failure", 0.8, "user complained: " + last_user.detail, len(checks), n_fail)

    if checks:
        last = checks[-1]
        edits_after = [s for s in sig[sig.index(last) + 1:] if s.kind == "edit"]
        if last.kind.endswith("_pass"):
            conf = 0.9 if last.kind == "test_pass" else 0.7
            if edits_after:
                conf -= 0.3          # changed code after the last green run, never re-checked
            return Label("success", round(conf, 2), f"last check passed ({last.detail})", len(checks), n_fail)
        conf = 0.85 if last.kind == "test_fail" else 0.7
        if edits_after:
            conf -= 0.35             # a fix came after the last red run, but it was never verified
        return Label("failure", round(conf, 2), f"last check failed: {last.detail}", len(checks), n_fail)

    return Label("unknown", 0.0, "no test, build or user verdict in the traffic", 0, n_fail)


# ---------------------------------------------------------------- loop detection


@dataclass
class LoopState:
    in_loop: bool
    kind: str = ""             # "same_failure" | "same_action"
    length: int = 0            # attempts in the current loop
    signature: str = ""


def detect_loop(events: list[Event], min_repeats: int = 3, window: int = 6) -> LoopState:
    """Loop = the last `min_repeats` failures share a signature, or one action repeats within `window`."""
    sig = [s for s in signals(events) if s.kind in ("test_fail", "build_fail", "tool_error", "test_pass",
                                                   "build_pass")]
    run, key = 0, ""
    for s in reversed(sig):
        if s.kind.endswith("_pass"):
            break
        if not key:
            key = s.detail
        if s.detail != key:
            break
        run += 1
    if run >= min_repeats:
        return LoopState(True, "same_failure", run, key)
    calls = [action_fingerprint(e.tool, e.args) for e in events if e.kind == "tool_call"][-window:]
    if calls:
        top = max(set(calls), key=calls.count)
        if calls.count(top) >= min_repeats:
            return LoopState(True, "same_action", calls.count(top), top)
    return LoopState(False)


# ---------------------------------------------------------------- Claude Code adapter


def _result_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(c.get("text", "")) for c in content if isinstance(c, dict))
    return str(content)


def events_from_claude_code(path: str) -> list[Event]:
    """Main-chain events of one Claude Code transcript (sidechains / meta messages skipped)."""
    out: list[Event] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("isSidechain") or d.get("isMeta") or d.get("type") not in ("user", "assistant"):
                continue
            uid = d.get("uuid")
            if uid in seen:
                continue
            seen.add(uid)
            msg = d.get("message") or {}
            content = msg.get("content")
            if d["type"] == "user":
                if isinstance(content, str):
                    if not content.startswith("<"):            # skip command / reminder wrappers
                        out.append(Event("user", content))
                    continue
                for it in content or []:
                    if it.get("type") == "tool_result":
                        out.append(Event("tool_result", _result_text(it.get("content")), is_error=it.get("is_error")))
                    elif it.get("type") == "text" and not str(it.get("text", "")).startswith("<"):
                        out.append(Event("user", it.get("text", "")))
            else:
                for it in content or []:
                    if it.get("type") == "tool_use":
                        out.append(Event("tool_call", tool=it.get("name", ""), args=it.get("input") or {}))
                    elif it.get("type") == "text":
                        out.append(Event("assistant", it.get("text", "")))
    return out


def split_requests(events: list[Event]) -> list[list[Event]]:
    """Split a session into user requests: each segment starts at a user message and runs to the next.

    The user's next message is kept at the end of the previous segment too, because it is often
    the verdict on it ("thanks", "still broken")."""
    starts = [i for i, e in enumerate(events) if e.kind == "user"]
    if not starts:
        return [events] if events else []
    segs = []
    for k, s in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(events)
        seg = events[s:end]
        if k + 1 < len(starts):
            seg = seg + [events[starts[k + 1]]]
        segs.append(seg)
    return segs
