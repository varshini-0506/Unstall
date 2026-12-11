"""Context policies and the per-session decision.

A session runs unchanged ("keep") until the agent has `fork_after_failures` consecutive failed
checks. At that point one policy is chosen for the session (learner, holdout or forced) and applied
on every later request:

  keep       baseline: the request is forwarded as is
  drop       remove all failed attempts except the latest one
  digest     like drop, plus one short message listing what each removed attempt tried and how it failed
  restart    fresh context: anchor only (+ an optional note), higher temperature; then restart again
             after every further `restart_every_failures` failed checks. The cut is remembered per
             session, so later requests (which still carry the old history on the client side) are
             cut the same way, and the engine's prefix cache keeps hitting on the anchor.
  stop       once the loop detector fires (the same failure `loop_min_repeats` times in a row, or the
             same action repeated), answer for the engine with a final assistant message that ends
             the agent's loop; no engine call. Until then the request is forwarded unchanged.
  <p>@N      any policy with a budget: stop once the session has N failed checks in total

All edits happen at assistant-message boundaries, after the anchor, so tool_call / tool result
pairs stay intact and the anchor (system prompt + task) stays byte-identical for prefix caching.
"""
from __future__ import annotations

import asyncio
import dataclasses
import time
from dataclasses import dataclass, field

from .condenser import Attempt, digest
from .outcome import Label, detect_loop
from unstall.messages import Parsed, attempt_summary, fingerprint, parse

BASE = ("keep", "drop", "digest", "restart", "stop")


@dataclass(frozen=True)
class PolicySpec:
    name: str
    budget: int | None = None


def parse_policy(s: str) -> PolicySpec:
    name, _, b = s.partition("@")
    if name not in BASE:
        raise ValueError(f"unknown policy {s!r}; base policies are {BASE}")
    if b:
        if not b.isdigit() or int(b) < 1:
            raise ValueError(f"bad budget in {s!r}")
        return PolicySpec(name, int(b))
    return PolicySpec(name)


@dataclass
class SessionState:
    sid: str
    segment: str = ""
    created: float = field(default_factory=time.time)
    last_seen: float = field(default_factory=time.time)
    n_requests: int = 0
    anchor_fp: str = ""                # fingerprint of system prompt + task; other anchors = side requests
    # policy
    policy: str | None = None
    holdout: bool = False
    forced: bool = False
    forked_at: int = 0                 # request number at which the policy was chosen
    shadow_policy: str | None = None   # what enforce mode would have done (shadow mode)
    # restart cut over the client's own (uncut) history
    cut_end: int = 0
    cut_fp: str = ""
    note: str = ""
    failures_before_cut: int = 0
    n_restarts: int = 0
    stopped: bool = False
    # accounting
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    cost: float = 0.0
    tokens_removed: int = 0
    # outcome
    label: Label | None = None
    loop_len: int = 0
    trailing_fails: int = 0
    last_mean_lp: float | None = None     # mean token log-prob of the latest reply (if captured)
    last_p10_lp: float | None = None
    explicit_success: bool | None = None
    closed: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False, compare=False)

    def to_dict(self) -> dict:
        d = {f: getattr(self, f) for f in self.__dataclass_fields__ if f != "lock"}
        d["label"] = dataclasses.asdict(self.label) if self.label else None
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "SessionState":
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__ and k != "lock"}
        lab = d.pop("label", None)
        st = cls(**d)
        st.label = Label(**lab) if lab else None
        return st


@dataclass
class Decision:
    messages: list[dict]
    action: str = "forward"            # forward | stop
    policy: str | None = None
    overrides: dict = field(default_factory=dict)
    note: str = ""                     # what was done, for headers / logs
    stop_text: str = ""
    restarted: bool = False            # a restart happened on this request (x-unstall-restart header)
    parsed: Parsed | None = None
    failures: int = 0


def _note(n_failed: int) -> str:
    return (f"[Note from the serving layer] {n_failed} earlier attempt(s) at this task failed and were removed "
            "from this conversation to give you a clean start. Files or other state those attempts changed may "
            "still be in place: check the current state before relying on it, and try a different approach "
            "than before.")


def _cut_view(state: SessionState, messages: list[dict], anchor_end: int) -> list[dict]:
    """The client resends its whole history; re-apply this session's restart cut to it."""
    if not state.cut_end:
        return messages
    if len(messages) < state.cut_end or fingerprint(messages[: state.cut_end]) != state.cut_fp:
        # the client rewrote or compacted its history: the cut no longer applies
        state.cut_end, state.cut_fp, state.note = 0, "", ""
        return messages
    extra = [{"role": "user", "content": state.note}] if state.note else []
    return messages[:anchor_end] + extra + messages[state.cut_end:]


def decide(cfg, state: SessionState, messages: list[dict], has_tools: bool, choose, shadow: bool = False) -> Decision:
    """choose() -> (policy, is_holdout, is_forced). In shadow mode nothing is cut and nothing is stopped."""
    orig = parse(messages)
    anchor_end = orig.anchor_end
    eff = messages if shadow else _cut_view(state, messages, anchor_end)
    p = orig if eff is messages else parse(eff)
    fails = p.trailing_failures()
    total = state.failures_before_cut + fails

    if state.policy is None and fails >= cfg.fork_after_failures:
        pol, hold, forced = choose()
        if shadow:
            state.shadow_policy = state.shadow_policy or pol
        else:
            state.policy, state.holdout, state.forced = pol, hold, forced
            state.forked_at = state.n_requests
    d = Decision(messages=eff, parsed=p, failures=fails)
    pol = state.policy
    if pol is None:
        return d
    spec = parse_policy(pol)
    d.policy = pol

    last_failed = bool(p.checks) and p.checks[-1].verdict == "fail"
    looping = False
    if spec.name == "stop" and last_failed:
        looping = detect_loop(p.events, min_repeats=cfg.loop_min_repeats).in_loop
    if looping or (spec.budget and total >= spec.budget and last_failed):
        sig = p.checks[-1].signature if p.checks else ""
        d.action = "stop"
        d.note = f"stop: failure loop after {total} failed checks" if looping else f"stop: budget of {spec.budget} failed checks"
        d.stop_text = cfg.stop_message.format(n=total, sig=sig[:160] or "unknown")
        state.stopped = True
        return d

    if spec.name in ("keep", "stop"):
        return d

    if spec.name in ("drop", "digest"):
        closed = [a for a in p.attempts() if a[2] is not None]
        if len(closed) >= 2:
            last_start = closed[-1][0]
            mid: list[dict] = []
            if spec.name == "digest":
                atts = [Attempt(attempt_summary(eff, s, e), c.text) for s, e, c in closed[:-1]]
                mid = [{"role": "user", "content": digest(atts)}]
            d.messages = eff[: p.anchor_end] + mid + eff[last_start:]
            d.note = f"{spec.name}: removed {len(closed) - 1} attempt(s)"
        return d

    # restart
    threshold = cfg.fork_after_failures if state.n_restarts == 0 else cfg.restart_every_failures
    if fails >= threshold and last_failed:
        note = ""
        if cfg.restart_note == "always" or (cfg.restart_note == "auto" and has_tools):
            note = _note(total)
        state.cut_end, state.cut_fp, state.note = len(messages), fingerprint(messages), note
        state.failures_before_cut = total
        state.n_restarts += 1
        d.messages = messages[:anchor_end] + ([{"role": "user", "content": note}] if note else [])
        d.note = f"restart #{state.n_restarts}"
        d.restarted = True
        d.failures = 0
    if state.n_restarts and cfg.restart_temperature > 0:
        d.overrides["temperature"] = cfg.restart_temperature
    return d


def merge_consecutive_users(messages: list[dict]) -> list[dict]:
    """For chat templates that require strict user/assistant alternation."""
    out: list[dict] = []
    for m in messages:
        if out and m.get("role") == "user" and out[-1].get("role") == "user" \
                and isinstance(m.get("content"), str) and isinstance(out[-1].get("content"), str):
            out[-1] = {**out[-1], "content": out[-1]["content"] + "\n\n" + m["content"]}
        else:
            out.append(m)
    return out
