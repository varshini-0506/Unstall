"""Engine-independent core: sessions, decisions, accounting, labelling, learning.

Per request the HTTP layer (server.py) does:
    fmt   = FORMATS[route]; chat = fmt.to_chat(body)
    st, side = await gw.session_for(headers, body, chat)
    async with gw.backend.lock(st):
        new_body, decision = gw.prepare(st, body, chat, fmt, headers, side); await gw.backend.put(st)
    ... forward new_body to the engine, or answer a stop ...
    async with gw.backend.lock(st): reload; gw.account(...); await gw.backend.put(st)
Sessions close after `session_idle_s` of silence, when the memory cap is hit, on POST .../close,
or at shutdown. Closing labels the session (explicit outcome > hybrid labeler > abstain), trains
the labeler on explicit outcomes and updates the learner.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time

from .outcome import detect_loop, label_session
from unstall.labeler import HybridLabeler
from unstall.learner import Learner
from unstall.messages import approx_tokens, content_text, fingerprint, parse
from unstall.metrics import Metrics
from unstall.policies import Decision, SessionState, decide, merge_consecutive_users, parse_policy
from unstall.state import make_backend, sync_loop
from unstall.store import Store

log = logging.getLogger("unstall")


def _h(*parts) -> str:
    return hashlib.sha256("\x00".join(str(p) for p in parts).encode()).hexdigest()[:24]


def anchor_end(msgs: list) -> int:
    for i, m in enumerate(msgs):
        if isinstance(m, dict) and m.get("role") == "assistant":
            return i
    return len(msgs)


class Gateway:
    def __init__(self, cfg, store: Store | None = None, backend=None):
        self.cfg = cfg
        self.store = store if store is not None else Store(cfg.store_path)
        self.backend = backend or make_backend(cfg)
        self.learner = Learner(cfg)
        self.labeler = HybridLabeler(cfg)
        self.metrics = Metrics()
        self._tasks: list[asyncio.Task] = []
        self._tok = None
        self._label_dirty = False

    # ------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        await self.backend.start()
        if not self.backend.shared:
            snap = await asyncio.to_thread(self.store.get, "learner")
            if snap:
                self.learner.restore(snap)
                log.info("learner state restored (step %s)", snap.get("step"))
            lab = await asyncio.to_thread(self.store.get, "labeler")
            if lab:
                self.labeler.restore(lab)
        else:
            self._tasks.append(asyncio.create_task(sync_loop(self)))
        if self.cfg.tokenizer:
            try:
                from transformers import AutoTokenizer
                self._tok = await asyncio.to_thread(AutoTokenizer.from_pretrained, self.cfg.tokenizer)
            except Exception:  # noqa: BLE001
                log.warning("tokenizer %s not available; token counts are estimates", self.cfg.tokenizer)
        self._tasks.append(asyncio.create_task(self._sweep_loop()))

    async def shutdown(self) -> None:
        for t in self._tasks:
            t.cancel()
        for st in await self.backend.all():
            await self.close(st, "shutdown")
        await self._save_local(force=True)
        await self.backend.stop()
        await asyncio.to_thread(self.store.close)

    async def _sweep_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(self.cfg.sweep_every_s)
                for st in await self.backend.claim_expired(time.time()):
                    await self.close(st, "idle")
                await self._save_local()
                self.metrics.set("active_sessions", await self.backend.count(), "sessions held")
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                log.exception("sweeper failed")

    async def _save_local(self, force: bool = False) -> None:
        if self.backend.shared:
            return
        if self.learner.dirty or force:
            self.learner.dirty = False
            await asyncio.to_thread(self.store.put, "learner", self.learner.snapshot())
        if self._label_dirty or force:
            self._label_dirty = False
            await asyncio.to_thread(self.store.put, "labeler", self.labeler.snapshot())

    # ------------------------------------------------------------ identity
    def session_id(self, headers, body: dict, chat: list[dict] | None) -> str:
        sid = headers.get(self.cfg.session_header)
        if sid:
            return sid[:200]
        md = body.get("metadata") if isinstance(body.get("metadata"), dict) else {}
        for k in ("session_id", "conversation_id", "thread_id", "user_id"):
            if md.get(k):
                return str(md[k])[:200]
        # fallback: the anchor (system + task). Concurrent identical tasks would share a session:
        # agents should send the session header.
        msgs = chat or []
        return "anon-" + _h(body.get("model"), body.get("user"), fingerprint(msgs[: anchor_end(msgs)]))

    def segment(self, headers, body: dict) -> str:
        how = self.cfg.segment_by
        if how == "none":
            return "all"
        if how == "header":
            return headers.get("x-unstall-segment", "default")[:100]
        model = str(body.get("model", "default"))[:100]
        if how == "model+tools":
            names = []
            for t in body.get("tools") or []:
                if isinstance(t, dict):
                    names.append((t.get("function") or {}).get("name") or t.get("name") or "")
            return f"{model}|tools:{_h(*sorted(names))[:8] if names else 'none'}"
        return model

    async def session_for(self, headers, body: dict, chat: list[dict] | None) -> tuple[SessionState, bool]:
        """(state, is_side_request). A side request (different system prompt + task under the same
        session id, e.g. a title or summary call) is forwarded untouched and only accounted."""
        sid = self.session_id(headers, body, chat)
        st = await self.backend.get(sid)
        if st is None or st.closed:
            st = SessionState(sid=sid, segment=self.segment(headers, body))
            self.metrics.inc("sessions_started_total", help="sessions seen")
        msgs = chat or []
        afp = fingerprint(msgs[: anchor_end(msgs)])
        side = False
        if not st.anchor_fp:
            st.anchor_fp = afp
        elif st.anchor_fp != afp:
            side = True
        st.last_seen = time.time()
        await self.backend.put(st)
        return st, side

    # ------------------------------------------------------------ decision
    def choose_fn(self, st: SessionState, headers):
        def choose():
            forced = headers.get("x-unstall-policy") if self.cfg.allow_force_policy else None
            if forced:
                try:
                    parse_policy(forced)              # any valid policy may be forced for evaluation
                    return forced, False, True
                except ValueError:
                    log.warning("ignoring invalid forced policy %r", forced)
            pol, hold = self.learner.choose(st.segment)
            return pol, hold, False
        return choose

    def count_tokens(self, msgs: list[dict]) -> int:
        if self._tok is None:
            return approx_tokens(msgs)
        text = "\n".join(content_text(m.get("content")) + json.dumps(m.get("tool_calls") or "") for m in msgs)
        return len(self._tok(text, add_special_tokens=False).input_ids)

    def prepare(self, st: SessionState, body: dict, chat: list[dict] | None, fmt, headers,
                side: bool) -> tuple[dict, Decision]:
        st.n_requests += 1
        if chat is None or side or self.cfg.mode == "off":
            note = "side request" if side else ("unmanaged request" if chat is None else "")
            return body, Decision(messages=chat or [], note=note)
        # label + loop state from the client's full history (cheap; regex over the text)
        events = parse(chat).events
        st.label = label_session(events)
        st.loop_len = detect_loop(events, min_repeats=self.cfg.loop_min_repeats).length
        shadow = self.cfg.mode == "shadow"
        d = decide(self.cfg, st, chat, fmt.has_tools(body), self.choose_fn(st, headers), shadow=shadow)
        st.trailing_fails = d.failures
        if shadow:
            if st.shadow_policy:
                self.metrics.inc("shadow_decisions_total", help="requests where shadow mode would have acted",
                                 policy=st.shadow_policy)
            return body, Decision(messages=chat, note=f"shadow:{st.shadow_policy or '-'}", parsed=d.parsed,
                                  failures=d.failures)
        out_msgs = d.messages
        if self.cfg.merge_consecutive_user and out_msgs is not chat:
            out_msgs = merge_consecutive_users(out_msgs)
        new = body
        if out_msgs is not chat:
            new = fmt.from_chat(body, out_msgs)
            removed = self.count_tokens(chat) - self.count_tokens(out_msgs)
            if removed > 0:
                st.tokens_removed += removed
                self.metrics.inc("prompt_tokens_removed_total", removed, "prompt tokens removed by policies",
                                 policy=d.policy or "none")
        if "temperature" in d.overrides:
            new = fmt.set_temperature(new, d.overrides["temperature"])
        if d.restarted:
            self.metrics.inc("restarts_total", help="fresh-context restarts", policy=d.policy or "none")
        self.metrics.inc("decisions_total", help="requests by policy and action", policy=d.policy or "none",
                         action=d.action, format=fmt.name)
        return new, d

    # ------------------------------------------------------------ accounting
    def cost_of(self, prompt: int, cached: int, completion: int, latency: float) -> float:
        c = self.cfg
        if c.cost_metric == "latency":
            return latency
        return max(0, prompt - cached) * c.w_prefill + cached * c.w_cached + completion * c.w_decode

    def account(self, st: SessionState, usage: dict | None, latency: float, decision: Decision | None,
                status: int, msgs_in: int, fmt_name: str = "chat", logprobs: list | None = None) -> None:
        usage = usage or {}
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        det = usage.get("prompt_tokens_details") or {}
        cached = int((det.get("cached_tokens") if isinstance(det, dict) else 0) or 0)
        cost = self.cost_of(pt, cached, ct, latency)
        st.prompt_tokens += pt
        st.completion_tokens += ct
        st.cached_tokens += cached
        st.latency_s += latency
        st.cost += cost
        if logprobs:
            lp = sorted(float(x) for x in logprobs)
            st.last_mean_lp = sum(lp) / len(lp)
            st.last_p10_lp = lp[len(lp) // 10]
        pol = (decision.policy if decision else None) or "none"
        m = self.metrics
        m.inc("requests_total", help="model requests", policy=pol, status=str(status), format=fmt_name)
        m.inc("prompt_tokens_total", pt, "prompt tokens reported by the engine", policy=pol)
        m.inc("cached_prompt_tokens_total", cached, "prompt tokens served from the engine's prefix cache", policy=pol)
        m.inc("completion_tokens_total", ct, "completion tokens", policy=pol)
        m.observe("upstream_latency_seconds", latency, "engine latency per request", policy=pol)
        if self.cfg.log_requests:
            p = decision.parsed if decision else None
            row = {"t": time.time(), "sid": st.sid, "segment": st.segment, "n": st.n_requests, "format": fmt_name,
                   "policy": pol, "action": decision.action if decision else "", "note": decision.note if decision else "",
                   "msgs_in": msgs_in, "msgs_out": len(decision.messages) if decision else msgs_in,
                   "fails": decision.failures if decision else 0, "total_fails": st.failures_before_cut + st.trailing_fails,
                   "last_verdict": (p.checks[-1].verdict if p and p.checks else ""),
                   "loop_len": st.loop_len, "prompt_tokens": pt, "cached_tokens": cached, "completion_tokens": ct,
                   "latency_s": round(latency, 4), "cost": round(cost, 2), "status": status}
            asyncio.get_running_loop().run_in_executor(None, self.store.log_request, row)

    # ------------------------------------------------------------ outcomes
    async def set_outcome(self, sid: str, success: bool) -> SessionState | None:
        st = await self.backend.get(sid)
        if st is None:
            return None
        async with self.backend.lock(st):
            st = await self.backend.get(sid) or st
            st.explicit_success = bool(success)
            await self.backend.put(st)
        return st

    async def set_prior(self, seg: str, policy: str, successes: float, failures: float, mean_cost: float,
                        weight: float) -> None:
        if policy not in self.cfg.policies:
            raise ValueError(f"policy {policy!r} is not configured")
        self.learner.set_prior(seg, policy, successes, failures, mean_cost, weight)
        n = weight * (successes + failures)
        await self.backend.push_learner(seg, policy, weight * successes, weight * failures, mean_cost * n, n)

    async def close(self, st: SessionState, reason: str) -> dict:
        if st.closed:
            return {}
        st.closed = True
        await self.backend.remove(st.sid)
        if st.explicit_success is not None and self.cfg.trust_client_outcome:
            success, conf, source, why = st.explicit_success, 1.0, "explicit", "reported by the client"
            rec = HybridLabeler.record(st, success)
            if not await self.backend.push_label_record(rec):   # shared: every replica replays it
                self.labeler.learn(rec)
                self._label_dirty = True
        else:
            success, conf, source, why = self.labeler.label(st)
        if st.stopped and success is None:
            success, source, why = False, "stopped", "stopped by policy"
        if st.policy and self.cfg.mode == "enforce":
            disabled = self.learner.update(st.segment, st.policy, success, st.cost)
            await self.backend.push_learner(st.segment, st.policy, 1.0 if success is True else 0.0,
                                            1.0 if success is False else 0.0, st.cost, 1)
            for seg, arm in disabled:
                await self.backend.disable_arm(seg, arm)
                log.warning("guard disabled policy %s for segment %s", arm, seg)
        outcome = {True: "success", False: "failure", None: "unknown"}[success]
        self.metrics.inc("sessions_closed_total", help="closed sessions by policy and outcome",
                         policy=st.policy or "none", outcome=outcome, source=source)
        row = {"sid": st.sid, "segment": st.segment, "policy": st.policy, "holdout": int(st.holdout),
               "forced": int(st.forced), "shadow_policy": st.shadow_policy, "created": st.created,
               "closed": time.time(), "n_requests": st.n_requests, "forked_at": st.forked_at,
               "n_restarts": st.n_restarts, "stopped": int(st.stopped), "prompt_tokens": st.prompt_tokens,
               "cached_tokens": st.cached_tokens, "completion_tokens": st.completion_tokens,
               "latency_s": round(st.latency_s, 4), "cost": round(st.cost, 2), "tokens_removed": st.tokens_removed,
               "outcome": outcome, "confidence": round(conf, 4), "outcome_source": source,
               "reason": f"{reason}: {why}"[:300], "loop_len": st.loop_len,
               "label_rule": st.label.outcome if st.label else None,
               "explicit": None if st.explicit_success is None else int(st.explicit_success)}
        try:
            await asyncio.to_thread(self.store.save_session, row)
        except Exception:  # noqa: BLE001
            log.exception("could not store session %s", st.sid)
        log.info("session closed %s", json.dumps({k: row[k] for k in ("sid", "policy", "outcome", "cost",
                                                                      "n_requests", "outcome_source")}))
        return row
