"""End-to-end load test: coding agents talking to a real engine through unstall.

Each job = (task, seed, arm). An agent writes a function, the client runs the visible tests in a
sandbox and sends the result back as the next user message, up to --max-turns. Ground truth is the
hidden test set, which neither the agent nor the gateway ever sees.

Arms:
  direct            straight to the engine (gateway overhead / sanity baseline)
  keep, drop, ...   through the gateway with x-unstall-policy forcing that policy
                    (gateway must run with allow_force_policy=true)
  learn             through the gateway, the learner picks (holdout included)

Arms of one (task, seed) use the same per-turn sampling seed, so they share their first attempts
until the gateway intervenes (the engine's seeded sampling keeps them close, not identical).

    python -m e2e.agent_client --gateway http://127.0.0.1:9000 --engine http://127.0.0.1:8000 \
        --bench humanevalplus --arms direct,keep,drop,digest,restart,restart@4,learn --out e2e.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
import sys
import time

import httpx

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agentbench.harness import SYSTEM, extract_code, feedback_text, run_tests, task_message  # noqa: E402


def build_body(a, msgs: list[dict], seed: int) -> tuple[str, dict]:
    """(route, body) for the chosen API; msgs are chat-format [system, user, assistant, user ...]."""
    if a.api == "chat":
        return "/v1/chat/completions", {"model": a.model, "messages": msgs, "temperature": a.temperature,
                                        "top_p": 0.95, "max_tokens": a.max_tokens, "seed": seed}
    if a.api == "messages":
        return "/v1/messages", {"model": a.model, "system": msgs[0]["content"], "messages": msgs[1:],
                                "temperature": a.temperature, "top_p": 0.95, "max_tokens": a.max_tokens}
    items = [{"role": m["role"], "content": m["content"]} for m in msgs[1:]]
    return "/v1/responses", {"model": a.model, "instructions": msgs[0]["content"], "input": items,
                             "temperature": a.temperature, "top_p": 0.95, "max_output_tokens": a.max_tokens,
                             "store": False}


def parse_reply(a, d: dict) -> tuple[str, dict]:
    """(text, usage normalised to prompt / completion / cached)."""
    if a.api == "chat":
        u = d.get("usage") or {}
        return (d["choices"][0]["message"].get("content") or ""), {
            "prompt_tokens": u.get("prompt_tokens") or 0, "completion_tokens": u.get("completion_tokens") or 0,
            "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0}
    if a.api == "messages":
        u = d.get("usage") or {}
        text = "".join(b.get("text", "") for b in d.get("content") or [] if b.get("type") == "text")
        cached = u.get("cache_read_input_tokens") or 0
        return text, {"prompt_tokens": (u.get("input_tokens") or 0) + cached, "completion_tokens": u.get("output_tokens") or 0,
                      "cached_tokens": cached}
    u = d.get("usage") or {}
    text = "".join(c.get("text", "") for it in d.get("output") or [] if it.get("type") == "message"
                   for c in it.get("content") or [] if c.get("type") == "output_text")
    return text, {"prompt_tokens": u.get("input_tokens") or 0, "completion_tokens": u.get("output_tokens") or 0,
                  "cached_tokens": (u.get("input_tokens_details") or {}).get("cached_tokens") or 0}


_rr = [0]


def pick_gateway(a) -> str:
    """Round-robin over several gateway replicas (tests shared state: no session affinity)."""
    gws = [g.strip() for g in a.gateway.split(",") if g.strip()]
    _rr[0] += 1
    return gws[_rr[0] % len(gws)]


def _seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


async def run_session(cli: httpx.AsyncClient, a, task, seed: int, arm: str) -> dict:
    sid = f"e2e-{task.name}-s{seed}-{arm}-{a.api}-{a.run_id}"
    headers = {"x-unstall-session": sid}
    if arm not in ("direct", "learn"):
        headers["x-unstall-policy"] = arm
    msgs = [{"role": "system", "content": getattr(task, "system", "") or SYSTEM},
            {"role": "user", "content": task_message(task)}]
    tot = {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "latency_s": 0.0}
    turns, vis, hid, actions, err = 0, False, False, [], ""
    policy = None
    for turn in range(a.max_turns):
        route, body = build_body(a, msgs, _seed(task.name, seed, turn))
        base = a.engine if arm == "direct" else pick_gateway(a)
        t0 = time.perf_counter()
        try:
            r = await cli.post(f"{base}{route}", json=body, headers=headers)
        except httpx.HTTPError as e:
            err = f"http {type(e).__name__}"
            break
        tot["latency_s"] += time.perf_counter() - t0
        if r.status_code != 200:
            err = f"status {r.status_code}: {r.text[:200]}"
            break
        policy = r.headers.get("x-unstall-policy", policy)
        act = r.headers.get("x-unstall-action", "")
        actions.append(act + (f" restart={r.headers['x-unstall-restart']}" if "x-unstall-restart" in r.headers else ""))
        text, u = parse_reply(a, r.json())
        for k in ("prompt_tokens", "completion_tokens", "cached_tokens"):
            tot[k] += u[k]
        turns += 1
        if act.startswith("stop"):
            break
        code = extract_code(text)
        p, f, lines = await asyncio.to_thread(run_tests, task, code, "visible")
        vis = f == 0 and p > 0
        if vis:
            hp, hf, _ = await asyncio.to_thread(run_tests, task, code, "hidden")
            hid = hf == 0 and hp > 0
            if a.final_turn:
                # like a real agent: the passing test output goes back to the model, which wraps up
                fin = msgs + [{"role": "assistant", "content": text}, {"role": "user", "content": feedback_text(p, f, lines)}]
                route, body = build_body(a, fin, _seed(task.name, seed, turn + 1))
                body["max_tokens" if a.api != "responses" else "max_output_tokens"] = 16
                try:
                    rf = await cli.post(f"{a.engine if arm == 'direct' else pick_gateway(a)}{route}", json=body,
                                        headers=headers)
                    if rf.status_code == 200:
                        _, u = parse_reply(a, rf.json())
                        for k in ("prompt_tokens", "completion_tokens", "cached_tokens"):
                            tot[k] += u[k]
                except httpx.HTTPError:
                    pass
            break
        msgs = msgs + [{"role": "assistant", "content": text}, {"role": "user", "content": feedback_text(p, f, lines)}]
    gw_row = {}
    if arm != "direct":
        try:
            payload = {"success": vis} if a.outcome == "explicit" else {}
            rr = await cli.post(f"{pick_gateway(a)}/unstall/v1/sessions/{sid}/close", json=payload)
            if rr.status_code == 200:
                gw_row = rr.json()
        except httpx.HTTPError:
            pass
    return {"task": task.name, "category": getattr(task, "category", ""), "bench": a.bench, "api": a.api, "seed": seed, "arm": arm, "policy": policy or ("direct" if arm == "direct" else "none"),
            "turns": turns, "visible_pass": vis, "hidden_pass": bool(vis and hid), "error": err,
            "actions": actions, **tot, "latency_s": round(tot["latency_s"], 3),
            "gw_outcome": gw_row.get("outcome"), "gw_cost": gw_row.get("cost"), "gw_forked_at": gw_row.get("forked_at"),
            "gw_restarts": gw_row.get("n_restarts")}


def load_tasks(a):
    if a.bench == "toy":
        from agentbench.tasks import TASKS
        return TASKS[: a.limit] if a.limit else TASKS
    if a.bench == "lcb":
        from agentbench.lcb_tasks import load as load_lcb
        return load_lcb(files=tuple(a.lcb_files.split(",")), since=a.lcb_since,
                        difficulties=tuple(a.lcb_difficulties.split(",")), limit=a.limit,
                        path=a.lcb_path or None)
    from agentbench.evalplus_tasks import load
    return load(a.bench, plus_cap=a.plus_cap, limit=a.limit)


async def main_async(a):
    tasks = load_tasks(a)
    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out, encoding="utf-8"):
            r = json.loads(line)
            done.add((r["task"], r["seed"], r["arm"]))
    jobs = []
    for s in range(a.seeds):                # seed by seed: a deadline never leaves two half-run seeds
        js = [(t, s, arm) for t in tasks for arm in arms if (t.name, s, arm) not in done]
        random.Random(s).shuffle(js)        # arms interleaved: same load conditions for every arm
        jobs += js
    print(f"{len(tasks)} tasks, arms {arms}, {len(jobs)} sessions to run, concurrency {a.concurrency}", flush=True)
    sem = asyncio.Semaphore(a.concurrency)
    lock = asyncio.Lock()
    t0 = time.time()
    n = 0
    stop = False
    limits = httpx.Limits(max_connections=a.concurrency * 2 + 4)
    async with httpx.AsyncClient(timeout=httpx.Timeout(a.timeout, connect=10), limits=limits) as cli:
        async def one(job):
            nonlocal n, stop
            async with sem:
                if stop or (a.deadline and time.time() > a.deadline):
                    stop = True
                    return
                row = await run_session(cli, a, *job)
            async with lock:
                with open(a.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                n += 1
                if n % 20 == 0 or n == len(jobs):
                    print(f"[{time.time() - t0:6.0f}s] {n}/{len(jobs)} sessions", flush=True)
        await asyncio.gather(*(one(j) for j in jobs))
    if stop:
        print("deadline reached: stopped starting new sessions", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gateway", default="http://127.0.0.1:9000", help="comma-separated: round-robin over replicas")
    ap.add_argument("--api", default="chat", choices=["chat", "messages", "responses"])
    ap.add_argument("--engine", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--bench", default="humanevalplus", choices=["toy", "humanevalplus", "mbppplus", "lcb"])
    ap.add_argument("--lcb-files", default="test6.jsonl", help="LiveCodeBench release files, comma-separated")
    ap.add_argument("--lcb-since", default="2025-01-01", help="only problems released on or after this date")
    ap.add_argument("--lcb-difficulties", default="easy,medium")
    ap.add_argument("--lcb-path", default="", help="local copy of one release file (skips the download)")
    ap.add_argument("--arms", default="direct,keep,drop,digest,restart,restart@4,learn")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--plus-cap", type=int, default=100)
    ap.add_argument("--max-turns", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--outcome", default="explicit", choices=["explicit", "traffic"],
                    help="explicit: report the visible-test result on close (what CI knows); traffic: labeler only")
    ap.add_argument("--no-final-turn", dest="final_turn", action="store_false",
                    help="do not send the passing test output back (the gateway then never sees the final verdict)")
    ap.add_argument("--deadline", type=float, default=0, help="unix time: start no new session after it")
    ap.add_argument("--run-id", default=time.strftime("%H%M%S"))
    ap.add_argument("--out", default="e2e.jsonl")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
