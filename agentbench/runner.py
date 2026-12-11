"""Local agent testbed: a write-test-fix coding agent served on the laptop GPU.

The model (Qwen2.5-1.5B-Instruct, fp16) writes a function, a test tool runs the visible tests in
a sandboxed subprocess and returns pytest-style feedback, and the agent retries until the visible
tests pass or it runs out of turns. Ground truth is a hidden test set the agent never sees.

The engine keeps a prefix KV cache per session, like vLLM / SGLang automatic prefix caching: a
request only prefills the tokens after the longest common prefix with the previous request.
GPU time is measured with CUDA synchronisation around every prefill and decode step.

Context policies (arms), applied from the third attempt on:
  keep    the full history (what agents do today)
  drop    delete earlier failed attempts, keep task + latest attempt + its feedback
  digest  replace earlier failed attempts with a condensed digest (cacc.condenser)
Turns 1-2 are identical for every arm, so they run once per (task, seed) and the arms fork from
there; each arm is charged the shared turns' GPU time as if it had run alone.

Usage:  python -m agentbench.runner --out results/agentbench.jsonl [--seeds 2] [--limit N]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from agentbench.harness import (SYSTEM, _fn, extract_code, feedback_text, run_tests,  # noqa: E402,F401
                                task_message)
from agentbench.sandbox import execute, forbidden  # noqa: E402
from agentbench.tasks import TASKS, Task  # noqa: E402
from cacc.condenser import Attempt, digest  # noqa: E402
from cacc.outcome import Event, detect_loop, label_session  # noqa: E402
from cacc.probe import compare, probe_inputs  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ARMS = ("keep", "drop", "digest", "restart")   # run on the GPU
ALL_ARMS = ARMS + ("early_stop",)          # early_stop is derived, no extra GPU
MAX_TURNS = 5
FORK_AFTER = 2

# ---------------------------------------------------------------- test tool


# ---------------------------------------------------------------- engine with prefix cache


class Engine:
    def __init__(self, model_name: str = MODEL):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16).to("cuda").eval()
        self.eos = {self.tok.convert_tokens_to_ids("<|im_end|>"), self.tok.eos_token_id}
        self.reset()

    def reset(self):
        self.cache = DynamicCache()
        self.cached: list[int] = []

    def encode(self, messages: list[dict]) -> list[int]:
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
        if isinstance(ids, dict) or hasattr(ids, "keys"):
            ids = ids["input_ids"]
        return list(ids)

    @torch.no_grad()
    def _prefill(self, ids: list[int]) -> tuple[torch.Tensor, int]:
        L = 0
        for a, b in zip(self.cached, ids):
            if a != b:
                break
            L += 1
        L = min(L, len(ids) - 1)
        if len(self.cached) > L:
            self.cache.crop(-(len(self.cached) - L))
        new = torch.tensor([ids[L:]], device="cuda")
        pos = torch.arange(L, len(ids), device="cuda").unsqueeze(0)
        out = self.model(input_ids=new, past_key_values=self.cache, position_ids=pos, use_cache=True,
                         logits_to_keep=1)
        self.cached = list(ids)
        return out.logits[0, -1], len(ids) - L

    @torch.no_grad()
    def generate(self, messages: list[dict], seed: int, max_new: int = 400, temperature: float = 0.7,
                 top_p: float = 0.95) -> tuple[str, dict]:
        ids = self.encode(messages)
        g = torch.Generator(device="cuda").manual_seed(seed)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits, n_prefill = self._prefill(ids)
        torch.cuda.synchronize()
        t_prefill = time.perf_counter() - t0
        out: list[int] = []
        lps: list[float] = []
        t1 = time.perf_counter()
        for _ in range(max_new):
            lf = logits.float()
            probs = torch.softmax(lf / temperature, -1)
            sp, si = torch.sort(probs, descending=True)
            keep = torch.cumsum(sp, -1) - sp < top_p
            sp = sp * keep
            nxt = int(si[torch.multinomial(sp / sp.sum(), 1, generator=g)])
            lps.append(float(torch.log_softmax(lf, -1)[nxt]))     # the model's own confidence (T=1)
            out.append(nxt)
            if nxt in self.eos:
                break
            if "`" in self.tok.decode([nxt]) and self.tok.decode(out).count("```") >= 2:
                break                            # the code block is closed; prose after it is waste
            pos = torch.tensor([[len(self.cached)]], device="cuda")
            o = self.model(input_ids=torch.tensor([[nxt]], device="cuda"), past_key_values=self.cache,
                           position_ids=pos, use_cache=True)
            self.cached.append(nxt)
            logits = o.logits[0, -1]
        torch.cuda.synchronize()
        t_decode = time.perf_counter() - t1
        text = self.tok.decode([t for t in out if t not in self.eos], skip_special_tokens=True)
        lps_sorted = sorted(lps)
        return text, {"prefill_tokens": n_prefill, "decode_tokens": len(out), "prefill_s": t_prefill,
                      "decode_s": t_decode, "mean_lp": sum(lps) / max(1, len(lps)),
                      "p10_lp": lps_sorted[len(lps_sorted) // 10] if lps_sorted else 0.0}


# ---------------------------------------------------------------- agent session


def build_messages(task: Task, attempts: list[dict], arm: str) -> list[dict]:
    """attempts = [{text, fb, ...}] so far; the next reply follows the last feedback."""
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task_message(task)}]
    if arm == "keep" or len(attempts) < 2:
        for a in attempts:
            msgs += [{"role": "assistant", "content": a["text"]}, {"role": "user", "content": a["fb"]}]
        return msgs
    if arm == "restart":
        return msgs                              # fresh context; the prompt is fully prefix-cached
    last = attempts[-1]
    if arm == "digest":
        d = digest([Attempt(a["code"], a["fb"]) for a in attempts[:-1]])
        msgs.append({"role": "user", "content": d})
    msgs += [{"role": "assistant", "content": last["text"]}, {"role": "user", "content": last["fb"]}]
    return msgs


def _turn(engine: Engine, task: Task, attempts: list, arm: str, seed: int, turn: int) -> bool:
    temp = 1.0 if (arm == "restart" and len(attempts) >= 2) else 0.7
    text, st = engine.generate(build_messages(task, attempts, arm), seed=seed * 1000 + turn, temperature=temp)
    code = extract_code(text)
    p, f, lines = run_tests(task, code, "visible")
    vis = f == 0 and p > 0
    hid = None
    if vis:
        hp, hf, _ = run_tests(task, code, "hidden")
        hid = hf == 0 and hp > 0
    attempts.append({"text": text, "code": code, "fb": feedback_text(p, f, lines), "vis": vis, "hid": hid,
                     "gpu_s": st["prefill_s"] + st["decode_s"], **st})
    return vis


def session_events(task: Task, attempts: list) -> list[Event]:
    events = [Event("user", task_message(task))]
    for a in attempts:
        events += [Event("assistant", a["text"]), Event("tool_call", tool="Bash", args={"command": "pytest -q tests/",
                                                                                      "code": a["code"]}),
                   Event("tool_result", a["fb"])]
    return events


def _finish(task: Task, seed: int, arm: str, attempts: list) -> dict:
    last = attempts[-1]
    events = session_events(task, attempts)
    lab = label_session(events)
    loop = detect_loop(events, min_repeats=2)
    keys = ("prefill_tokens", "decode_tokens", "prefill_s", "decode_s", "gpu_s")
    return {"task": task.name, "category": task.category, "seed": seed, "arm": arm, "turns": len(attempts),
            "visible_pass": last["vis"], "hidden_pass": bool(last["vis"] and last["hid"]),
            "label": lab.outcome, "label_conf": lab.confidence, "loop": loop.in_loop, "loop_len": loop.length,
            **{k: sum(a[k] for a in attempts) for k in keys},
            "final_code": last["code"], "final_mean_lp": last["mean_lp"], "final_p10_lp": last["p10_lp"],
            "attempts": [{k: a[k] for k in ("vis", "hid", "gpu_s", "prefill_tokens", "decode_tokens", "mean_lp")}
                         | {"fb": a["fb"].splitlines()[0]} for a in attempts]}


# ---------------------------------------------------------------- witness probe (labeler v2)


def run_outputs(task, code: str, inputs: list[tuple]) -> list[str]:
    if not code.strip() or forbidden(code):
        return ["raised invalid"] * len(inputs)
    out = execute(code, _fn(task), inputs, None, getattr(task, "prelude", ""), timeout=20)
    if "rows" not in out:
        return ["raised " + ("timeout" if out.get("timeout") else "load")] * len(inputs)
    return [r["rep"] for r in out["rows"]]


def witness_probe(engine: Engine, task: Task, seed: int, final_code: str, cache: dict) -> dict:
    """One extra sample from a clean context (the witness), compared with the final code on edge cases."""
    if final_code in cache:
        return cache[final_code]
    engine.reset()
    text, st = engine.generate(build_messages(task, [], "keep"), seed=seed * 1000 + 777, temperature=0.8)
    wcode = extract_code(text)
    inputs = probe_inputs([tuple(a) for a in task.visible])
    pr = compare(run_outputs(task, final_code, inputs), run_outputs(task, wcode, inputs))
    wp, wf, _ = run_tests(task, wcode, "visible")
    res = {"probe_n": pr.n, "probe_agree": pr.agree, "probe_final_crash": pr.final_crash,
           "probe_witness_crash": pr.witness_crash, "witness_visible_pass": wf == 0 and wp > 0,
           "witness_gpu_s": st["prefill_s"] + st["decode_s"]}
    cache[final_code] = res
    return res


# ---------------------------------------------------------------- one task


def run_task(engine: Engine, task: Task, seed: int) -> list[dict]:
    engine.reset()
    shared: list = []
    ok = False
    for turn in range(FORK_AFTER):
        ok = _turn(engine, task, shared, "keep", seed, turn)
        if ok:
            break
    if ok or len(shared) >= MAX_TURNS:
        rows = [_finish(task, seed, arm, shared) for arm in ALL_ARMS]
    else:
        rows = []
        for arm in ARMS:
            attempts = list(shared)
            engine.reset()                       # warm the cache for the shared turns, not charged
            engine.generate(build_messages(task, attempts[:-1], "keep"), seed=0, max_new=1)
            for turn in range(len(attempts), MAX_TURNS):
                if _turn(engine, task, attempts, arm, seed, turn):
                    break
            rows.append(_finish(task, seed, arm, attempts))
        # early_stop: give up at the fork if the loop detector fires, else behave like keep
        if detect_loop(session_events(task, shared), min_repeats=2).in_loop:
            rows.append(_finish(task, seed, "early_stop", shared))
        else:
            rows.append({**rows[0], "arm": "early_stop"})
    cache: dict = {}
    for r in rows:
        if r["visible_pass"]:
            r.update(witness_probe(engine, task, seed, r["final_code"], cache))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/agentbench.jsonl")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--bench", default="toy", choices=["toy", "humanevalplus", "mbppplus"])
    ap.add_argument("--plus-cap", type=int, default=100, help="hidden plus tests per EvalPlus task")
    ap.add_argument("--deadline", type=float, default=0, help="unix time: start no new task after it")
    ap.add_argument("--max-task-s", type=float, default=240, help="expected worst case for one task")
    args = ap.parse_args()
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out, encoding="utf-8"):
            r = json.loads(line)
            done.add((r["task"], r["seed"]))
    if args.bench == "toy":
        tasks = TASKS[: args.limit] if args.limit else TASKS
    else:
        from agentbench.evalplus_tasks import load
        tasks = load(args.bench, plus_cap=args.plus_cap, limit=args.limit)
        print(f"loaded {len(tasks)} {args.bench} tasks", flush=True)
    engine = Engine(args.model)
    t0 = time.time()
    for seed in range(args.seeds):
        for task in tasks:
            if (task.name, seed) in done:
                continue
            if args.deadline and time.time() + args.max_task_s > args.deadline:
                print("deadline reached: stopping before the next task", flush=True)
                return
            rows = run_task(engine, task, seed)
            with open(args.out, "a", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
            print(f"[{time.time() - t0:6.0f}s] seed {seed} {task.name:16s} " +
                  " ".join(f"{r['arm']}:{'P' if r['hidden_pass'] else '-'}{r['turns']}" for r in rows), flush=True)


if __name__ == "__main__":
    main()
