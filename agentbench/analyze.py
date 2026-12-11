"""Analyze agent testbed results: policies, outcome labeler, loops, and the guarded bandit.

Usage: python -m agentbench.analyze [--inp results/agentbench.jsonl] [--out results/agentbench_summary.json]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cacc.bandit import GuardedBandit  # noqa: E402

ARMS = ("keep", "drop", "digest", "early_stop")


def load(path):
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    by = defaultdict(dict)
    for r in rows:
        by[(r["task"], r["seed"])][r["arm"]] = r
    return [v for v in by.values() if all(a in v for a in ARMS)]


def arm_summary(pairs, arm):
    rs = [p[arm] for p in pairs]
    n = len(rs)
    succ = sum(r["hidden_pass"] for r in rs)
    gpu = sum(r["gpu_s"] for r in rs)
    return {"n": n, "success_rate": succ / n if n else 0, "gpu_s_total": gpu, "gpu_s_per_success": gpu / max(1, succ),
            "prefill_tokens": sum(r["prefill_tokens"] for r in rs) / max(1, n),
            "decode_tokens": sum(r["decode_tokens"] for r in rs) / max(1, n),
            "turns": sum(r["turns"] for r in rs) / max(1, n)}


def paired_boot(pairs, arm, base="keep", n_boot=4000, seed=0):
    """CI for the change vs base in success rate (points) and GPU-s per success (%)."""
    rng = random.Random(seed)
    d_succ, d_cps = [], []
    for _ in range(n_boot):
        s = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        a, b = arm_summary(s, arm), arm_summary(s, base)
        d_succ.append(100 * (a["success_rate"] - b["success_rate"]))
        d_cps.append(100 * (a["gpu_s_per_success"] / b["gpu_s_per_success"] - 1))
    d_succ.sort()
    d_cps.sort()
    q = lambda xs, p: xs[int(p * (len(xs) - 1))]  # noqa: E731
    return {"success_pts_ci95": [round(q(d_succ, .025), 1), round(q(d_succ, .975), 1)],
            "gpu_per_success_pct_ci95": [round(q(d_cps, .025), 1), round(q(d_cps, .975), 1)]}


def labeler(pairs):
    rs = [p["keep"] for p in pairs]
    cm = defaultdict(int)
    for r in rs:
        cm[(r["label"], "true" if r["hidden_pass"] else "false")] += 1
    labeled = [r for r in rs if r["label"] != "unknown"]
    correct = sum((r["label"] == "success") == r["hidden_pass"] for r in labeled)
    pred_s = [r for r in labeled if r["label"] == "success"]
    pred_f = [r for r in labeled if r["label"] == "failure"]
    return {"sessions": len(rs), "coverage": len(labeled) / max(1, len(rs)),
            "accuracy": correct / max(1, len(labeled)),
            "precision_success": sum(r["hidden_pass"] for r in pred_s) / max(1, len(pred_s)),
            "precision_failure": sum(not r["hidden_pass"] for r in pred_f) / max(1, len(pred_f)),
            "confusion": {f"{k[0]}|truth={k[1]}": v for k, v in sorted(cm.items())}}


def loops(pairs):
    rs = [p["keep"] for p in pairs]
    lo = [r for r in rs if r["loop"]]
    gpu = sum(r["gpu_s"] for r in rs)
    return {"sessions_with_loop": len(lo), "share_sessions": len(lo) / max(1, len(rs)),
            "share_gpu_s_in_loop_sessions": sum(r["gpu_s"] for r in lo) / max(1e-9, gpu),
            "loop_session_success_rate": sum(r["hidden_pass"] for r in lo) / max(1, len(lo)),
            "multi_turn_sessions": sum(r["turns"] > 1 for r in rs)}


def bandit_replay(pairs, n_sessions=4000, seed=0, reward="label"):
    """Stream sessions through the guarded bandit; segment = task category.

    The bandit learns from the *inferred* label (what the layer would see), and is scored on
    hidden-test truth. Rows for every arm exist for each (task, seed), so the replay is unbiased."""
    rng = random.Random(seed)
    segs = defaultdict(list)
    for p in pairs:
        segs[p["keep"]["category"]].append(p)
    names = sorted(segs)
    b = GuardedBandit(list(ARMS), "keep", holdout_share=0.1, epsilon=0.03, seed=seed)
    succ, gpu, chosen = 0, 0.0, defaultdict(int)
    for _ in range(n_sessions):
        seg = rng.choice(names)
        p = rng.choice(segs[seg])
        arm, _hold = b.choose(seg)
        r = p[arm]
        signal = (r["label"] == "success") if reward == "label" else r["hidden_pass"]
        b.update(seg, arm, signal, r["gpu_s"])
        succ += r["hidden_pass"]
        gpu += r["gpu_s"]
        chosen[(seg, arm)] += 1
    fixed = {}
    for arm in ARMS:
        s = g = 0.0
        rng2 = random.Random(seed)
        for _ in range(n_sessions):
            p = rng2.choice(segs[rng2.choice(names)])
            s += p[arm]["hidden_pass"]
            g += p[arm]["gpu_s"]
        fixed[arm] = {"success_rate": s / n_sessions, "gpu_s_per_success": g / max(1, s)}
    return {"reward": reward, "success_rate": succ / n_sessions, "gpu_s_per_success": gpu / max(1, succ),
            "fixed": fixed, "guard_events": b.events,
            "share_by_segment": {f"{s}:{a}": round(c / n_sessions, 3) for (s, a), c in sorted(chosen.items())}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="results/agentbench.jsonl")
    ap.add_argument("--out", default="results/agentbench_summary.json")
    a = ap.parse_args()
    pairs = load(a.inp)
    forked = [p for p in pairs if p["drop"]["turns"] > 2]
    out = {"pairs": len(pairs), "forked_pairs": len(forked),
           "all": {arm: arm_summary(pairs, arm) for arm in ARMS},
           "forked": {arm: arm_summary(forked, arm) for arm in ARMS},
           "forked_vs_keep": {arm: paired_boot(forked, arm) for arm in ("drop", "digest", "early_stop")} if forked else {},
           "all_vs_keep": {arm: paired_boot(pairs, arm) for arm in ("drop", "digest", "early_stop")},
           "labeler": labeler(pairs), "loops": loops(pairs),
           "bandit_label": bandit_replay(pairs, reward="label"),
           "bandit_truth": bandit_replay(pairs, reward="truth")}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
