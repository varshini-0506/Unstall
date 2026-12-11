"""v2 analysis: richer policies, labeler v1 vs v2, warm-started guarded bandit.

Policies on the GPU: keep, drop, digest, restart (fresh context, T=1.0); early_stop derived.
Policies derived from the logged attempts (no extra GPU, exact because every attempt is logged):
  <arm>@3        the same arm with a turn budget of 3 attempts
  adaptive       at the fork: if the loop detector fired, one fresh restart and then stop;
                 otherwise keep going with the full history (budget 5)

Usage: python -m agentbench.analyze_v2 [--inp results/agentbench.jsonl] [--out results/agentbench_v2_summary.json]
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
from cacc.probe import ProbeResult, label_v2, logistic_fit, logistic_predict  # noqa: E402

GPU_ARMS = ("keep", "drop", "digest", "restart")


# ---------------------------------------------------------------- rows -> outcomes


def lab2(r) -> str:
    pr = None
    if r.get("probe_n") is not None:
        pr = ProbeResult(r["probe_n"], r["probe_agree"], r["probe_final_crash"], r["probe_witness_crash"])
    return label_v2(r["visible_pass"], pr, r.get("final_mean_lp")).outcome


def outcome(r) -> dict:
    """The fields every policy / learner needs, from a logged row."""
    return {"success": r["hidden_pass"], "gpu_s": r["gpu_s"], "label1": r["label"], "label2": lab2(r),
            "label_gpu_s": r.get("witness_gpu_s", 0.0) if r["visible_pass"] else 0.0,
            "category": r["category"], "task": r["task"], "seed": r["seed"], "turns": r["turns"]}


def truncate(r, budget: int) -> dict:
    """The same session with a turn budget (exact: attempts are logged one by one)."""
    att = r["attempts"]
    if len(att) <= budget:
        return outcome(r)
    o = outcome(r)
    o.update(success=False, gpu_s=sum(a["gpu_s"] for a in att[:budget]), label1="failure", label2="failure",
             label_gpu_s=0.0, turns=budget)
    return o


def build(rows):
    by = defaultdict(dict)
    for r in rows:
        by[(r["task"], r["seed"])][r["arm"]] = r
    sessions = []
    for key, arms in sorted(by.items()):
        if not all(a in arms for a in GPU_ARMS + ("early_stop",)):
            continue
        pol = {a: outcome(arms[a]) for a in GPU_ARMS + ("early_stop",)}
        for a in GPU_ARMS:
            pol[f"{a}@3"] = truncate(arms[a], 3)
        looped = arms["early_stop"]["turns"] == 2 and not arms["early_stop"]["visible_pass"] \
            and arms["keep"]["turns"] > 2
        pol["adaptive"] = pol["restart@3"] if looped else pol["keep"]
        sessions.append(pol)
    return sessions


# ---------------------------------------------------------------- policy table


def summary(sessions, pol):
    xs = [s[pol] for s in sessions]
    succ = sum(x["success"] for x in xs)
    gpu = sum(x["gpu_s"] for x in xs)
    return {"success_rate": succ / len(xs), "gpu_s_per_success": gpu / max(1, succ), "gpu_s_mean": gpu / len(xs)}


def paired(sessions, pol, base="keep", n_boot=3000, seed=0):
    rng = random.Random(seed)
    ds, dc = [], []
    for _ in range(n_boot):
        s = [sessions[rng.randrange(len(sessions))] for _ in sessions]
        a, b = summary(s, pol), summary(s, base)
        ds.append(100 * (a["success_rate"] - b["success_rate"]))
        dc.append(100 * (a["gpu_s_per_success"] / b["gpu_s_per_success"] - 1))
    ds.sort()
    dc.sort()
    q = lambda v, p: round(v[int(p * (len(v) - 1))], 1)  # noqa: E731
    return {"success_pts_ci": [q(ds, .025), q(ds, .975)], "gpu_per_success_pct_ci": [q(dc, .025), q(dc, .975)]}


# ---------------------------------------------------------------- labeler


def labeler_eval(rows):
    seen, items = set(), []
    for r in rows:
        k = (r["task"], r["seed"], r["final_code"], r["turns"], r["visible_pass"])
        if k in seen:
            continue
        seen.add(k)
        items.append(r)

    def metrics(pred):
        cov = [(p, r["hidden_pass"]) for p, r in zip(pred, items) if p != "unknown"]
        ok = sum((p == "success") == t for p, t in cov)
        ps = [t for p, t in cov if p == "success"]
        pf = [t for p, t in cov if p == "failure"]
        return {"n": len(items), "coverage": round(len(cov) / len(items), 3), "accuracy": round(ok / max(1, len(cov)), 3),
                "precision_success": round(sum(ps) / max(1, len(ps)), 3),
                "precision_failure": round(sum(not t for t in pf) / max(1, len(pf)), 3),
                "accuracy_if_abstain_counts_wrong": round(ok / len(items), 3)}

    v1 = metrics([r["label"] for r in items])
    v2 = metrics([lab2(r) for r in items])
    # learned variant (leave-one-task-out), on green-run sessions only: red runs are already 100% precise
    feats = lambda r: [r.get("probe_agree", 1.0), r.get("probe_final_crash", 0.0),  # noqa: E731
                       r.get("probe_witness_crash", 0.0), float(r.get("witness_visible_pass", False)),
                       r["final_mean_lp"], r["final_p10_lp"], r["turns"] / 5]
    green = [r for r in items if r["visible_pass"]]
    pred = {}
    for t in {r["task"] for r in green}:
        tr = [r for r in green if r["task"] != t]
        w = logistic_fit([feats(r) for r in tr], [int(r["hidden_pass"]) for r in tr])
        for r in green:
            if r["task"] == t:
                pred[id(r)] = logistic_predict(w, feats(r))
    out = {"v1_traffic_only": v1, "v2_probe_rule": v2}
    for lo, hi in ((0.5, 0.5), (0.35, 0.75), (0.25, 0.85)):
        lab = []
        for r in items:
            if not r["visible_pass"]:
                lab.append("failure")
            else:
                p = pred[id(r)]
                lab.append("success" if p >= hi else ("failure" if p < lo else "unknown"))
        out[f"v2_learned_abstain_{lo}_{hi}"] = metrics(lab)
    # does the model's own confidence separate true from false greens?
    t = [r["final_mean_lp"] for r in green if r["hidden_pass"]]
    f = [r["final_mean_lp"] for r in green if not r["hidden_pass"]]
    out["mean_lp_true_green"] = round(sum(t) / max(1, len(t)), 3)
    out["mean_lp_false_green"] = round(sum(f) / max(1, len(f)), 3)
    out["green_sessions"] = len(green)
    return out


# ---------------------------------------------------------------- bandit


def bandit_run(sessions, arms, reward, n=6000, seed=0, prior_sessions=None, prior_weight=0.5):
    rng = random.Random(seed)
    segs = defaultdict(list)
    for s in sessions:
        segs[s["keep"]["category"]].append(s)
    names = sorted(segs)
    b = GuardedBandit(list(arms), "keep", holdout_share=0.1, epsilon=0.03, seed=seed)
    if prior_sessions:
        for seg in names:
            ps = [s for s in prior_sessions if s["keep"]["category"] == seg]
            for a in arms:
                xs = [s[a] for s in ps]
                lab = [x[reward] for x in xs] if reward != "truth" else ["success" if x["success"] else "failure" for x in xs]
                succ = sum(v == "success" for v in lab)
                fail = sum(v == "failure" for v in lab)
                b.set_prior(seg, a, succ, fail, sum(x["gpu_s"] for x in xs) / max(1, len(xs)), prior_weight)
    succ = gpu = lab_gpu = 0.0
    for _ in range(n):
        seg = rng.choice(names)
        s = rng.choice(segs[seg])
        arm, _ = b.choose(seg)
        x = s[arm]
        if reward == "truth":
            sig = x["success"]
        else:
            sig = {"success": True, "failure": False}.get(x[reward])
        b.update(seg, arm, sig, x["gpu_s"])
        succ += x["success"]
        gpu += x["gpu_s"]
        lab_gpu += x["label_gpu_s"] if reward == "label2" else 0.0
    return {"success_rate": round(succ / n, 3), "gpu_s_per_success": round(gpu / max(1, succ), 2),
            "gpu_s_per_success_incl_labeling": round((gpu + lab_gpu) / max(1, succ), 2),
            "guard": b.events}


def fixed_on(sessions, arms, n=6000, seed=0):
    rng = random.Random(seed)
    segs = defaultdict(list)
    for s in sessions:
        segs[s["keep"]["category"]].append(s)
    names = sorted(segs)
    picks = [rng.choice(segs[rng.choice(names)]) for _ in range(n)]
    out = {}
    for a in arms:
        succ = sum(s[a]["success"] for s in picks)
        out[a] = {"success_rate": round(succ / n, 3),
                  "gpu_s_per_success": round(sum(s[a]["gpu_s"] for s in picks) / max(1, succ), 2)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="results/agentbench.jsonl")
    ap.add_argument("--out", default="results/agentbench_v2_summary.json")
    a = ap.parse_args()
    rows = [json.loads(line) for line in open(a.inp, encoding="utf-8")]
    sessions = build(rows)
    pols = list(sessions[0].keys())
    out = {"sessions": len(sessions),
           "forked": sum(s["drop"]["turns"] > 2 for s in sessions),
           "policies": {p: {**summary(sessions, p), **(paired(sessions, p) if p != "keep" else {})} for p in pols},
           "labeler": labeler_eval(rows)}
    witness = sum(s["keep"]["label_gpu_s"] for s in sessions)
    out["labeling_overhead_pct_of_keep_gpu"] = round(100 * witness / sum(s["keep"]["gpu_s"] for s in sessions), 1)
    arms = ("keep", "drop", "restart", "early_stop", "restart@3", "adaptive")
    if len({s["keep"]["seed"] for s in sessions}) > 1:
        online = [s for s in sessions if s["keep"]["seed"] != 0]
        offline = [s for s in sessions if s["keep"]["seed"] == 0]
    else:                                        # one seed: a third of the tasks is the offline screen
        import zlib
        offline = [s for s in sessions if zlib.crc32(s["keep"]["task"].encode()) % 3 == 0]
        online = [s for s in sessions if zlib.crc32(s["keep"]["task"].encode()) % 3 != 0]
    out["bandit"] = {"arms": arms, "stream_sessions": len(online), "prior_sessions": len(offline),
                     "fixed": fixed_on(online, arms)}
    for reward in ("label1", "label2", "truth"):
        for warm in (False, True):
            runs = [bandit_run(online, arms, reward, seed=k, prior_sessions=offline if warm else None) for k in range(5)]
            avg = {k: round(sum(r[k] for r in runs) / len(runs), 3)
                   for k in ("success_rate", "gpu_s_per_success", "gpu_s_per_success_incl_labeling")}
            avg["guard_events"] = sum(len(r["guard"]) for r in runs)
            out["bandit"][f"{reward}{'_warm' if warm else '_cold'}"] = avg
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
