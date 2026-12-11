"""Summarise an e2e run: success and engine cost per arm, paired against `keep` (the unchanged baseline).

Cost units match the gateway's token cost model: uncached prompt tokens * w_prefill + cached prompt
tokens * w_cached + completion tokens * w_decode. Latency per success = summed request latency of all
sessions / successful sessions (client-side wall time, includes queueing under load).

    python -m e2e.report --inp e2e.jsonl --out e2e_summary.json
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict


def cost(r, w_prefill=1.0, w_cached=0.1, w_decode=8.0):
    c = r["cached_tokens"]
    return max(0, r["prompt_tokens"] - c) * w_prefill + c * w_cached + r["completion_tokens"] * w_decode


def per_arm(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["arm"]].append(r)
    out = {}
    for arm, rs in by.items():
        n = len(rs)
        succ = sum(r["hidden_pass"] for r in rs)
        tot_cost = sum(cost(r) for r in rs)
        lat = sum(r["latency_s"] for r in rs)
        pt = sum(r["prompt_tokens"] for r in rs)
        out[arm] = {"sessions": n, "success": round(succ / n, 4), "visible_success": round(sum(r["visible_pass"] for r in rs) / n, 4),
                    "errors": sum(1 for r in rs if r["error"]), "mean_turns": round(sum(r["turns"] for r in rs) / n, 2),
                    "cost_per_success": round(tot_cost / succ) if succ else None,
                    "latency_per_success_s": round(lat / succ, 2) if succ else None,
                    "prompt_tokens": pt, "cache_hit_rate": round(sum(r["cached_tokens"] for r in rs) / pt, 4) if pt else None,
                    "completion_tokens": sum(r["completion_tokens"] for r in rs),
                    "label_agreement": _label_agree(rs)}
    return out


def _label_agree(rs):
    xs = [(r["gw_outcome"], r["visible_pass"]) for r in rs if r.get("gw_outcome") in ("success", "failure")]
    if not xs:
        return None
    return round(sum((o == "success") == v for o, v in xs) / len(xs), 4)


def paired(rows, arm, base="keep", iters=2000, seed=0):
    idx = defaultdict(dict)
    for r in rows:
        idx[(r["task"], r["seed"])][r["arm"]] = r
    pairs = [(d[arm], d[base]) for d in idx.values() if arm in d and base in d]
    if len(pairs) < 5:
        return None
    rng = random.Random(seed)

    def stats(ps):
        sa = sum(a["hidden_pass"] for a, _ in ps)
        sb = sum(b["hidden_pass"] for _, b in ps)
        ca = sum(cost(a) for a, _ in ps)
        cb = sum(cost(b) for _, b in ps)
        d_succ = (sa - sb) / len(ps)
        cps = (ca / sa) / (cb / sb) - 1 if sa and sb else float("nan")
        return d_succ, cps

    point = stats(pairs)
    boots = [stats([pairs[rng.randrange(len(pairs))] for _ in pairs]) for _ in range(iters)]
    ds = sorted(b[0] for b in boots)
    cs = sorted(b[1] for b in boots if b[1] == b[1])

    def ci(xs):
        return [round(xs[int(0.025 * len(xs))], 4), round(xs[int(0.975 * len(xs)) - 1], 4)] if xs else None
    return {"pairs": len(pairs), "success_delta": round(point[0], 4), "success_delta_ci95": ci(ds),
            "cost_per_success_change": round(point[1], 4), "cost_per_success_change_ci95": ci(cs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", nargs="+", required=True)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    rows = [json.loads(line) for p in a.inp for line in open(p, encoding="utf-8")]
    arms = per_arm(rows)
    res = {"arms": arms, "vs_keep": {arm: paired(rows, arm) for arm in arms if arm != "keep"}}
    txt = json.dumps(res, indent=1)
    print(txt)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(txt)


if __name__ == "__main__":
    main()
