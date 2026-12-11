"""Reproduce every replay number in RESULTS.md: python scripts/run_experiments.py"""
import json
import os
from collections import defaultdict

from cacc.audit import audit_sessions, render
from cacc.predictor import annotate
from cacc.pricing import ANTHROPIC, OPENAI
from cacc.replay import POLICIES, PolicyConfig, policy_config, simulate, train_models
from cacc.transcripts import load_dir

os.makedirs("results", exist_ok=True)
sessions = load_dir(exclude=("Cache-aware-context-compiler",))
anns = {s.id: annotate(s.blocks) for s in sessions}
actual = sum(r.actual_cost() for s in sessions for r in s.requests)


def configs():
    for p in POLICIES:
        yield p, policy_config(p)
    yield "ttl_choice_only", PolicyConfig("ttl_choice_only", choose_ttl=True)
    yield "keep_warm_only", PolicyConfig("keep_warm_only", keep_warm=True)


def run(price):
    agg = defaultdict(lambda: defaultdict(float))
    per_session = defaultdict(dict)
    for s in sessions:
        train = [t for t in sessions if t.source != s.source]
        models = train_models(train, anns)
        for name, pc in configs():
            r = simulate(s, pc, models, anns[s.id], price)
            a = agg[name]
            a["total"] += r.total
            for k in ("refetch_cost", "ping_cost", "n_removed", "n_refetch", "n_pings", "n_edit_events",
                      "removed_tokens", "read_tokens", "write_tokens"):
                a[k] += getattr(r, k)
            a["ttl_1h_requests"] += r.ttl_1h_share * r.n_requests
            per_session[s.id][name] = r.total
    return agg, per_session


out = {"sessions": len(sessions), "requests": sum(s.n for s in sessions), "actual_anthropic": actual}
for label, price in (("anthropic", ANTHROPIC), ("openai_pricing", OPENAI)):
    agg, per = run(price)
    base = agg["none"]["total"]
    out[label] = {k: dict(v) | {"vs_none_pct": 100 * (v["total"] - base) / base} for k, v in agg.items()}
    wins = sum(1 for s in per.values() if s["autopilot_free_only"] < s["none"])
    out[label]["sessions_where_autopilot_free_only_wins"] = wins
    print(f"\n== {label}: sim no-edits {base / 1e6:.3f}M (actual bill {actual / 1e6:.3f}M) ==")
    for k, v in agg.items():
        print(f"{k:22s} {v['total'] / 1e6:8.3f}M {100 * (v['total'] - base) / base:+7.1f}%  removed {int(v['n_removed']):4d}"
              f"  refetch {int(v['n_refetch']):3d}  pings {int(v['n_pings']):3d}  1h-writes {int(v['ttl_1h_requests'])}")
    print("autopilot_free_only cheaper in", wins, "of", len(per), "sessions")
with open("results/replay.json", "w") as f:
    json.dump(out, f, indent=1)
rows = [(k, v["total"], v["vs_none_pct"]) for k, v in out["anthropic"].items() if isinstance(v, dict)]
md = render(audit_sessions(sessions), rows)
with open("results/audit.md", "w", encoding="utf-8") as f:
    f.write(md)
print(md)
