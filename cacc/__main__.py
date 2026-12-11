"""CLI: python -m cacc {audit,replay,proxy}"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict


def _load(args):
    from .transcripts import load_dir
    return load_dir(args.root, exclude=tuple(args.exclude or ()))


def cmd_replay(args) -> list[tuple[str, float, float]]:
    from .replay import POLICIES, run_all
    sessions = _load(args)
    res, _ = run_all(sessions, policies=POLICIES)
    agg: dict[str, dict] = defaultdict(lambda: defaultdict(float))
    for r in res:
        a = agg[r.policy]
        for k in ("total", "refetch_cost", "ping_cost"):
            a[k] += getattr(r, k)
        for k in ("n_removed", "n_refetch", "n_pings", "n_edit_events"):
            a[k] += getattr(r, k)
    actual = sum(r.actual_cost() for s in sessions for r in s.requests)
    base = agg["none"]["total"]
    rows = [(p, agg[p]["total"], 100 * (agg[p]["total"] - base) / base) for p in POLICIES]
    if not args.quiet:
        print(f"sessions={len(sessions)} requests={sum(s.n for s in sessions)} "
              f"actual_bill={actual / 1e6:.3f}M sim_no_edits={base / 1e6:.3f}M "
              f"sim_error={100 * (base - actual) / actual:+.2f}%")
        print(f"{'policy':22s}{'cost(M)':>9s}{'vs none':>9s}{'removed':>9s}{'refetch':>9s}{'pings':>7s}")
        for p, c, d in rows:
            a = agg[p]
            print(f"{p:22s}{c / 1e6:9.3f}{d:+8.1f}%{int(a['n_removed']):9d}{a['n_refetch']:9.0f}{int(a['n_pings']):7d}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"actual": actual, "policies": {p: dict(agg[p]) for p in POLICIES}}, f, indent=1)
    return rows


def cmd_audit(args) -> None:
    from .audit import audit_sessions, render
    sessions = _load(args)
    args.quiet, args.json = True, None
    rows = cmd_replay(args)
    md = render(audit_sessions(sessions), rows)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(md)
    print(md)


def cmd_proxy(args) -> None:
    import uvicorn
    from .proxy import ContextCompiler, ProxyConfig
    cfg = ProxyConfig(upstream=args.upstream, holdout_share=args.holdout, keep_warm=not args.no_keep_warm,
                      choose_ttl=not args.no_ttl, edits=not args.no_edits, canonicalize=args.canonicalize)
    uvicorn.run(ContextCompiler(cfg).app(), host=args.host, port=args.port)


def main() -> None:
    ap = argparse.ArgumentParser(prog="cacc")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("audit", "replay"):
        p = sub.add_parser(name)
        p.add_argument("--root", default=os.path.expanduser("~/.claude/projects"))
        p.add_argument("--exclude", nargs="*")
        p.add_argument("--json")
        p.add_argument("--out")
        p.add_argument("--quiet", action="store_true")
    p = sub.add_parser("proxy")
    p.add_argument("--upstream", default="https://api.anthropic.com")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8787)
    p.add_argument("--holdout", type=float, default=0.1)
    p.add_argument("--no-keep-warm", action="store_true")
    p.add_argument("--no-ttl", action="store_true")
    p.add_argument("--no-edits", action="store_true")
    p.add_argument("--canonicalize", action="store_true")
    args = ap.parse_args()
    {"audit": cmd_audit, "replay": cmd_replay, "proxy": cmd_proxy}[args.cmd](args)


if __name__ == "__main__":
    main()
