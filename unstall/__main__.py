"""unstall command line.

  unstall serve  [--config unstall.toml] [--upstream URL] [--port N] [--mode enforce|shadow|off]
  unstall report [--db unstall.db] [--since HOURS]     success and cost per policy from closed sessions
  unstall export [--db unstall.db] --out sessions.csv
  unstall replay [--db unstall.db] [--config ...] [--apply http://gateway:9000] [--weight 0.5]
                   offline screen: from sessions that ran unchanged (shadow mode / keep / holdout),
                   estimate success and cost of the policies that can be derived exactly from the
                   logged requests (stop at loop, keep@N budgets) and optionally load them as priors
  unstall check-config [--config unstall.toml]
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time


def _cfg(a):
    from unstall.config import Config
    cfg = Config.load(a.config)
    for k in ("upstream_url", "port", "mode", "host", "store_path"):
        v = getattr(a, k, None)
        if v is not None:
            setattr(cfg, k, v)
    cfg.validate()
    return cfg


def report(rows: list[dict]) -> dict:
    by: dict[str, dict] = {}
    for r in rows:
        key = r["policy"] or "not forked"
        d = by.setdefault(key, {"sessions": 0, "success": 0, "failure": 0, "unknown": 0, "cost": 0.0,
                                "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "latency_s": 0.0})
        d["sessions"] += 1
        d[r["outcome"]] += 1
        for k in ("cost", "prompt_tokens", "cached_tokens", "completion_tokens", "latency_s"):
            d[k] += r[k] or 0
    for d in by.values():
        labelled = d["success"] + d["failure"]
        d["success_rate"] = round(d["success"] / labelled, 4) if labelled else None
        d["cost_per_success"] = round(d["cost"] / d["success"], 1) if d["success"] else None
        d["latency_per_success_s"] = round(d["latency_s"] / d["success"], 2) if d["success"] else None
        d["cache_hit_rate"] = round(d["cached_tokens"] / d["prompt_tokens"], 4) if d["prompt_tokens"] else None
        d["cost"] = round(d["cost"], 1)
        d["latency_s"] = round(d["latency_s"], 2)
    return by


def replay(sessions: list[dict], requests: dict[str, list[dict]], cfg) -> dict:
    """Counterfactual outcomes of log-derivable policies on unchanged sessions.

    A session that is stopped before it ended counts as a failure and is charged only for the
    requests before the stop (a stop answers without calling the engine). Policies that change
    what the model sees (drop / digest / restart) cannot be derived from logs and are not estimated."""
    from unstall.policies import parse_policy
    derivable = []
    for p in cfg.policies:
        spec = parse_policy(p)
        if spec.name == "stop" or (spec.name == "keep" and spec.budget):
            derivable.append((p, spec))
    out: dict = {}
    used = 0
    for s in sessions:
        if s["policy"] not in (None, "", "keep") or s["outcome"] not in ("success", "failure"):
            continue
        reqs = requests.get(s["sid"]) or []
        if not reqs:
            continue
        used += 1
        seg = s["segment"] or "default"
        succ = s["outcome"] == "success"
        segd = out.setdefault(seg, {})
        k = segd.setdefault("keep", {"successes": 0, "failures": 0, "cost": 0.0})
        k["successes" if succ else "failures"] += 1
        k["cost"] += sum(r["cost"] or 0 for r in reqs)
        for name, spec in derivable:
            stop_at = None
            forked = False
            for i, r in enumerate(reqs):
                fails = r["fails"] or 0
                if fails >= cfg.fork_after_failures:
                    forked = True
                if not forked or r["last_verdict"] != "fail":
                    continue
                if spec.name == "stop" and (r["loop_len"] or 0) >= cfg.loop_min_repeats:
                    stop_at = i
                    break
                if spec.budget and (r["total_fails"] or fails) >= spec.budget:
                    stop_at = i
                    break
            d = segd.setdefault(name, {"successes": 0, "failures": 0, "cost": 0.0})
            ok = succ and stop_at is None
            d["successes" if ok else "failures"] += 1
            d["cost"] += sum((r["cost"] or 0) for r in (reqs if stop_at is None else reqs[:stop_at]))
    for segd in out.values():
        for d in segd.values():
            n = d["successes"] + d["failures"]
            d["mean_cost"] = round(d["cost"] / n, 2) if n else 0.0
            d["success_rate"] = round(d["successes"] / n, 4) if n else None
            d["cost_per_success"] = round(d["cost"] / d["successes"], 1) if d["successes"] else None
            d["cost"] = round(d["cost"], 1)
    return {"sessions_used": used, "derivable_policies": ["keep"] + [n for n, _ in derivable], "segments": out}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="unstall")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--config")
    s.add_argument("--upstream", dest="upstream_url")
    s.add_argument("--host")
    s.add_argument("--port", type=int)
    s.add_argument("--mode", choices=["off", "shadow", "enforce"])
    s.add_argument("--db", dest="store_path")
    s.add_argument("--workers", type=int, default=1, help="keep 1: session state lives in the process")
    r = sub.add_parser("report")
    r.add_argument("--db", default="unstall.db")
    r.add_argument("--since", type=float, default=0, help="hours back (0 = all)")
    e = sub.add_parser("export")
    e.add_argument("--db", default="unstall.db")
    e.add_argument("--out", required=True)
    rp = sub.add_parser("replay")
    rp.add_argument("--db", default="unstall.db")
    rp.add_argument("--config")
    rp.add_argument("--since", type=float, default=0, help="hours back (0 = all)")
    rp.add_argument("--apply", default="", help="gateway URL: load the estimates as learner priors")
    rp.add_argument("--weight", type=float, default=0.5, help="prior weight (0.5 = half a real session each)")
    rp.add_argument("--api-key", default="")
    c = sub.add_parser("check-config")
    c.add_argument("--config")
    a = ap.parse_args(argv)

    if a.cmd == "serve":
        cfg = _cfg(a)
        logging.basicConfig(level=cfg.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
        if a.workers != 1:
            sys.exit("unstall keeps per-session state in memory: run one worker per process and put "
                     "several processes behind a load balancer with session affinity on the session header")
        import uvicorn
        from unstall.server import create_app
        tls = {"ssl_certfile": cfg.ssl_certfile, "ssl_keyfile": cfg.ssl_keyfile} if cfg.ssl_certfile else {}
        uvicorn.run(create_app(cfg), host=cfg.host, port=cfg.port, log_level=cfg.log_level.lower(),
                    timeout_keep_alive=75, **tls)
    elif a.cmd in ("report", "export"):
        from unstall.store import Store
        st = Store(a.db)
        since = time.time() - a.since * 3600 if getattr(a, "since", 0) else 0
        rows = st.sessions(since)
        if a.cmd == "report":
            print(json.dumps(report(rows), indent=1))
        else:
            with open(a.out, "w", newline="", encoding="utf-8") as f:
                if rows:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
            print(f"{len(rows)} sessions -> {a.out}")
    elif a.cmd == "replay":
        from unstall.config import Config
        from unstall.store import Store
        cfg = Config.load(a.config)
        st = Store(a.db)
        since = time.time() - a.since * 3600 if a.since else 0
        sess = st.sessions(since)
        reqs = st.requests_of([s["sid"] for s in sess])
        if not any(reqs.values()):
            sys.exit("no request log in this database: run the gateway with log_requests = true (shadow mode)")
        res = replay(sess, reqs, cfg)
        changed = sum(1 for x in sess if x["policy"] not in (None, "", "keep"))
        if changed:
            res["warning"] = (f"{changed} sessions ran other policies (enforce mode). The unchanged sessions are then "
                              "mostly ones that never got stuck, so these estimates are optimistic. Replay data "
                              "recorded in shadow mode for unbiased priors.")
            print("warning: " + res["warning"], file=sys.stderr)
        print(json.dumps(res, indent=1))
        if a.apply:
            import httpx
            h = {"authorization": f"Bearer {a.api_key}"} if a.api_key else {}
            for seg, pols in res["segments"].items():
                for pol, d in pols.items():
                    if pol not in cfg.policies:
                        continue
                    r = httpx.post(a.apply.rstrip("/") + "/unstall/v1/learner/prior", headers=h, timeout=30,
                                   json={"segment": seg, "policy": pol, "successes": d["successes"],
                                         "failures": d["failures"], "mean_cost": d["mean_cost"], "weight": a.weight})
                    print(f"prior {seg} / {pol}: {r.status_code}" + ("" if r.status_code == 200 else f" {r.text[:120]}"))
    else:
        cfg = _cfg(a)
        print(json.dumps(cfg.__dict__, indent=1, default=str))


if __name__ == "__main__":
    main()
