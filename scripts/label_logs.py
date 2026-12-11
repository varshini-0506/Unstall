"""Run the outcome labeler and loop detector over local Claude Code transcripts.

No ground truth exists for these sessions, so this reports coverage (how many sessions get a
confident label from traffic alone), the evidence behind each label, and how much of each
session's tool traffic sits inside failure loops.

Usage: python scripts/label_logs.py [--root ~/.claude/projects] [--out results/label_logs.json]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cacc.outcome import detect_loop, events_from_claude_code, label_session, signals  # noqa: E402


def loop_share(events) -> tuple[int, int]:
    """(tool results inside a detected loop, total tool results), scanning the session prefix by prefix."""
    in_loop, total = 0, 0
    for i, e in enumerate(events):
        if e.kind != "tool_result":
            continue
        total += 1
        if detect_loop(events[: i + 1]).in_loop:
            in_loop += 1
    return in_loop, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/.claude/projects"))
    ap.add_argument("--out", default="results/label_logs.json")
    ap.add_argument("--min-tools", type=int, default=5)
    a = ap.parse_args()
    rows = []
    for path in sorted(glob.glob(os.path.join(a.root, "*", "*.jsonl"))):
        ev = events_from_claude_code(path)
        n_tools = sum(e.kind == "tool_call" for e in ev)
        if n_tools < a.min_tools:
            continue
        lab = label_session(ev)
        sig = Counter(s.kind for s in signals(ev))
        il, tot = loop_share(ev)
        rows.append({"session": os.path.basename(path)[:8], "project": os.path.basename(os.path.dirname(path))[-30:],
                     "tool_calls": n_tools, "label": lab.outcome, "confidence": lab.confidence, "reason": lab.reason[:90],
                     "signals": dict(sig), "loop_results": il, "tool_results": tot})
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    n = len(rows)
    by = Counter(r["label"] for r in rows)
    conf = sum(1 for r in rows if r["confidence"] >= 0.7)
    print(f"sessions: {n}   labels: {dict(by)}   confident (>=0.7): {conf}/{n}")
    tot = sum(r["tool_results"] for r in rows)
    il = sum(r["loop_results"] for r in rows)
    print(f"tool results inside detected loops: {il}/{tot} ({100 * il / max(1, tot):.1f}%)")
    print(f"sessions with any loop: {sum(1 for r in rows if r['loop_results'])}/{n}")
    for r in rows:
        print(f"  {r['session']} {r['project']:30s} tools={r['tool_calls']:4d} {r['label']:8s} {r['confidence']:.2f} "
              f"loop={r['loop_results']:3d}  {r['reason']}")


if __name__ == "__main__":
    main()
