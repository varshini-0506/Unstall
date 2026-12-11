"""Thread-safe, persistable wrapper around the guarded Thompson bandit (unstall.bandit)."""
from __future__ import annotations

import dataclasses
import json
import threading

from .bandit import ArmStats, GuardedBandit


class Learner:
    def __init__(self, cfg):
        self.cfg = cfg
        self._lock = threading.Lock()
        self.bandit = GuardedBandit(arms=list(cfg.policies), holdout_arm=cfg.holdout_policy,
                                    holdout_share=cfg.holdout_share, epsilon=cfg.epsilon, guard_p=cfg.guard_p,
                                    min_n_guard=cfg.min_n_guard, seed=cfg.learner_seed)
        self.dirty = False

    def choose(self, segment: str) -> tuple[str, bool]:
        with self._lock:
            return self.bandit.choose(segment)

    def update(self, segment: str, policy: str, success: bool | None, cost: float) -> list[tuple[str, str]]:
        """Returns (segment, policy) pairs the guard newly disabled (to share with other replicas)."""
        if policy not in self.bandit.arms:      # policy removed from the config since the session started
            return []
        with self._lock:
            before = len(self.bandit.events)
            self.bandit.update(segment, policy, success, cost)
            self.dirty = True
            return [(e[1], e[2]) for e in self.bandit.events[before:]]

    def apply_shared(self, stats: dict) -> None:
        """Replace local counts with the replicas' shared totals (redis backend)."""
        with self._lock:
            for seg, arms in stats.items():
                st = self.bandit._seg(seg)
                for a, x in arms.items():
                    if a in st:
                        st[a] = ArmStats(**x)

    def set_prior(self, segment: str, policy: str, successes: float, failures: float, mean_cost: float,
                  weight: float = 0.5) -> None:
        with self._lock:
            self.bandit.set_prior(segment, policy, successes, failures, mean_cost, weight)
            self.dirty = True

    def snapshot(self) -> dict:
        with self._lock:
            b = self.bandit
            return {"step": b.step,
                    "stats": {seg: {a: dataclasses.asdict(x) for a, x in arms.items()} for seg, arms in b.stats.items()},
                    "events": list(b.events)[-1000:]}

    def restore(self, snap: dict) -> None:
        with self._lock:
            b = self.bandit
            b.step = int(snap.get("step", 0))
            b.events = [tuple(e) for e in snap.get("events", [])]
            for seg, arms in snap.get("stats", {}).items():
                st = b._seg(seg)
                for a, x in arms.items():
                    if a in st:
                        st[a] = ArmStats(**x)

    def summary(self) -> dict:
        snap = self.snapshot()
        out = {}
        for seg, arms in snap["stats"].items():
            rows = {}
            for a, x in arms.items():
                n = x["n"]
                rows[a] = {"sessions": n, "success_mean": round(x["s"] / (x["s"] + x["f"]), 4),
                           "mean_cost": round(x["cost_sum"] / n, 2) if n else None, "disabled": x["disabled"]}
            out[seg] = rows
        return {"step": snap["step"], "holdout": self.cfg.holdout_policy, "segments": out,
                "guard_events": snap["events"][-50:]}

    def to_json(self) -> str:
        return json.dumps(self.snapshot())
