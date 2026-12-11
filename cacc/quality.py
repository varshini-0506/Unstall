"""Quality guard: holdout assignment, warning signals, error budget, and verified-savings stats."""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass, field


def in_holdout(session_key: str, share: float, salt: str = "cacc") -> bool:
    if share <= 0:
        return False
    h = int(hashlib.sha256(f"{salt}:{session_key}".encode()).hexdigest()[:8], 16)
    return (h / 0xFFFFFFFF) < share


@dataclass
class ErrorBudget:
    """Self-tuning caution. Each removal 'spends' budget when it is retrieved back; when the
    retrieve rate over the recent window exceeds the target, caution rises (fewer, safer edits);
    when well under target, it relaxes back toward 1."""
    target_retrieve_rate: float = 0.05
    window: int = 50
    caution: float = 1.0
    max_caution: float = 8.0
    _events: list[int] = field(default_factory=list)   # 1 = removal later retrieved, 0 = not

    def record_removal(self, retrieved: bool) -> None:
        self._events.append(1 if retrieved else 0)
        self._events = self._events[-self.window:]
        self._update()

    def record_warning(self, weight: float = 1.0) -> None:
        """Other warning signals: failed patch, extra test reruns, extra turns."""
        self.caution = min(self.max_caution, self.caution * (1.0 + 0.25 * weight))

    def _update(self) -> None:
        if len(self._events) < 5:
            return
        rate = sum(self._events) / len(self._events)
        if rate > self.target_retrieve_rate:
            self.caution = min(self.max_caution, self.caution * 1.5)
        elif rate < self.target_retrieve_rate / 2:
            self.caution = max(1.0, self.caution * 0.9)

    @property
    def retrieve_rate(self) -> float:
        return sum(self._events) / len(self._events) if self._events else 0.0


@dataclass
class Outcome:
    session: str
    holdout: bool
    success: bool
    cost: float
    seconds: float = 0.0


def cost_per_success(outcomes: list[Outcome]) -> float:
    s = sum(o.success for o in outcomes)
    return sum(o.cost for o in outcomes) / s if s else math.inf


def compare(outcomes: list[Outcome], n_boot: int = 2000, seed: int = 0) -> dict:
    """Treatment vs holdout: success rates, cost per success, bootstrap 95% CI of the ratio."""
    t = [o for o in outcomes if not o.holdout]
    h = [o for o in outcomes if o.holdout]
    res = {"n_treat": len(t), "n_hold": len(h)}
    if not t or not h:
        return res
    res["success_treat"] = sum(o.success for o in t) / len(t)
    res["success_hold"] = sum(o.success for o in h) / len(h)
    res["cps_treat"] = cost_per_success(t)
    res["cps_hold"] = cost_per_success(h)
    rng = random.Random(seed)
    ratios, dsucc = [], []
    for _ in range(n_boot):
        bt = [rng.choice(t) for _ in t]
        bh = [rng.choice(h) for _ in h]
        a, b = cost_per_success(bt), cost_per_success(bh)
        if math.isfinite(a) and math.isfinite(b) and b > 0:
            ratios.append(a / b)
        dsucc.append(sum(o.success for o in bt) / len(bt) - sum(o.success for o in bh) / len(bh))
    ratios.sort()
    dsucc.sort()
    if ratios:
        res["cps_ratio_ci95"] = (ratios[int(0.025 * len(ratios))], ratios[int(0.975 * len(ratios)) - 1])
    res["success_diff_ci95"] = (dsucc[int(0.025 * len(dsucc))], dsucc[int(0.975 * len(dsucc)) - 1])
    lo, hi = res.get("cps_ratio_ci95", (math.nan, math.nan))
    res["verdict"] = ("cheaper, quality held" if hi < 1 and res["success_diff_ci95"][0] > -0.02
                      else "not proven")
    return res


def holdout_sample_size(p: float, delta: float, alpha_z: float = 1.96, power_z: float = 0.84) -> int:
    """Sessions per arm to detect a success-rate drop of `delta` from baseline rate p."""
    q = p - delta
    pbar = (p + q) / 2
    num = (alpha_z * math.sqrt(2 * pbar * (1 - pbar)) + power_z * math.sqrt(p * (1 - p) + q * (1 - q))) ** 2
    return math.ceil(num / delta ** 2)
