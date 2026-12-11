"""Guarded policy learner: picks a serving policy per workload segment from inferred outcomes.

Objective: most successful tasks per unit of compute, subject to success not dropping below the
holdout (baseline) policy's by more than `epsilon`. Each arm keeps a Beta posterior on success and
a running mean of cost. Thompson sampling scores an arm by sampled_success / mean_cost; arms whose
posterior says they are worse than the holdout by more than epsilon (with probability > `guard_p`)
are disabled for that segment. A fixed share of sessions always runs the holdout.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class ArmStats:
    s: float = 1.0           # Beta(1, 1) prior
    f: float = 1.0
    cost_sum: float = 0.0
    n: int = 0
    disabled: bool = False

    def mean_cost(self, prior: float) -> float:
        return (self.cost_sum + prior) / (self.n + 1)


@dataclass
class GuardedBandit:
    arms: list[str]
    holdout_arm: str
    holdout_share: float = 0.1
    epsilon: float = 0.03
    guard_p: float = 0.9
    min_n_guard: int = 20
    guard_every: int = 25           # run the posterior check every N updates (it costs `draws` samples)
    seed: int = 0
    stats: dict = field(default_factory=dict)       # segment -> arm -> ArmStats
    events: list = field(default_factory=list)      # (step, segment, arm, "disabled")

    def __post_init__(self):
        self.rng = random.Random(self.seed)
        self.step = 0

    def _seg(self, seg: str) -> dict[str, ArmStats]:
        if seg not in self.stats:
            self.stats[seg] = {a: ArmStats() for a in self.arms}
        return self.stats[seg]

    def choose(self, seg: str) -> tuple[str, bool]:
        """Returns (arm, is_holdout)."""
        st = self._seg(seg)
        if self.rng.random() < self.holdout_share:
            return self.holdout_arm, True
        prior_cost = max(1e-9, st[self.holdout_arm].mean_cost(1.0))
        best, best_score = self.holdout_arm, -1.0
        for a in self.arms:
            x = st[a]
            if x.disabled:
                continue
            p = self.rng.betavariate(x.s, x.f)
            score = p / max(1e-9, x.mean_cost(prior_cost))
            if score > best_score:
                best, best_score = a, score
        return best, False

    def set_prior(self, seg: str, arm: str, successes: float, failures: float, mean_cost: float,
                  weight: float = 1.0) -> None:
        """Warm start from an offline screen (replay on the customer's own traces), down-weighted."""
        x = self._seg(seg)[arm]
        x.s += weight * successes
        x.f += weight * failures
        n = weight * (successes + failures)
        x.cost_sum += mean_cost * n
        x.n += int(round(n))

    def update(self, seg: str, arm: str, success: bool | None, cost: float) -> None:
        """success=None: the labeler abstained; the cost is still counted, the success posterior is not."""
        self.step += 1
        st = self._seg(seg)
        x = st[arm]
        x.n += 1
        x.cost_sum += cost
        if success is True:
            x.s += 1
        elif success is False:
            x.f += 1
        if self.step % self.guard_every == 0 or self.step < 200:
            self._guard(seg)

    def _guard(self, seg: str, draws: int = 400) -> None:
        st = self._seg(seg)
        h = st[self.holdout_arm]
        if h.n < self.min_n_guard:
            return
        for a, x in st.items():
            if a == self.holdout_arm or x.disabled or x.n < self.min_n_guard:
                continue
            worse = sum(self.rng.betavariate(x.s, x.f) < self.rng.betavariate(h.s, h.f) - self.epsilon
                        for _ in range(draws)) / draws
            if worse > self.guard_p:
                x.disabled = True
                self.events.append((self.step, seg, a, "disabled"))
