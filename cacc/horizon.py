"""Remaining-turn and idle-gap estimators (learned from other sessions, never from the future)."""
from __future__ import annotations

import bisect
from dataclasses import dataclass, field


@dataclass
class HorizonEstimator:
    """E[remaining requests | k requests so far], blending an empirical survival estimate with a
    Lindy prior (a session that has lasted k turns is expected to last about k more)."""
    lengths: list[int] = field(default_factory=list)
    lindy_weight: float = 0.5
    lindy_factor: float = 0.5
    floor: float = 3.0
    cap: float = 400.0

    def expected_remaining(self, k: int) -> float:
        lindy = max(self.lindy_factor * k, self.floor)
        longer = sorted(L - k for L in self.lengths if L > k)
        if len(longer) >= 2:
            emp = longer[len(longer) // 2]          # median: robust to a few very long sessions
            w = self.lindy_weight if len(longer) >= 5 else max(self.lindy_weight, 0.75)
            est = w * lindy + (1 - w) * emp
        else:
            est = lindy
        return min(max(est, self.floor), self.cap)


@dataclass
class GapModel:
    """Empirical distribution of idle gaps between consecutive requests (seconds)."""
    gaps: list[float] = field(default_factory=list)

    def __post_init__(self):
        self.gaps = sorted(self.gaps)

    def _cdf(self, x: float) -> float:
        if not self.gaps:
            return 1.0
        return bisect.bisect_right(self.gaps, x) / len(self.gaps)

    def p_return_by(self, elapsed: float, horizon: float) -> float:
        """P(next request arrives within (elapsed, elapsed+horizon] | none so far)."""
        surv = 1.0 - self._cdf(elapsed)
        if surv <= 1e-9:
            return 0.0
        return max(0.0, (self._cdf(elapsed + horizon) - self._cdf(elapsed)) / surv)

    def p_gap_between(self, lo: float, hi: float) -> float:
        return max(0.0, self._cdf(hi) - self._cdf(lo))
