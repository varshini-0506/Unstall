"""Verification probes for the outcome labeler.

Diagnosis from the v1 testbed: every session the labeler wrongly called a success had passed the
agent's own tests and failed one hidden edge case (empty input, zero, a negative number, a tie).
The traffic shows a green test run, so a traffic-only labeler cannot see the problem.

The serving layer can do something the traffic cannot: ask the model again. A probe

  1. derives edge-case inputs from the arguments the agent's own tests used (empty, single item,
     zero, negative, boundary +-1, reversed, doubled), and
  2. runs the agent's final code and an independent "witness" solution (one extra sample drawn
     from a clean context) on them.

Disagreement, or the final code crashing where the witness does not, means the green run probably
missed something. The model's own confidence (mean / min token log-probability of the code, only
visible to the serving layer) is a second signal.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


def _mutations(v):
    if isinstance(v, bool):
        return [not v]
    if isinstance(v, int):
        return sorted({0, 1, -1, v - 1, v + 1, -v, 2 * v + 1}, key=abs)
    if isinstance(v, float):
        return [0.0, -v, v / 2]
    if isinstance(v, str):
        out = ["", v[:1], v[::-1], v.upper(), v + v, v[1:], " " + v + " "]
        return [x for x in dict.fromkeys(out) if x != v]
    if isinstance(v, list):
        out = [[], v[:1], v[::-1], v + v, v[1:]]
        if v and all(isinstance(x, int) and not isinstance(x, bool) for x in v):
            out += [[-x for x in v], [0] + v, [v[0]] * 3]
        res = []
        for x in out:
            if x != v and x not in res:
                res.append(x)
        return res
    return []


def probe_inputs(visible_args: list[tuple], limit: int = 30) -> list[tuple]:
    """Edge-case inputs: each visible call with one argument mutated at a time."""
    seen, out = set(), []
    for args in visible_args:
        for i, v in enumerate(args):
            for m in _mutations(v):
                cand = tuple(args[:i]) + (m,) + tuple(args[i + 1:])
                key = repr(cand)
                if key not in seen and key not in {repr(tuple(a)) for a in visible_args}:
                    seen.add(key)
                    out.append(cand)
    # interleave so that each argument position is represented before truncation
    return out[:limit]


@dataclass
class ProbeResult:
    n: int
    agree: float          # share of probes where final and witness give the same result (both raising = same)
    final_crash: float    # share of probes where only the final code raises
    witness_crash: float  # share where only the witness raises


def compare(final_out: list[str], witness_out: list[str]) -> ProbeResult:
    n = min(len(final_out), len(witness_out))
    if n == 0:
        return ProbeResult(0, 1.0, 0.0, 0.0)
    agree = fc = wc = 0
    for a, b in zip(final_out, witness_out):
        ra, rb = a.startswith("raised "), b.startswith("raised ")
        if (ra and rb) or a == b:
            agree += 1
        elif ra:
            fc += 1
        elif rb:
            wc += 1
    return ProbeResult(n, agree / n, fc / n, wc / n)


# ---------------------------------------------------------------- label v2


@dataclass
class LabelV2:
    outcome: str          # success | failure | unknown (abstain)
    confidence: float
    reason: str


def label_v2(visible_pass: bool, probe: ProbeResult | None, mean_lp: float | None = None,
             agree_min: float = 0.9, abstain_band: tuple[float, float] = (0.6, 0.9)) -> LabelV2:
    """Traffic verdict, then the probe decides how far to trust a green run.

    failure            last check red (v1 was 100% precise on these)
    success            green, and the witness agrees on >= agree_min of the edge cases
    unknown (abstain)  green but the witness agrees on only part of them
    failure            green but the witness disagrees on most edge cases, or the code crashes on
                       edge cases the witness handles
    """
    if not visible_pass:
        return LabelV2("failure", 0.9, "last check failed")
    if probe is None or probe.n == 0:
        return LabelV2("success", 0.6, "green run, no probe")
    lo, hi = abstain_band
    if probe.final_crash > 0.15 and probe.final_crash > probe.witness_crash:
        return LabelV2("failure", 0.7, f"crashes on {probe.final_crash:.0%} of edge cases the witness handles")
    if probe.agree >= agree_min:
        conf = 0.9 if (mean_lp is None or mean_lp > -0.35) else 0.8
        return LabelV2("success", conf, f"green run, witness agrees on {probe.agree:.0%} of edge cases")
    if probe.agree >= lo:
        return LabelV2("unknown", 0.5, f"green run, witness agrees on only {probe.agree:.0%}")
    return LabelV2("failure", 0.6, f"green run, witness disagrees on {1 - probe.agree:.0%} of edge cases")


def logistic_fit(X: list[list[float]], y: list[int], l2: float = 0.1, iters: int = 3000, lr: float = 0.3):
    """Tiny L2 logistic regression (no numpy / sklearn dependency); returns weights incl. bias."""
    d = len(X[0]) + 1
    w = [0.0] * d
    n = len(X)
    for _ in range(iters):
        g = [0.0] * d
        for xi, yi in zip(X, y):
            z = w[0] + sum(a * b for a, b in zip(w[1:], xi))
            p = 1 / (1 + math.exp(-max(-30, min(30, z))))
            e = p - yi
            g[0] += e
            for j, a in enumerate(xi):
                g[j + 1] += e * a
        for j in range(d):
            w[j] -= lr * (g[j] / n + (l2 * w[j] if j else 0))
    return w


def logistic_predict(w, x) -> float:
    z = w[0] + sum(a * b for a, b in zip(w[1:], x))
    return 1 / (1 + math.exp(-max(-30, min(30, z))))
