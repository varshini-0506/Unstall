"""Hybrid session labeler: traffic rules + an online model trained on explicitly reported outcomes.

Rules (unstall.outcome.label_session) read test / build verdicts and user reactions from the traffic.
Where clients report real outcomes for some sessions (CI result, accepted change), those sessions
train a small logistic model online on features only the serving layer has:

  rule verdict x confidence, number of checks, failed checks, trailing failures, loop length,
  restarts, stopped, mean and 10th-percentile token log-prob of the final reply.

Model selection is prequential: before each explicit outcome is learned, both the rules and the
model predict it; running accuracies decide which one labels unreported sessions. The model is used
only after `min_train` explicit outcomes and only while it beats the rules. Predictions in the
abstain band are not used to update the learner (cost counts, outcome does not).
"""
from __future__ import annotations

import math
import threading

N_FEATURES = 10


def features(st) -> list[float]:
    lab = st.label
    rule = 0.0
    if lab and lab.outcome != "unknown":
        rule = (1.0 if lab.outcome == "success" else -1.0) * lab.confidence
    lp = st.last_mean_lp if st.last_mean_lp is not None else 0.0
    p10 = st.last_p10_lp if st.last_p10_lp is not None else 0.0
    return [1.0, rule,
            min(lab.n_checks if lab else 0, 20) / 10.0,
            min(lab.n_fail if lab else 0, 20) / 10.0,
            min(st.trailing_fails, 10) / 5.0,
            min(st.loop_len, 10) / 5.0,
            min(st.n_restarts, 10) / 5.0,
            1.0 if st.stopped else 0.0,
            max(lp, -5.0), max(p10, -10.0) / 2.0]


class HybridLabeler:
    def __init__(self, cfg):
        self.cfg = cfg
        self.w = [0.0] * N_FEATURES
        self.n = 0
        self.rule_hits = 0.0
        self.model_hits = 0.0
        self.rule_seen = 0
        self._lock = threading.Lock()

    # ------------------------------------------------------------ model
    def prob(self, x: list[float]) -> float:
        z = sum(a * b for a, b in zip(self.w, x))
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

    @staticmethod
    def record(st, success: bool) -> dict:
        """A training record for one explicit outcome (shared between replicas as JSON)."""
        lab = st.label
        rule = None if not lab or lab.outcome == "unknown" else lab.outcome == "success"
        return {"x": features(st), "y": bool(success), "rule": rule}

    def learn(self, rec: dict) -> None:
        x, success, rule = rec["x"], bool(rec["y"]), rec.get("rule")
        y = 1.0 if success else 0.0
        with self._lock:
            if rule is not None:                 # prequential: score both before learning
                self.rule_seen += 1
                self.rule_hits += float(rule == success)
            if self.n:
                self.model_hits += float((self.prob(x) >= 0.5) == success)
            lr = self.cfg.labeler_lr / math.sqrt(1 + self.n / 50)
            p = self.prob(x)
            for i in range(N_FEATURES):
                reg = self.cfg.labeler_l2 * self.w[i] if i else 0.0
                self.w[i] -= lr * ((p - y) * x[i] + reg)
            self.n += 1

    def use_model(self) -> bool:
        if self.n < self.cfg.labeler_min_train:
            return False
        rule_acc = self.rule_hits / self.rule_seen if self.rule_seen else 0.0
        model_acc = self.model_hits / max(1, self.n - 1)
        return model_acc > rule_acc

    # ------------------------------------------------------------ labelling
    def label(self, st) -> tuple[bool | None, float, str, str]:
        """(success or None to abstain, confidence, source, reason) for a session without explicit outcome."""
        lab = st.label
        if self.cfg.hybrid_labeler and self.use_model():
            p = self.prob(features(st))
            lo, hi = self.cfg.labeler_abstain_band
            if lo < p < hi:
                return None, p, "abstain", f"model p={p:.2f} in abstain band"
            return p >= hi, max(p, 1 - p), "model", f"model p={p:.2f} (n={self.n})"
        if lab and lab.outcome != "unknown" and lab.confidence >= self.cfg.min_label_confidence:
            return lab.outcome == "success", lab.confidence, "traffic", lab.reason
        return None, (lab.confidence if lab else 0.0), "abstain", (lab.reason if lab else "no traffic")

    def snapshot(self) -> dict:
        with self._lock:
            return {"w": list(self.w), "n": self.n, "rule_hits": self.rule_hits, "model_hits": self.model_hits,
                    "rule_seen": self.rule_seen}

    def restore(self, d: dict) -> None:
        with self._lock:
            if len(d.get("w", [])) == N_FEATURES:
                self.w = [float(v) for v in d["w"]]
            self.n = int(d.get("n", 0))
            self.rule_hits = float(d.get("rule_hits", 0))
            self.model_hits = float(d.get("model_hits", 0))
            self.rule_seen = int(d.get("rule_seen", 0))

    def summary(self) -> dict:
        s = self.snapshot()
        return {"explicit_outcomes": s["n"], "using_model": self.use_model(),
                "rule_accuracy": round(s["rule_hits"] / s["rule_seen"], 4) if s["rule_seen"] else None,
                "model_accuracy": round(s["model_hits"] / max(1, s["n"] - 1), 4) if s["n"] > 1 else None,
                "weights": [round(v, 4) for v in s["w"]]}
