"""Minimal Prometheus text-format metrics (no dependency)."""
from __future__ import annotations

import threading
from collections import defaultdict

_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, float("inf"))


def _lbl(labels: dict) -> str:
    if not labels:
        return ""
    inner = ",".join(f'{k}="{str(v).replace(chr(34), "")}"' for k, v in sorted(labels.items()))
    return "{" + inner + "}"


class Metrics:
    def __init__(self, prefix: str = "unstall"):
        self.p = prefix
        self._lock = threading.Lock()
        self.counters: dict[tuple, float] = defaultdict(float)
        self.gauges: dict[tuple, float] = {}
        self.hist: dict[tuple, list] = {}
        self.help: dict[str, tuple[str, str]] = {}

    def inc(self, name: str, value: float = 1.0, help: str = "", **labels) -> None:
        with self._lock:
            self.help.setdefault(name, ("counter", help))
            self.counters[(name, tuple(sorted(labels.items())))] += value

    def set(self, name: str, value: float, help: str = "", **labels) -> None:
        with self._lock:
            self.help.setdefault(name, ("gauge", help))
            self.gauges[(name, tuple(sorted(labels.items())))] = value

    def observe(self, name: str, value: float, help: str = "", **labels) -> None:
        with self._lock:
            self.help.setdefault(name, ("histogram", help))
            k = (name, tuple(sorted(labels.items())))
            h = self.hist.setdefault(k, [[0] * len(_BUCKETS), 0.0, 0])
            for i, b in enumerate(_BUCKETS):
                if value <= b:
                    h[0][i] += 1
            h[1] += value
            h[2] += 1

    def render(self) -> str:
        out = []
        with self._lock:
            done = set()
            for store, kind in ((self.counters, "counter"), (self.gauges, "gauge")):
                for (name, labels), v in sorted(store.items()):
                    full = f"{self.p}_{name}"
                    if full not in done:
                        out.append(f"# HELP {full} {self.help[name][1]}")
                        out.append(f"# TYPE {full} {kind}")
                        done.add(full)
                    out.append(f"{full}{_lbl(dict(labels))} {v}")
            for (name, labels), (counts, total, n) in sorted(self.hist.items()):
                full = f"{self.p}_{name}"
                if full not in done:
                    out.append(f"# HELP {full} {self.help[name][1]}")
                    out.append(f"# TYPE {full} histogram")
                    done.add(full)
                lab = dict(labels)
                for b, c in zip(_BUCKETS, counts):
                    le = "+Inf" if b == float("inf") else str(b)
                    out.append(f"{full}_bucket{_lbl({**lab, 'le': le})} {c}")
                out.append(f"{full}_sum{_lbl(lab)} {total}")
                out.append(f"{full}_count{_lbl(lab)} {n}")
        return "\n".join(out) + "\n"
