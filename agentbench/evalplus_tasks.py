"""HumanEval+ / MBPP+ tasks for the testbed (used on RunPod).

EvalPlus fits the testbed's design exactly: each task has the original "base" tests and many extra
"plus" tests written to catch edge cases. The agent sees the first few base tests (its test tool);
the hidden ground truth is all base tests plus up to `plus_cap` plus tests. Expected outputs come
from the canonical solution, run in the sandbox.

Needs `pip install evalplus==0.3.1 --no-deps datasets wget appdirs tempdir multipledispatch`
(the dataset itself is downloaded from the EvalPlus GitHub release on first use).
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from agentbench.sandbox import execute


@dataclass
class PlusTask:
    name: str
    category: str
    spec: str
    signature: str
    prelude: str
    atol: float
    visible: list = field(default_factory=list)
    hidden: list = field(default_factory=list)
    visible_exp: list = field(default_factory=list)
    hidden_exp: list = field(default_factory=list)
    message: str = ""
    unordered: bool = False      # the benchmark's own assertion compares as sets

    def cases(self, which: str):
        if which == "visible":
            return list(zip(self.visible, self.visible_exp))
        return list(zip(self.hidden, self.hidden_exp))


def _load_raw(bench: str) -> dict:
    import importlib.util
    import sys
    import types
    if "datasets" not in sys.modules and importlib.util.find_spec("datasets") is None:
        # evalplus.data/__init__ imports `datasets` for loaders we do not use; the HumanEval+ / MBPP+
        # loaders only download a release file. A stub avoids installing the heavy package.
        stub = types.ModuleType("datasets")

        def _no(*_a, **_k):
            raise ImportError("datasets is not installed")
        stub.load_dataset = _no
        sys.modules["datasets"] = stub
    if bench == "humanevalplus":
        from evalplus.data.humaneval import get_human_eval_plus
        return get_human_eval_plus()
    if bench == "mbppplus":
        from evalplus.data.mbpp import get_mbpp_plus
        return get_mbpp_plus()
    raise ValueError(bench)


def _fmt_call(fn, args, exp, limit=300):
    s = f"assert {fn}({', '.join(repr(a) for a in args)}) == {exp!r}"
    return s if len(s) <= limit else None


def load(bench: str, n_visible: int = 3, plus_cap: int = 100, limit: int = 0, log=print,
         max_gt_s: float = 20.0) -> list[PlusTask]:
    raw = _load_raw(bench)
    tasks = []
    for tid, t in raw.items():
        if limit and len(tasks) >= limit:
            break
        fn = t["entry_point"]
        base = [tuple(a) for a in t["base_input"]]
        plus = [tuple(a) for a in t["plus_input"]][:plus_cap]
        if bench == "humanevalplus":
            prelude = t["prompt"].rstrip() + "\n    pass\n"
            ref_code = t["prompt"] + t["canonical_solution"]
            m = re.findall(rf"^def {re.escape(fn)}\(.*$", t["prompt"], re.M)
            signature = m[-1] if m else f"def {fn}(...)"
            spec = "Complete this Python function so that it does what its docstring says:\n\n```python\n" \
                   + t["prompt"].strip() + "\n```"
        else:
            prelude = ""
            ref_code = t["canonical_solution"]
            signature = f"def {fn}(...)"
            spec = t["prompt"].strip().strip('"').strip() + f"\n\nWrite the Python function `{fn}`."
        allin = base + plus
        t0 = time.time()
        gt = execute(ref_code, fn, allin, None, "", timeout=120)
        if time.time() - t0 > max_gt_s:
            log(f"skip {tid}: reference solution needs {time.time() - t0:.0f}s on the hidden tests")
            continue
        if "rows" not in gt or any(r.get("raised") for r in gt["rows"]):
            log(f"skip {tid}: ground truth failed ({gt.get('load_error') or gt.get('timeout') or 'raised'})")
            continue
        outs = [r["raw"] for r in gt["rows"]]
        if any(o is None and r.get("rep") != "None" for o, r in zip(outs, gt["rows"])):
            log(f"skip {tid}: unpicklable outputs")
            continue
        vis, vis_exp, lines = [], [], []
        for a, e in zip(base, outs[: len(base)]):
            line = _fmt_call(fn, a, e)
            if line:
                vis.append(a)
                vis_exp.append(e)
                lines.append(line)
            if len(vis) >= n_visible:
                break
        if not vis:
            log(f"skip {tid}: no short visible test")
            continue
        msg = f"{spec}\n\nVisible tests:\n" + "\n".join(lines)
        tasks.append(PlusTask(name=tid.replace("/", "_"), category=bench, spec=spec, signature=signature,
                              prelude=prelude, atol=float(t.get("atol") or 0.0), visible=vis, hidden=allin,
                              visible_exp=vis_exp, hidden_exp=outs, message=msg,
                              unordered=bool(re.search(r"assert\s+set\(", t["prompt"]))))
    return tasks
