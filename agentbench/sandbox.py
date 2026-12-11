"""Run model-written code against inputs in a separate, isolated Python process.

Inputs and outputs travel as pickle files (argv is too small for real benchmark inputs and JSON
cannot carry tuples / sets). Comparison happens inside the child with an absolute tolerance for
floats, as EvalPlus does.

Safety: code runs in an isolated interpreter (-s -P, PYTHON* variables removed) in a temp dir with a timeout. Process / file-system / network
modules are always refused. `CACC_SANDBOX=lenient` (used on the disposable RunPod pod) additionally
allows sys / eval / exec / open, which some benchmark solutions need. PYTHONHASHSEED is fixed so
set and dict ordering is the same in the reference run and the candidate run.
"""
from __future__ import annotations

import os
import pickle
import re
import subprocess
import sys
import tempfile

_ALWAYS = r"import\s+(os|subprocess|shutil|socket|pathlib|ctypes|multiprocessing|signal)\b|" \
          r"from\s+(os|subprocess|shutil|socket|pathlib|ctypes|multiprocessing|signal)\b|__import__"
_STRICT = r"|\bimport\s+sys\b|\bfrom\s+sys\b|\bopen\(|\beval\(|\bexec\(|\bcompile\("


def forbidden(code: str) -> bool:
    pat = _ALWAYS if os.environ.get("CACC_SANDBOX") == "lenient" else _ALWAYS + _STRICT
    return re.search(pat, code) is not None


_CHILD = r'''
import math, pickle, sys
job = pickle.load(open(sys.argv[1], "rb"))
out_path = sys.argv[2]
def same(a, b, atol):
    if job.get("unordered") and isinstance(a, (list, tuple, set, frozenset)) and isinstance(b, (list, tuple, set, frozenset)):
        return sorted(map(repr, a)) == sorted(map(repr, b))
    if isinstance(a, float) or isinstance(b, float):
        try:
            return math.isclose(a, b, rel_tol=1e-9, abs_tol=max(atol, 1e-9)) or a == b
        except TypeError:
            return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y, atol) for x, y in zip(a, b))
    return a == b
ns = {}
res = {}
try:
    if job["prelude"]:
        exec(job["prelude"], ns)
    exec(job["code"], ns)
    fn = ns[job["fn"]]
except BaseException as e:
    res = {"load_error": type(e).__name__ + ": " + str(e)[:200]}
else:
    rows = []
    for i, args in enumerate(job["inputs"]):
        try:
            got = fn(*[__import__("copy").deepcopy(a) for a in args])
            if isinstance(got, tuple):
                got = list(got)
            if job["expected"] is None:
                rows.append({"raw": got, "rep": repr(got)[:200]})
            else:
                exp = job["expected"][i]
                if isinstance(exp, tuple):
                    exp = list(exp)
                rows.append({"ok": same(got, exp, job["atol"]), "got": repr(got)[:120]})
        except BaseException as e:
            rows.append({"ok": False, "got": "raised " + type(e).__name__ + ": " + str(e)[:100],
                         "rep": "raised " + type(e).__name__, "raw": None, "raised": True})
    res = {"rows": rows}
try:
    pickle.dump(res, open(out_path, "wb"))
except Exception:
    for r in res.get("rows", []):
        r["raw"] = None
    pickle.dump(res, open(out_path, "wb"))
'''


def execute(code: str, fn: str, inputs: list, expected: list | None = None, prelude: str = "",
            atol: float = 0.0, timeout: float = 10.0, unordered: bool = False) -> dict:
    """{'rows': [...]} or {'load_error': str} or {'timeout': True}."""
    with tempfile.TemporaryDirectory() as d:
        job, out, child = (os.path.join(d, n) for n in ("job.pkl", "out.pkl", "child.py"))
        with open(child, "w", encoding="utf-8") as f:
            f.write(_CHILD)
        with open(job, "wb") as f:
            pickle.dump({"code": code, "fn": fn, "inputs": [tuple(a) for a in inputs], "expected": expected,
                         "prelude": prelude, "atol": atol, "unordered": unordered}, f)
        try:
            # isolated like `python -I` (no user site, no script-dir imports, no PYTHON* settings), but with a
            # fixed hash seed, which -I would ignore: same set / dict order in every process
            env = {k: v for k, v in os.environ.items() if not k.upper().startswith("PYTHON")}
            env["PYTHONHASHSEED"] = "0"
            flags = ["-s", "-P"] if sys.version_info >= (3, 11) else ["-s"]
            subprocess.run([sys.executable, *flags, child, job, out], capture_output=True, timeout=timeout, cwd=d,
                           env=env)
        except subprocess.TimeoutExpired:
            return {"timeout": True}
        if not os.path.exists(out):
            return {"load_error": "process exited without a result"}
        try:
            with open(out, "rb") as f:
                return pickle.load(f)
        except Exception as e:  # noqa: BLE001
            return {"load_error": f"unreadable result {type(e).__name__}"}
