"""LiveCodeBench tasks for the testbed: harder, multi-turn coding where agents get stuck.

LiveCodeBench (https://livecodebench.github.io) collects contest problems with release dates, so a
model can be tested only on problems published after its training data. Two problem styles:

  stdin       AtCoder / Codeforces: a program reads stdin and prints the answer
  functional  LeetCode: a `class Solution` method called with JSON arguments

The agent sees the problem and its public examples (its test tool runs those). Ground truth is the
public plus all private tests, as LiveCodeBench grades. Data: the `test*.jsonl` release files of the
Hugging Face dataset `livecodebench/code_generation_lite`, downloaded once and cached.
"""
from __future__ import annotations

import base64
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import threading
import urllib.request
import zlib
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation

URL = "https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/main/{}"
CACHE = os.environ.get("LCB_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "unstall-lcb"))

SYSTEM_STDIN = ("You are a careful competitive programmer. Solve the problem in Python 3. Reply with exactly one "
                "```python code block containing a complete program that reads from standard input and writes "
                "the answer to standard output. After each reply your program is run on the example tests and "
                "you see the results. Fix the program until all tests pass. Do not explain the code.")
SYSTEM_FUNC = ("You are a careful competitive programmer. Solve the problem in Python 3. Reply with exactly one "
               "```python code block containing the complete `class Solution` with the requested method; put "
               "imports at the top of the block. After each reply your code is run on the example tests and you "
               "see the results. Fix the code until all tests pass. Do not explain the code.")

# The pod is disposable, but block what could harm a laptop or the network in a local rehearsal.
_BLOCK = re.compile(r"\b(subprocess|socket|shutil|ctypes|multiprocessing|urllib|requests|http\.client)\b"
                    r"|\bos\.(system|remove|unlink|rmdir|removedirs|kill|fork|exec\w*|spawn\w*|popen)\b")

_PREAMBLE = ("from typing import *\nfrom collections import *\nfrom functools import *\nfrom itertools import *\n"
             "from heapq import *\nfrom bisect import *\nimport math, string, re, random, heapq, bisect, itertools, "
             "functools, collections\n")

# Test runs are CPU-bound and an agent run has many sessions in flight: cap parallel test processes
# at the core count, so contention cannot turn a correct solution into a timeout.
_CPU = threading.BoundedSemaphore(max(1, int(os.environ.get("LCB_TEST_PROCS", os.cpu_count() or 2))))


@dataclass
class LCBTask:
    name: str
    category: str              # lcb-easy / lcb-medium / lcb-hard
    platform: str
    kind: str                  # stdin | functional
    spec: str
    func: str = ""
    public: list = field(default_factory=list)      # [(input, output)]
    private: list = field(default_factory=list)
    message: str = ""
    system: str = ""
    time_limit: float = 6.0     # seconds per test, as LiveCodeBench

    signature = ""              # harness compatibility

    def cases(self, which: str):
        return self.public if which == "visible" else self.public + self.private

    def run_tests(self, code: str, which: str) -> tuple[int, int, list[str]]:
        cases = self.cases(which)
        if not code.strip():
            return 0, len(cases), ["ERROR: no ```python code block found in the reply"]
        if _BLOCK.search(code):
            return 0, len(cases), ["ERROR: forbidden call (process, file system or network access is not allowed)"]
        with _CPU:
            res = _run(self.kind, code, self.func, cases, self.time_limit)
        if "load_error" in res:
            return 0, len(cases), [f"ERROR: {res['load_error']}"]
        rows = res["rows"]
        lines, passed = [], 0
        for i, ((inp, exp), r) in enumerate(zip(cases, rows + [None] * (len(cases) - len(rows)))):
            if r is None:
                r = {"ok": False, "got": f"timed out (limit {self.time_limit:g}s per test)"}
            if r["ok"]:
                passed += 1
            elif len(lines) < 3:
                lines.append(f"FAILED test {i + 1}:\n  input: {_short(inp)}\n  expected: {_short(exp)}\n  got: {r['got']}")
        return passed, len(cases) - passed, lines


def _short(s: str, n: int = 300) -> str:
    s = s.strip()
    return repr(s if len(s) <= n else s[:n] + " ...")


# ---------------------------------------------------------------- child process

_CHILD = r'''
import io, json, os, pickle, sys, time, traceback
from decimal import Decimal, InvalidOperation
job = pickle.load(open(sys.argv[1], "rb"))
out_path = sys.argv[2]
sys.setrecursionlimit(1 << 20)

def tok_equal(got, exp):
    a, b = got.split(), exp.split()
    if a == b:
        return True
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x == y:
            continue
        try:
            if Decimal(x) != Decimal(y):
                return False
        except InvalidOperation:
            return False
    return True

def same(a, b):
    if isinstance(a, tuple):
        a = list(a)
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(a - b) <= 1e-6 * max(1.0, abs(b))
        except TypeError:
            return False
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b

rows = []
def flush():
    pickle.dump({"rows": rows}, _real_open(out_path + ".tmp", "wb"))
    os.replace(out_path + ".tmp", out_path)

PRE_LINES = job["preamble"].count("\n") if job["kind"] == "functional" else 0

def err_line():
    et, ev, tb = sys.exc_info()
    line = None
    if isinstance(ev, SyntaxError) and ev.filename == "<solution>":
        line = ev.lineno
    else:
        for fr in traceback.extract_tb(tb):
            if fr.filename == "<solution>":
                line = fr.lineno
    msg = traceback.format_exception_only(et, ev)[-1].strip()
    where = " (line %d)" % (line - PRE_LINES) if line else ""
    return ("raised " + msg)[:200] + where

_real_open = open
CUR = {"data": b""}
def _open(file, mode="r", *a, **k):
    if file == 0 or file == sys.stdin:
        return io.BytesIO(CUR["data"]) if "b" in mode else io.TextIOWrapper(io.BytesIO(CUR["data"]))
    return _real_open(file, mode, *a, **k)
import builtins
builtins.open = _open

if job["kind"] == "functional":
    ns = {}
    try:
        exec(compile(job["preamble"] + job["code"], "<solution>", "exec"), ns)
        sol = ns["Solution"]()
        fn = getattr(sol, job["func"])
    except BaseException:
        pickle.dump({"load_error": err_line()}, _real_open(out_path, "wb"))
        sys.exit(0)
    for inp, exp in job["cases"]:
        try:
            args = [json.loads(x) for x in inp.split("\n") if x.strip()]
            t0 = time.time()
            got = fn(*args)
            if time.time() - t0 > job["limit"]:
                rows.append({"ok": False, "got": "too slow (%.1fs, limit %gs)" % (time.time() - t0, job["limit"])})
            else:
                ok = same(got, json.loads(exp))
                rows.append({"ok": ok, "got": repr(json.dumps(got) if not isinstance(got, str) else got)[:200]})
        except BaseException:
            rows.append({"ok": False, "got": err_line()})
        flush()
else:
    try:
        compiled = compile(job["code"], "<solution>", "exec")
    except BaseException:
        pickle.dump({"load_error": err_line()}, _real_open(out_path, "wb"))
        sys.exit(0)
    real_stdout = sys.stdout
    for i, (inp, exp) in enumerate(job["cases"]):
        CUR["data"] = inp.encode()            # open(0) returns the test input (builtins.open is wrapped)
        try:                                  # os.read(0, n) as well, where the OS allows it
            path = os.path.join(os.path.dirname(out_path), "in%d.txt" % i)
            with _real_open(path, "wb") as f:
                f.write(CUR["data"])
            fd = os.open(path, os.O_RDONLY)
            os.dup2(fd, 0)
            os.close(fd)
        except OSError:
            pass
        sys.stdin = io.TextIOWrapper(io.BytesIO(CUR["data"]))
        buf = io.StringIO()
        sys.stdout = buf
        t0 = time.time()
        try:
            exec(compiled, {"__name__": "__main__", "__builtins__": __builtins__})
            got_err = None
        except SystemExit:
            got_err = None
        except BaseException:
            got_err = err_line()
        sys.stdout = real_stdout
        got = buf.getvalue()
        if not got_err and time.time() - t0 > job["limit"]:
            got_err = "too slow (%.1fs, limit %gs)" % (time.time() - t0, job["limit"])
        if got_err:
            rows.append({"ok": False, "got": got_err})
        else:
            ok = tok_equal(got, exp)
            rows.append({"ok": ok, "got": repr(got.strip()[:300])})
        flush()
if not rows:
    flush()
'''


def _run(kind: str, code: str, func: str, cases: list, limit: float) -> dict:
    """{'rows': [...]} (tests after a timeout are missing) or {'load_error': str}."""
    with tempfile.TemporaryDirectory() as d:
        job, out, child = (os.path.join(d, n) for n in ("job.pkl", "out.pkl", "child.py"))
        with open(child, "w", encoding="utf-8") as f:
            f.write(_CHILD)
        with open(job, "wb") as f:
            pickle.dump({"kind": kind, "code": code, "func": func, "cases": cases, "preamble": _PREAMBLE,
                         "limit": limit}, f)
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("PYTHON")}
        env["PYTHONHASHSEED"] = "0"
        flags = ["-s", "-P"] if sys.version_info >= (3, 11) else ["-s"]
        budget = min(limit * len(cases) + 2, 120)
        try:
            subprocess.run([sys.executable, *flags, child, job, out], capture_output=True, timeout=budget, cwd=d,
                           env=env, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            pass
        if not os.path.exists(out):
            return {"rows": []}
        try:
            with open(out, "rb") as f:
                return pickle.load(f)
        except Exception:  # noqa: BLE001
            return {"rows": []}


# ---------------------------------------------------------------- loading

def _download(fname: str, log=print) -> str:
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, fname)
    if not os.path.exists(path):
        log(f"downloading LiveCodeBench {fname} ...")
        tmp = path + ".part"
        urllib.request.urlretrieve(URL.format(fname), tmp)
        os.replace(tmp, path)
    return path


def _private(raw: str) -> list:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8")))))


def load(files=("test6.jsonl",), since: str = "2025-01-01", difficulties=("easy", "medium"),
         limit: int = 0, path: str | None = None, log=print) -> list[LCBTask]:
    """Problems released on or after `since`, of the given difficulties, oldest first."""
    rows = []
    for fname in files:
        p = path or _download(fname, log)
        with open(p, encoding="utf-8") as f:
            rows += [json.loads(line) for line in f if line.strip()]
    rows = [r for r in rows if r["contest_date"] >= since and r["difficulty"] in difficulties]
    rows.sort(key=lambda r: (r["contest_date"], r["question_id"]))
    tasks = []
    for r in rows:
        if limit and len(tasks) >= limit:
            break
        pub = json.loads(r["public_test_cases"])
        priv = _private(r["private_test_cases"])
        kind = pub[0]["testtype"] if pub else "stdin"
        meta = json.loads(r["metadata"] or "{}")
        func = meta.get("func_name", "")
        if kind == "functional" and not func:
            log(f"skip {r['question_id']}: no func_name")
            continue
        public = [(t["input"], t["output"]) for t in pub]
        private = [(t["input"], t["output"]) for t in priv]
        spec = f"# {r['question_title']}\n\n{r['question_content'].strip()}"
        if kind == "functional":
            spec += "\n\nComplete this starter code:\n```python\n" + r["starter_code"].rstrip() + "\n```"
            system = SYSTEM_FUNC
        else:
            spec += "\n\nRead the input from standard input and print the answer."
            system = SYSTEM_STDIN
        tasks.append(LCBTask(name=f"lcb_{r['platform']}_{r['question_id']}", category=f"lcb-{r['difficulty']}",
                             platform=r["platform"], kind=kind, spec=spec, func=func, public=public,
                             private=private, message=spec, system=system))
    return tasks
