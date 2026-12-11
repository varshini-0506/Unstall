"""Torch-free pieces of the agent testbed: prompt, code extraction, test tool, feedback.

Shared by the in-process GPU runner (agentbench/runner.py) and the HTTP agent client used for the
end-to-end gateway test (e2e/agent_client.py).
"""
from __future__ import annotations

import re

from agentbench.sandbox import execute, forbidden

SYSTEM = ("You are a careful Python coding agent. Write the requested function. Reply with exactly one "
          "```python code block containing the complete function; put any imports inside the function. "
          "After each reply your code is run against tests and you see the results. Fix the code until "
          "all tests pass. Do not explain the code.")


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if blocks:
        return blocks[-1]
    return text if "def " in text else ""


def _fn(task) -> str:
    return task.signature.split("(")[0].replace("def ", "").strip()


def run_tests(task, code: str, which: str) -> tuple[int, int, list[str]]:
    """Returns (passed, failed, failure lines)."""
    if hasattr(task, "run_tests"):          # task types with their own runner (LiveCodeBench)
        return task.run_tests(code, which)
    cases = task.cases(which)
    if not code.strip():
        return 0, len(cases), ["ERROR: no ```python code block found in the reply"]
    if forbidden(code):
        return 0, len(cases), ["ERROR: forbidden call (process, file or network access is not allowed)"]
    timeout = 10 if which == "visible" else 60
    out = execute(code, _fn(task), [a for a, _ in cases], [e for _, e in cases],
                  getattr(task, "prelude", ""), getattr(task, "atol", 0.0), timeout=timeout,
                  unordered=getattr(task, "unordered", False))
    if out.get("timeout"):
        return 0, len(cases), [f"ERROR: timed out after {timeout}s (infinite loop?)"]
    if "load_error" in out:
        return 0, len(cases), [f"ERROR: {out['load_error']}"]
    lines, passed = [], 0
    for (args, exp), r in zip(cases, out["rows"]):
        if r["ok"]:
            passed += 1
        elif len(lines) < 5:
            call = f"{_fn(task)}({', '.join(repr(a) for a in args)})"
            if len(call) > 200:
                call = call[:200] + "...)"
            lines.append(f"FAILED {call}: expected {repr(exp)[:120]}, got {r['got']}")
    return passed, len(cases) - passed, lines


def feedback_text(passed: int, failed: int, lines: list[str]) -> str:
    head = f"Test results: {passed} passed" + (f", {failed} failed" if failed else "") + " in 0.01s"
    return "\n".join([head] + lines)


def task_message(task) -> str:
    if getattr(task, "message", ""):
        return task.message
    fn = task.signature.split("(")[0].replace("def ", "").strip()
    tests = "\n".join(f"assert {fn}({', '.join(repr(a) for a in args)}) == {exp!r}" for args, exp in task.cases("visible"))
    return f"{task.spec}\n\nSignature:\n{task.signature}\n\nVisible tests:\n{tests}"
