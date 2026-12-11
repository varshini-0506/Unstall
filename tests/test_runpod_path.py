"""CPU-only checks of the RunPod code path: EvalPlus task building and one agent session with a stub model."""
import pytest

pytest.importorskip("torch", reason="research harness test; needs torch")

import agentbench.evalplus_tasks as ept  # noqa: E402
from agentbench import runner  # noqa: E402


FAKE_HE = {
    "HumanEval/0": {
        "task_id": "HumanEval/0", "entry_point": "add_floats",
        "prompt": 'from typing import List\n\n\ndef add_floats(xs: List[float]) -> float:\n    """Sum of xs."""\n',
        "canonical_solution": "    return sum(xs)\n",
        "base_input": [[[1.0, 2.0]], [[0.1, 0.2]], [[]], [[5.5]]],
        "plus_input": [[[1e-9, 1.0]], [[-1.0, 1.0]]], "atol": 1e-6,
    }
}


def test_load_builds_visible_and_hidden(monkeypatch):
    monkeypatch.setattr(ept, "_load_raw", lambda bench: FAKE_HE)
    tasks = ept.load("humanevalplus", n_visible=3, plus_cap=10)
    t = tasks[0]
    assert t.name == "HumanEval_0" and len(t.visible) == 3 and len(t.hidden) == 6
    assert "Visible tests:" in t.message and "def add_floats" in t.message
    assert abs(t.cases("visible")[1][1] - 0.3) < 1e-9


class StubEngine:
    """Returns a wrong answer first, then a right one: exercises fork, policies and the probe."""
    def __init__(self):
        self.calls = 0

    def reset(self):
        pass

    def generate(self, messages, seed, max_new=400, temperature=0.7, top_p=0.95):
        self.calls += 1
        good = len(messages) > 3 or (len(messages) == 2 and seed % 1000 >= 2)
        body = "return sum(xs)" if good else "return 0.0"
        st = {"prefill_tokens": 10, "decode_tokens": 5, "prefill_s": 0.01, "decode_s": 0.02,
              "mean_lp": -0.1, "p10_lp": -0.5}
        return f"```python\ndef add_floats(xs):\n    {body}\n```", st


def test_run_task_on_plus_task(monkeypatch):
    monkeypatch.setattr(ept, "_load_raw", lambda bench: FAKE_HE)
    t = ept.load("humanevalplus")[0]
    rows = runner.run_task(StubEngine(), t, seed=0)
    arms = {r["arm"]: r for r in rows}
    assert set(arms) == {"keep", "drop", "digest", "restart", "early_stop"}
    assert arms["keep"]["hidden_pass"] and arms["keep"]["turns"] == 2
    assert "probe_agree" in arms["keep"]
