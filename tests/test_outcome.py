from cacc.bandit import GuardedBandit
from cacc.condenser import Attempt, digest
from cacc.outcome import Event, classify_result, detect_loop, failure_signature, label_session, split_requests


def _run(cmd, out, is_error=None):
    return [Event("tool_call", tool="Bash", args={"command": cmd}), Event("tool_result", out, is_error=is_error)]


def test_classify_pytest_and_exit_codes():
    assert classify_result("pytest -q", "3 passed in 0.1s", False) == "pass"
    assert classify_result("pytest -q", "1 failed, 2 passed in 0.1s", False) == "fail"
    assert classify_result("ls", "a.py\nb.py", False) is None
    assert classify_result("npm test", "Error: boom", True) == "fail"
    assert classify_result("python x.py", "Traceback (most recent call last):\n  ...\nValueError: x", None) == "fail"


def test_label_last_check_wins_and_user_overrides():
    ev = [Event("user", "fix the bug")] + _run("pytest", "1 failed in 0.1s") + _run("pytest", "4 passed in 0.1s")
    assert label_session(ev).outcome == "success"
    ev2 = ev + [Event("user", "it still fails on my machine, doesn't work")]
    lab = label_session(ev2)
    assert lab.outcome == "failure" and lab.confidence >= 0.7
    assert label_session([Event("user", "explain this")] + _run("cat a.py", "x = 1")).outcome == "unknown"


def test_edit_after_green_lowers_confidence():
    ev = _run("pytest", "2 passed in 0.1s") + [Event("tool_call", tool="Edit", args={"file_path": "a.py"})]
    assert label_session(ev).confidence < label_session(_run("pytest", "2 passed in 0.1s")).confidence


def test_loop_detection_same_failure():
    ev = []
    for i in range(3):
        ev += _run(f"pytest -k t{i}", f"FAILED test_a.py::t - AssertionError: expected {i} got {i + 1}\n1 failed in 0.1s")
    st = detect_loop(ev)
    assert st.in_loop and st.kind == "same_failure" and st.length == 3
    ev += _run("pytest", "3 passed in 0.1s")
    assert not detect_loop(ev).in_loop


def test_failure_signature_masks_numbers():
    assert failure_signature("FAILED f(3): expected 6, got 5") == failure_signature("FAILED f(4): expected 8, got 7")


def test_digest_flags_repeats_and_is_short():
    a = [Attempt("def f(x):\n    return x+1", "Test results: 0 passed, 1 failed\nFAILED f(2): expected 4, got 3"),
         Attempt("def f(x):\n    return x+2", "Test results: 0 passed, 1 failed\nFAILED f(3): expected 6, got 5")]
    d = digest(a)
    assert "Attempt 2" in d and "same failure as attempt 1" in d and "different approach" in d
    assert len(d) < 600


def test_split_requests_keeps_next_user_verdict():
    ev = [Event("user", "a")] + _run("pytest", "1 passed in 0s") + [Event("user", "thanks")] + _run("ls", "x")
    segs = split_requests(ev)
    assert len(segs) == 2 and segs[0][-1].text == "thanks"
    assert label_session(segs[0]).outcome == "success"


def test_bandit_disables_harmful_arm_and_prefers_cheap_equal_arm():
    import random
    rng = random.Random(1)
    b = GuardedBandit(["base", "bad", "cheap"], "base", seed=3)
    truth = {"base": (0.7, 10.0), "bad": (0.3, 5.0), "cheap": (0.7, 6.0)}
    picks = {"base": 0, "bad": 0, "cheap": 0}
    for _ in range(3000):
        arm, _h = b.choose("s")
        p, c = truth[arm]
        b.update("s", arm, rng.random() < p, c)
        picks[arm] += 1
    assert b.stats["s"]["bad"].disabled or picks["bad"] < 0.02 * 3000
    assert picks["cheap"] > picks["base"] > 0


def test_guard_disables_arm_that_looks_cheap_but_fails():
    import random
    rng = random.Random(2)
    b = GuardedBandit(["base", "bad"], "base", seed=5, holdout_share=0.5)
    for _ in range(600):
        arm, _h = b.choose("s")
        p, c = {"base": (0.8, 10.0), "bad": (0.5, 1.0)}[arm]   # 10x cheaper, so Thompson keeps trying it
        b.update("s", arm, rng.random() < p, c)
    assert b.stats["s"]["bad"].disabled and b.events
