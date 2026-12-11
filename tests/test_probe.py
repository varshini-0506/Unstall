from cacc.bandit import GuardedBandit
from cacc.probe import ProbeResult, compare, label_v2, logistic_fit, logistic_predict, probe_inputs


def test_probe_inputs_cover_edge_cases_and_skip_visible():
    ins = probe_inputs([("aaab",), ("abc",)])
    assert ("",) in ins and ("a",) in ins and ("aaab",) not in ins
    ins2 = probe_inputs([([1, 2, 3], 2)])
    assert ([], 2) in ins2 and ([1, 2, 3], 0) in ins2 and ([1, 2, 3], -1) in ins2


def test_compare_counts_crashes_and_agreement():
    pr = compare(["1", "raised ValueError", "x", "raised KeyError"], ["1", "2", "y", "raised IndexError"])
    assert pr.n == 4 and pr.agree == 0.5 and pr.final_crash == 0.25 and pr.witness_crash == 0.0


def test_label_v2_rules():
    assert label_v2(False, None).outcome == "failure"
    assert label_v2(True, ProbeResult(10, 1.0, 0, 0)).outcome == "success"
    assert label_v2(True, ProbeResult(10, 0.7, 0, 0)).outcome == "unknown"
    assert label_v2(True, ProbeResult(10, 0.3, 0, 0)).outcome == "failure"
    assert label_v2(True, ProbeResult(10, 0.8, 0.2, 0.0)).outcome == "failure"


def test_logistic_learns_separable_signal():
    X = [[0.0], [0.1], [0.2], [0.8], [0.9], [1.0]]
    y = [0, 0, 0, 1, 1, 1]
    w = logistic_fit(X, y, l2=0.0, iters=2000, lr=1.0)
    assert logistic_predict(w, [0.95]) > 0.7 and logistic_predict(w, [0.05]) < 0.3


def test_bandit_prior_and_abstain():
    b = GuardedBandit(["a", "b"], "a", seed=0)
    b.set_prior("s", "b", 8, 2, 1.0, weight=1.0)
    assert b.stats["s"]["b"].s == 9 and b.stats["s"]["b"].n == 10
    b.update("s", "b", None, 2.0)
    assert b.stats["s"]["b"].s == 9 and b.stats["s"]["b"].f == 3 and b.stats["s"]["b"].n == 11
