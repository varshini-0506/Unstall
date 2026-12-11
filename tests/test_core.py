import json
import math

from cacc.blocks import Block, blocks_from_content, fingerprints, tool_keys
from cacc.cachesim import PrefixCache
from cacc.horizon import GapModel, HorizonEstimator
from cacc.levers import KeepWarmPolicy, TTLChooser
from cacc.planner import STUB_TOKENS, PlannerConfig, plan_edits
from cacc.predictor import Annotations, ValuePredictor, annotate
from cacc.pricing import ANTHROPIC, OPENAI
from cacc.quality import ErrorBudget, Outcome, compare, holdout_sample_size, in_holdout
from cacc.stabilizer import LayoutStabilizer


# ---------------------------------------------------------------- cache simulator
def test_prefix_cache_hit_extend_and_mid_edit():
    c = PrefixCache(ANTHROPIC)
    a = [("A", 100), ("B", 100), ("C", 100)]
    r1 = c.request(a, 0, "5m")
    assert (r1.hit_tokens, r1.write_tokens) == (0, 300)
    r2 = c.request(a + [("D", 50)], 10, "5m")
    assert (r2.hit_tokens, r2.write_tokens) == (300, 50)
    # edit in the middle: only the cached prefix before it (none stored at B) survives
    r3 = c.request([("A", 100), ("X", 100), ("C", 100), ("D", 50)], 20, "5m")
    assert r3.hit_tokens == 0 and r3.write_tokens == 350
    assert math.isclose(r2.cost, 300 * 0.1 + 50 * 1.25)


def test_prefix_cache_expiry_and_refresh():
    c = PrefixCache(ANTHROPIC)
    s = [("A", 1000)]
    c.request(s, 0, "5m")
    assert c.request(s, 299, "5m").hit_tokens == 1000      # alive, refreshed to 599
    assert c.request(s, 590, "5m").hit_tokens == 1000      # refresh kept it alive
    assert c.request(s, 590 + 301, "5m").hit_tokens == 0    # expired
    c2 = PrefixCache(ANTHROPIC)
    c2.request(s, 0, "1h")
    assert c2.request(s, 3000, "5m").hit_tokens == 1000


def test_falls_back_to_earlier_breakpoint():
    c = PrefixCache(ANTHROPIC)
    c.request([("A", 100)], 0, "5m")
    c.request([("A", 100), ("B", 100)], 1, "5m")
    r = c.request([("A", 100), ("Z", 100)], 2, "5m")
    assert r.hit_tokens == 100 and r.write_tokens == 100


# ---------------------------------------------------------------- blocks / predictor
def test_tool_keys_and_supersession():
    assert tool_keys("Read", {"file_path": "C:\\X\\a.py"}) == ("file:c:/x/a.py", None)
    assert tool_keys("Edit", {"file_path": "c:/x/a.py"}) == (None, "file:c:/x/a.py")
    assert tool_keys("Bash", {"command": "pytest  -q"})[0] == "cmd:pytest -q"
    idx = {}
    msgs = [
        ("assistant", [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "a.py"}}], 1),
        ("user", [{"type": "tool_result", "tool_use_id": "t1", "content": "def alpha_function_one(): pass"}], 1),
        ("assistant", [{"type": "tool_use", "id": "t2", "name": "Bash", "input": {"command": "pytest"}}], 2),
        ("user", [{"type": "tool_result", "tool_use_id": "t2", "content": "FAILED test_alpha_function_one"}], 2),
        ("assistant", [{"type": "tool_use", "id": "t3", "name": "Edit", "input": {"file_path": "a.py"}}], 3),
        ("user", [{"type": "tool_result", "tool_use_id": "t3", "content": "ok"}], 3),
        ("assistant", [{"type": "tool_use", "id": "t4", "name": "Bash", "input": {"command": "pytest"}}], 4),
        ("user", [{"type": "tool_result", "tool_use_id": "t4", "content": "1 passed"}], 4),
    ]
    blocks = []
    for i, (role, content, arrive) in enumerate(msgs):
        blocks += blocks_from_content(role, content, arrive, f"m{i}", idx)
    ann = annotate(blocks)
    assert ann.superseded_at["res:t1"] == 3     # file edited
    assert ann.superseded_at["res:t2"] == 4     # same command re-run
    assert "res:t4" not in ann.superseded_at


def test_reference_detection_and_restatement():
    idx = {}
    log = "ERROR in module zeta_widget_factory: KeyError 'calibration_offset_total' at line 88812"
    blocks = blocks_from_content("user", [{"type": "tool_result", "tool_use_id": "x", "content": log}], 1, "u", idx)
    # model references two distinctive identifiers at request 4 (arrive 5)
    blocks += blocks_from_content("assistant", [{"type": "text", "text":
                                  "The zeta_widget_factory raises on calibration_offset_total."}], 5, "a", idx)
    ann = annotate(blocks)
    assert ann.refs["res:x"] == [4]
    # if the model restated it first, a later mention is attributed to the restatement instead
    blocks2 = blocks_from_content("user", [{"type": "tool_result", "tool_use_id": "y", "content": log}], 1, "u", {})
    blocks2 += blocks_from_content("assistant", [{"type": "text", "text":
                                   "Noted: zeta_widget_factory / calibration_offset_total."}], 2, "a1", {})
    blocks2 += blocks_from_content("assistant", [{"type": "text", "text":
                                   "Fixing zeta_widget_factory calibration_offset_total now."}], 9, "a2", {})
    ann2 = annotate(blocks2)
    assert ann2.refs["res:y"] == [1]


def test_predictor_rules_and_learning():
    b = Block("res:1", "tool_result", 2000, 0, family="shell")
    ann = Annotations()
    p = ValuePredictor()
    early, late = p.p_reuse(b, ann, 1), p.p_reuse(b, ann, 30)
    assert late < early
    ann.superseded_at["res:1"] = 5
    assert p.p_reuse(b, ann, 6) == p.superseded_p
    # learning: a family that is always referenced again gets a high probability
    blocks = [Block(f"res:{i}", "tool_result", 500, 0, family="read") for i in range(20)]
    a2 = Annotations(refs={f"res:{i}": [15] for i in range(20)})
    learned = ValuePredictor.learn([(blocks, a2, 16)])
    assert learned.p_reuse(blocks[0], a2, 5) > 0.6


def test_fingerprints_skip_short_and_common():
    fp = fingerprints("the function returns alpha_beta_gamma and 1234567 and x")
    assert "alpha_beta_gamma" in fp and "1234567" not in fp and "function" not in fp


# ---------------------------------------------------------------- planner
def _prompt(n_blocks=10, size=2000, stale=(2, 3)):
    blocks = []
    for i in range(n_blocks):
        blocks.append(Block(f"res:{i}", "tool_result", size, i, family="shell", tool_use_id=str(i)))
    ann = Annotations(superseded_at={f"res:{i}": 5 for i in stale})
    return blocks, ann


def _plan(blocks, ann, now, hit, n_hat, **kw):
    total = 10_000 + sum(b.tokens for b in blocks)
    return plan_edits(blocks, set(), ann, now, base_tokens=10_000, expected_hit=min(hit, total), n_hat=n_hat,
                      expiry_rate=0.0, price=ANTHROPIC, ttl="5m", predictor=ValuePredictor(), **kw)


def test_planner_free_window_removes_stale():
    blocks, ann = _prompt()
    plan = _plan(blocks, ann, 12, hit=0, n_hat=3)
    assert set(plan.remove) >= {"res:2", "res:3"} and plan.rewrite_delta < 0


def test_planner_waits_when_rewrite_is_expensive_and_horizon_short():
    blocks, ann = _prompt()
    plan = _plan(blocks, ann, 12, hit=10**9, n_hat=3)
    assert plan.remove == []


def test_planner_pays_for_long_horizon_and_respects_position():
    blocks, ann = _prompt()
    plan = _plan(blocks, ann, 12, hit=10**9, n_hat=400)
    assert "res:2" in plan.remove
    # worked example: 20K log followed by 50K -> break-even ~ 57.5K / 2K ~ 29 turns
    big = [Block("res:log", "tool_result", 20_000, 0, family="shell", tool_use_id="log"),
           Block("a:rest", "assistant_text", 50_000, 9)]
    ann2 = Annotations(superseded_at={"res:log": 1})
    cfg = PlannerConfig(protect_recent=0)
    common = dict(base_tokens=30_000, expected_hit=100_000, expiry_rate=0.0, price=ANTHROPIC, ttl="5m",
                  predictor=ValuePredictor(superseded_p=0.0), cfg=cfg)
    assert plan_edits(big, set(), ann2, 10, n_hat=25, **common).remove == []
    assert plan_edits(big, set(), ann2, 10, n_hat=35, **common).remove == ["res:log"]


def test_planner_free_window_only_flag():
    blocks, ann = _prompt()
    cfg = PlannerConfig(free_window_only=True)
    assert _plan(blocks, ann, 12, hit=10**9, n_hat=400, cfg=cfg).remove == []
    assert _plan(blocks, ann, 12, hit=0, n_hat=400, cfg=cfg).remove


def test_planner_caution_blocks_risky_removals():
    blocks, _ = _prompt(stale=())
    ann = Annotations()
    loose = _plan(blocks, ann, 12, hit=0, n_hat=50)
    tight = _plan(blocks, ann, 12, hit=0, n_hat=50, cfg=PlannerConfig(caution=50.0))
    assert len(tight.remove) < len(loose.remove)


# ---------------------------------------------------------------- levers
def test_keep_warm_threshold():
    returns_soon = GapModel([30.0] * 50 + [500.0] * 50)    # half the gaps are 5-10 minutes
    kw = KeepWarmPolicy(ANTHROPIC, returns_soon)
    assert kw.should_ping(100_000, elapsed=280, ttl_s=300, write_mult=1.25)
    never = GapModel([30.0] * 99 + [100_000.0])
    assert not KeepWarmPolicy(ANTHROPIC, never).should_ping(100_000, elapsed=280, ttl_s=300, write_mult=1.25)
    times = kw.ping_times(100_000, 300, 1.25, gap_actual=500)
    assert times == [280.0]


def test_ttl_chooser():
    short = GapModel([10.0] * 100)
    mid = GapModel([10.0] * 50 + [1200.0] * 50)
    assert TTLChooser(ANTHROPIC, short).choose(2000, 100_000) == "5m"
    assert TTLChooser(ANTHROPIC, mid).choose(2000, 100_000) == "1h"
    assert TTLChooser(OPENAI, mid).choose(2000, 100_000) == "5m"


def test_horizon_estimator():
    h = HorizonEstimator([10, 20, 40, 80, 160])
    assert h.expected_remaining(0) > 0
    assert h.expected_remaining(100) >= 3
    assert HorizonEstimator().expected_remaining(40) == 20


# ---------------------------------------------------------------- quality guard
def test_holdout_share_and_determinism():
    keys = [f"s{i}" for i in range(4000)]
    share = sum(in_holdout(k, 0.1) for k in keys) / len(keys)
    assert 0.08 < share < 0.12
    assert in_holdout("abc", 0.1) == in_holdout("abc", 0.1)


def test_compare_and_budget():
    outs = [Outcome(f"t{i}", False, True, 70.0) for i in range(60)] + \
           [Outcome(f"h{i}", True, True, 100.0) for i in range(60)]
    res = compare(outs, n_boot=300)
    assert res["verdict"] == "cheaper, quality held" and res["cps_ratio_ci95"][1] < 1
    worse = [Outcome(f"t{i}", False, i % 2 == 0, 70.0) for i in range(60)] + \
            [Outcome(f"h{i}", True, True, 100.0) for i in range(60)]
    assert compare(worse, n_boot=300)["verdict"] == "not proven"
    b = ErrorBudget()
    for _ in range(10):
        b.record_removal(True)
    assert b.caution > 2
    assert holdout_sample_size(0.6, 0.02) > 5000


# ---------------------------------------------------------------- stabilizer
def test_stabilizer_detects_and_canonicalizes():
    st = LayoutStabilizer(canonicalize=True)
    b1 = {"system": [{"type": "text", "text": "Today is 2026-12-09T10:00:00Z. Be nice."}],
          "tools": [{"name": "b"}, {"name": "a"}]}
    b2 = {"system": [{"type": "text", "text": "Today is 2026-12-09T10:05:00Z. Be nice."}],
          "tools": [{"name": "a"}, {"name": "b"}]}
    st.observe("s", b1)
    f = st.observe("s", b2)
    assert any(x.where == "system" for x in f) and any(x.where == "top" for x in f)
    c1, c2 = st.apply(b1), st.apply(b2)
    assert c1["tools"] == c2["tools"]
    assert c1["system"][0] == c2["system"][0]          # stable top now identical
    assert "2026-12-09T10:05:00Z" in json.dumps(c2["system"][-1])
