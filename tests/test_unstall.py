"""unstall unit + integration tests (CPU only; the engine is an httpx mock)."""
import asyncio
import json

import httpx
import pytest

from unstall.config import Config
from unstall.gateway import Gateway
from unstall.messages import parse
from unstall.policies import SessionState, decide, parse_policy
from unstall.store import Store

SYS = {"role": "system", "content": "You are a coding agent."}
TASK = {"role": "user", "content": "Write add(a, b)."}
FAIL = "Test results: 1 passed, 2 failed in 0.01s\nFAILED add(1, 2): expected 3, got -1"
PASS = "Test results: 3 passed in 0.01s"


def history(n_fail: int, last_pass: bool = False) -> list[dict]:
    m = [SYS, TASK]
    for i in range(n_fail):
        m += [{"role": "assistant", "content": f"```python\ndef add(a, b):\n    return a - b  # v{i}\n```"},
              {"role": "user", "content": FAIL}]
    if last_pass:
        m += [{"role": "assistant", "content": "```python\ndef add(a, b):\n    return a + b\n```"},
              {"role": "user", "content": PASS}]
    return m


def tool_history(n_fail: int) -> list[dict]:
    m = [SYS, TASK]
    for i in range(n_fail):
        m += [{"role": "assistant", "content": None, "tool_calls": [
                  {"id": f"e{i}", "type": "function", "function": {"name": "edit", "arguments": json.dumps({"path": "a.py"})}}]},
              {"role": "tool", "tool_call_id": f"e{i}", "content": "ok"},
              {"role": "assistant", "content": None, "tool_calls": [
                  {"id": f"t{i}", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": "pytest -q"})}}]},
              {"role": "tool", "tool_call_id": f"t{i}", "content": "FAILED test_a.py::test_add - assert -1 == 3\n1 failed in 0.1s"}]
    return m


def cfg(**kw) -> Config:
    c = Config(store_path=":memory:", **kw)
    c.validate()
    return c


def chooser(policy):
    return lambda: (policy, False, True)


# ------------------------------------------------------------------ parsing

def test_parse_feedback_and_tool_checks():
    p = parse(history(3))
    assert p.anchor_end == 2 and len(p.turns) == 3 and p.trailing_failures() == 3
    assert [c.verdict for c in parse(history(2, last_pass=True)).checks] == ["fail", "fail", "pass"]
    assert parse(history(2, last_pass=True)).trailing_failures() == 0
    t = parse(tool_history(2))
    assert t.trailing_failures() == 2 and len(t.attempts()) == 2
    for s, e, _ in t.attempts():                  # attempts start at assistant messages
        assert tool_history(2)[s]["role"] == "assistant"


def test_policy_spec():
    assert parse_policy("restart@4").budget == 4
    with pytest.raises(ValueError):
        parse_policy("explode")


# ------------------------------------------------------------------ policies

def test_keep_until_fork_then_drop():
    c, st = cfg(), SessionState("s")
    d = decide(c, st, history(1), False, chooser("drop"))
    assert d.policy is None and d.messages == history(1)
    d = decide(c, st, history(3), False, chooser("drop"))
    assert st.policy == "drop" and d.messages == [SYS, TASK] + history(3)[-2:]


def test_digest_inserts_summary():
    c, st = cfg(), SessionState("s")
    d = decide(c, st, history(3), False, chooser("digest"))
    assert d.messages[:2] == [SYS, TASK] and "earlier failed attempt" in d.messages[2]["content"]
    assert d.messages[-2:] == history(3)[-2:]


def test_restart_cut_is_reapplied_and_keeps_anchor():
    c, st = cfg(), SessionState("s")
    h2 = history(2)
    d = decide(c, st, h2, False, chooser("restart"))
    assert d.messages == [SYS, TASK] and st.n_restarts == 1 and d.overrides["temperature"] == 1.0
    # client resends its full history + the new reply + new feedback
    nxt = h2 + [{"role": "assistant", "content": "```python\ndef add(a,b):\n    return a+b+1\n```"},
                {"role": "user", "content": FAIL}]
    d = decide(c, st, nxt, False, chooser("restart"))
    assert st.n_restarts == 2 and d.messages == [SYS, TASK]          # restart_every_failures = 1
    ok = nxt + [{"role": "assistant", "content": "x"}]
    d = decide(c, st, ok, False, chooser("restart"))
    assert d.messages == [SYS, TASK, ok[-1]]


def test_restart_note_with_tools_and_history_rewrite_resets_cut():
    c, st = cfg(), SessionState("s")
    d = decide(c, st, tool_history(2), True, chooser("restart"))
    assert d.messages[:2] == [SYS, TASK] and "serving layer" in d.messages[2]["content"]
    other = [SYS, TASK, {"role": "assistant", "content": "compacted"}]
    d = decide(c, st, other, True, chooser("restart"))
    assert st.cut_end == 0 and d.messages == other


def test_budget_stops():
    c, st = cfg(), SessionState("s")
    d = decide(c, st, history(2), False, chooser("restart@3"))
    assert d.action == "forward"
    nxt = history(2) + [{"role": "assistant", "content": "y"}, {"role": "user", "content": FAIL}]
    d = decide(c, st, nxt, False, chooser("restart@3"))
    assert d.action == "stop" and "stopping" in d.stop_text


def test_shadow_changes_nothing():
    c, st = cfg(mode="shadow"), SessionState("s")
    d = decide(c, st, history(3), False, chooser("restart"), shadow=True)
    assert d.messages == history(3) and st.policy is None and st.shadow_policy == "restart"


def test_config_env_overrides():
    c = Config.load(env={"UNSTALL_MODE": "shadow", "UNSTALL_POLICIES": "drop,restart",
                         "UNSTALL_FORK_AFTER_FAILURES": "3", "UNSTALL_ALLOW_FORCE_POLICY": "true",
                         "UNSTALL_UPSTREAM_URL": "http://x:8000/v1/"})
    assert c.mode == "shadow" and c.policies[0] == "keep" and c.fork_after_failures == 3
    assert c.allow_force_policy and c.upstream_url == "http://x:8000"


# ------------------------------------------------------------------ HTTP layer with a mock engine

class Engine:
    def __init__(self):
        self.seen = []

    def __call__(self, req: httpx.Request):
        if req.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "m"}]})
        body = json.loads(req.content)
        self.seen.append(body)
        usage = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110,
                 "prompt_tokens_details": {"cached_tokens": 60}}
        if body.get("stream"):
            chunks = [{"choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}]},
                      {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                      {"choices": [], "usage": usage}]
            data = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return httpx.Response(200, content=data.encode(), headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                                                      "finish_reason": "stop"}], "usage": usage})


def make_client(**kw):
    from starlette.testclient import TestClient
    from unstall.server import create_app
    c = cfg(allow_force_policy=True, **kw)
    eng = Engine()
    app = create_app(c, Gateway(c, Store(":memory:")), transport=httpx.MockTransport(eng))
    return TestClient(app), eng, app


def test_proxy_restart_and_close():
    tc, eng, app = make_client()
    with tc:
        h = {"x-unstall-session": "a1", "x-unstall-policy": "restart"}
        r = tc.post("/v1/chat/completions", json={"model": "m", "messages": history(1)}, headers=h)
        assert r.status_code == 200 and r.headers["x-unstall-policy"] == "none"
        r = tc.post("/v1/chat/completions", json={"model": "m", "messages": history(2)}, headers=h)
        assert r.headers["x-unstall-policy"] == "restart" and eng.seen[-1]["messages"] == [SYS, TASK]
        assert eng.seen[-1]["temperature"] == 1.0
        info = tc.get("/unstall/v1/sessions/a1").json()
        assert info["cached_tokens"] == 120 and info["n_restarts"] == 1
        row = tc.post("/unstall/v1/sessions/a1/close", json={"success": True}).json()
        assert row["outcome"] == "success" and row["outcome_source"] == "explicit" and row["policy"] == "restart"
        assert "unstall_sessions_closed_total" in tc.get("/metrics").text


def test_stream_usage_hidden_unless_asked():
    tc, eng, _ = make_client()
    with tc:
        r = tc.post("/v1/chat/completions", json={"model": "m", "messages": history(0), "stream": True},
                    headers={"x-unstall-session": "s2"})
        assert r.status_code == 200 and eng.seen[-1]["stream_options"]["include_usage"] is True
        assert '"usage"' not in r.text and "[DONE]" in r.text
        assert tc.get("/unstall/v1/sessions/s2").json()["prompt_tokens"] == 100
        r = tc.post("/v1/chat/completions", json={"model": "m", "messages": history(0), "stream": True,
                                                  "stream_options": {"include_usage": True}},
                    headers={"x-unstall-session": "s3"})
        assert '"usage"' in r.text


def test_stop_answers_without_engine():
    tc, eng, _ = make_client()
    with tc:
        h = {"x-unstall-session": "s4", "x-unstall-policy": "stop"}
        r = tc.post("/v1/chat/completions", json={"model": "m", "messages": history(2)}, headers=h)
        assert r.headers["x-unstall-action"] == "forward"            # 2 identical failures: no loop yet
        n = len(eng.seen)
        r = tc.post("/v1/chat/completions", json={"model": "m", "messages": history(3)}, headers=h)
        assert r.json()["choices"][0]["finish_reason"] == "stop" and len(eng.seen) == n
        r = tc.post("/v1/chat/completions", json={"model": "m", "messages": history(3), "stream": True}, headers=h)
        assert "stopping" in r.text and r.text.rstrip().endswith("[DONE]")


def test_side_request_untouched_and_fail_open(monkeypatch):
    tc, eng, app = make_client()
    with tc:
        h = {"x-unstall-session": "s5", "x-unstall-policy": "drop"}
        tc.post("/v1/chat/completions", json={"model": "m", "messages": history(3)}, headers=h)
        side = [{"role": "system", "content": "Write a title"}, {"role": "user", "content": "..."}]
        r = tc.post("/v1/chat/completions", json={"model": "m", "messages": side}, headers=h)
        assert eng.seen[-1]["messages"] == side and "side request" in r.headers["x-unstall-action"]
        gw = app.state.gateway
        monkeypatch.setattr(gw, "prepare", lambda *a, **k: 1 / 0)
        r = tc.post("/v1/chat/completions", json={"model": "m", "messages": history(3)},
                    headers={"x-unstall-session": "s6"})
        assert r.status_code == 200 and eng.seen[-1]["messages"] == history(3)
        assert "unstall_gateway_errors_total" in tc.get("/metrics").text


def test_auth_and_passthrough():
    tc, eng, _ = make_client(api_keys=["k1"])
    with tc:
        assert tc.get("/v1/models").status_code == 401
        r = tc.get("/v1/models", headers={"authorization": "Bearer k1"})
        assert r.status_code == 200 and r.json()["data"][0]["id"] == "m"


def test_learner_persists_across_restarts(tmp_path):
    db = str(tmp_path / "g.db")
    c = cfg()
    c.store_path = db

    async def run():
        gw = Gateway(c)
        await gw.start()
        st = SessionState("x", segment="m", policy="restart")
        st.explicit_success, st.cost = True, 50.0
        await gw.backend.put(st)
        await gw.close(st, "test")
        await gw.shutdown()
        gw2 = Gateway(c)
        await gw2.start()
        s = gw2.learner.summary()["segments"]["m"]["restart"]
        await gw2.shutdown()
        return s
    s = asyncio.run(run())
    assert s["sessions"] == 1 and s["mean_cost"] == 50.0


# ------------------------------------------------------------------ KV splice (needs torch)

def test_kv_rerope_matches_direct_encoding():
    torch = pytest.importorskip("torch")
    from unstall.kv.splice import RopeSpec, rerope_keys
    d = 8
    inv = 1.0 / (10000 ** (torch.arange(0, d, 2).float() / d))

    def rope(x, pos):
        f = pos[:, None].float() * inv[None]
        emb = torch.cat((f, f), -1)
        x1, x2 = x[..., : d // 2], x[..., d // 2:]
        return x * emb.cos() + torch.cat((-x2, x1), -1) * emb.sin()
    raw = torch.randn(5, d)
    at_old = rope(raw, torch.tensor([3, 4, 7, 8, 9]))
    at_new = rope(raw, torch.tensor([1, 2, 3, 4, 5]))
    fixed = rerope_keys(at_old, torch.tensor([2, 2, 4, 4, 4]), RopeSpec(inv_freq=inv))
    assert torch.allclose(fixed, at_new, atol=1e-5)


# ------------------------------------------------------------------ other API formats

def test_anthropic_format_roundtrip_and_restart():
    from unstall.formats import AnthropicFormat
    f = AnthropicFormat()
    body = {"model": "m", "system": "sys", "max_tokens": 10, "messages": [
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": [{"type": "text", "text": "try"},
                                          {"type": "tool_use", "id": "t1", "name": "bash", "input": {"command": "pytest"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "1 failed in 0.1s"}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t2", "name": "bash", "input": {"command": "pytest"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t2", "content": "1 failed in 0.1s"}]}]}
    chat = f.to_chat(body)
    assert parse(chat).trailing_failures() == 2
    assert f.from_chat(body, chat)["messages"] == body["messages"]
    c, st = cfg(), SessionState("s")
    d = decide(c, st, chat, True, chooser("restart"))
    out = f.from_chat(body, d.messages)
    assert out["messages"][0]["content"][0]["text"] == "task" and len(out["messages"]) == 1   # note merged in
    assert "serving layer" in out["messages"][0]["content"][1]["text"]
    assert f.usage({"usage": {"input_tokens": 10, "cache_read_input_tokens": 90, "output_tokens": 5}}) == \
        {"prompt_tokens": 100, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 90}}


def test_responses_format_roundtrip_and_drop():
    from unstall.formats import ResponsesFormat
    f = ResponsesFormat()
    inp = [{"role": "user", "content": "task"}]
    for i in range(3):
        inp += [{"type": "reasoning", "id": f"r{i}", "summary": []},
                {"type": "function_call", "call_id": f"c{i}", "name": "bash", "arguments": '{"command": "pytest"}'},
                {"type": "function_call_output", "call_id": f"c{i}", "output": "FAILED t - assert 1 == 2\n1 failed"}]
    body = {"model": "m", "instructions": "sys", "input": inp}
    chat = f.to_chat(body)
    assert f.from_chat(body, chat)["input"] == inp
    c, st = cfg(), SessionState("s")
    d = decide(c, st, chat, True, chooser("drop"))
    out = f.from_chat(body, d.messages)["input"]
    assert out[0] == inp[0] and out[1:] == inp[-3:]          # reasoning item kept with its call
    assert f.to_chat({"model": "m", "previous_response_id": "x", "input": inp}) is None


def test_http_anthropic_route_restart():
    tc, eng, _ = make_client()
    with tc:
        h = {"x-unstall-session": "an1", "x-unstall-policy": "restart"}
        msgs = [{"role": "user", "content": "Write add(a, b)."}]
        for _ in range(2):
            msgs += [{"role": "assistant", "content": "def add(a, b): return a - b"},
                     {"role": "user", "content": FAIL}]
        r = tc.post("/v1/messages", json={"model": "m", "system": "sys", "max_tokens": 5, "messages": msgs}, headers=h)
        assert r.status_code == 200 and r.headers["x-unstall-restart"] == "1"
        assert eng.seen[-1]["messages"] == msgs[:1] and eng.seen[-1]["temperature"] == 1.0


# ------------------------------------------------------------------ labeler, replay, rate limit

def test_hybrid_labeler_switches_to_model_when_better():
    from cacc.outcome import Label
    from unstall.labeler import HybridLabeler
    c = cfg(labeler_min_train=20)
    lab = HybridLabeler(c)
    for i in range(300):                    # rules always say success; truth: success only without a loop
        st = SessionState("s", loop_len=5 * (i % 2))
        st.label = Label("success", 0.9, "green")
        lab.learn(HybridLabeler.record(st, success=(i % 2 == 0)))
    assert lab.use_model()
    st = SessionState("s", loop_len=5)
    st.label = Label("success", 0.9, "green")
    assert lab.label(st)[0] is False and lab.label(st)[2] == "model"


def test_replay_derives_stop_and_budget():
    from unstall.__main__ import replay
    c = cfg(policies=["keep", "stop", "keep@3", "restart"])
    sessions = [{"sid": "a", "segment": "m", "policy": None, "outcome": "success"},
                {"sid": "b", "segment": "m", "policy": None, "outcome": "failure"}]

    def req(n, fails, loop, verdict, cost=10.0):
        return {"n": n, "fails": fails, "total_fails": fails, "loop_len": loop, "last_verdict": verdict, "cost": cost}
    reqs = {"a": [req(1, 0, 0, ""), req(2, 1, 1, "fail"), req(3, 2, 2, "fail"), req(4, 3, 3, "fail"), req(5, 0, 0, "pass")],
            "b": [req(1, 0, 0, ""), req(2, 1, 1, "fail"), req(3, 2, 2, "fail"), req(4, 3, 3, "fail")]}
    res = replay(sessions, reqs, c)["segments"]["m"]
    assert res["keep"]["successes"] == 1 and res["stop"]["successes"] == 0 and res["stop"]["cost"] == 60.0
    assert "restart" not in res and res["keep@3"]["failures"] == 2


def test_rate_limit():
    tc, eng, _ = make_client(rate_limit_rpm=60, rate_limit_burst=2)
    with tc:
        codes = [tc.post("/v1/chat/completions", json={"model": "m", "messages": history(0)}).status_code for _ in range(3)]
        assert codes == [200, 200, 429]


def test_session_state_roundtrip():
    from cacc.outcome import Label
    st = SessionState("z", policy="drop", n_restarts=2)
    st.label = Label("failure", 0.85, "red", 3, 2)
    back = SessionState.from_dict(json.loads(json.dumps(st.to_dict())))
    assert back.policy == "drop" and back.label.n_fail == 2 and back.n_restarts == 2


def test_choose_recompute_windows():
    torch = pytest.importorskip("torch")
    from unstall.kv.splice import choose_recompute
    keep = torch.tensor([1, 1, 0, 0, 1, 1, 1, 0, 1, 1], dtype=torch.bool)
    assert choose_recompute(keep, window=2, budget=1.0).tolist() == [2, 3, 5, 6]


def test_kv_full_recompute_equals_prefill():
    """Recomputing every token after the first removed span must reproduce a full re-prefill."""
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    from unstall.kv.splice import selective_recompute_hf, splice_hf_cache
    name = "Qwen/Qwen2.5-0.5B-Instruct"
    try:
        tok = tr.AutoTokenizer.from_pretrained(name, local_files_only=True)
        model = tr.AutoModelForCausalLM.from_pretrained(name, local_files_only=True, torch_dtype=torch.float32).eval()
    except Exception:  # noqa: BLE001
        pytest.skip("model not in the local HF cache")
    ids = tok("alpha beta gamma delta. " * 6 + "noise noise noise. " * 5 + "epsilon zeta eta.").input_ids
    keep = torch.ones(len(ids), dtype=torch.bool)
    keep[30:60] = False
    kept = [t for t, k in zip(ids, keep.tolist()) if k]

    def prefill(x):
        with torch.no_grad():
            return model(input_ids=torch.tensor([x]), past_key_values=tr.DynamicCache(config=model.config),
                         use_cache=True).past_key_values
    gold = prefill(kept)
    ex = selective_recompute_hf(model, splice_hf_cache(model, prefill(ids), keep), kept, torch.arange(30, len(kept)))
    diff = max(float((a.keys - b.keys).abs().max()) for a, b in zip(ex.layers, gold.layers))
    assert ex.get_seq_length() == len(kept) and diff < 1e-3
