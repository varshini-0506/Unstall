"""End-to-end: agent -> context compiler proxy -> mock Anthropic (exact-prefix cache, TTLs)."""
import asyncio
import json

import httpx

from cacc.horizon import GapModel
from cacc.pricing import PriceModel
from cacc.proxy import RETRIEVE_TOOL, ContextCompiler, ProxyConfig
from cacc.sse import SSEAccumulator
from tests.mock_upstream import Clock, MockAnthropic

SYSTEM = [{"type": "text", "text": "You are a coding agent."}]
TOOLS = [{"name": "Read", "description": "read", "input_schema": {"type": "object"}},
         {"name": "Bash", "description": "bash", "input_schema": {"type": "object"}}]
BIG = "\n".join(f"line {i}: value_{i}_alpha_measurement_{i * 7}" for i in range(400))   # ~4K tokens


def harness(cfg: ProxyConfig, responder=None, price=None):
    clock = Clock()
    mock = MockAnthropic(clock, responder=responder, **({"price": price} if price else {}))
    sleeps = []
    gates = []

    async def fake_sleep(dt):
        """Blocks until the test releases it, so the test controls simulated time."""
        ev = asyncio.Event()
        sleeps.append(dt)
        gates.append(ev)
        await ev.wait()

    cc = ContextCompiler(cfg, transport=httpx.ASGITransport(app=mock.app()), clock=clock, sleep=fake_sleep)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=cc.app()), base_url="http://proxy")
    return clock, mock, cc, client, (sleeps, gates)


class Agent:
    """Minimal agent harness: keeps its own history and appends tool round-trips."""

    def __init__(self, session="s1"):
        self.msgs = [{"role": "user", "content": "Fix the failing test."}]
        self.n = 0
        self.session = session

    def body(self, stream=False, ttl=None):
        msgs = json.loads(json.dumps(self.msgs))
        last = msgs[-1]
        if isinstance(last["content"], str):
            last["content"] = [{"type": "text", "text": last["content"]}]
        last["content"][-1]["cache_control"] = {"type": "ephemeral", **({"ttl": ttl} if ttl else {})}
        return {"model": "m", "max_tokens": 1000, "system": SYSTEM, "tools": TOOLS, "messages": msgs,
                "stream": stream}

    def tool_round(self, name, inp, output, reply):
        self.n += 1
        tid = f"toolu_{self.n}"
        self.msgs.append({"role": "assistant", "content": reply + [
            {"type": "tool_use", "id": tid, "name": name, "input": inp}]})
        self.msgs.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": tid,
                                                       "content": output}]})
        return tid


async def send(client, agent, **kw):
    r = await client.post("/v1/messages", json=agent.body(**kw), headers={"x-cacc-session": agent.session,
                                                                         "x-api-key": "test"})
    assert r.status_code == 200, r.text
    return r


def run(coro):
    return asyncio.run(coro)


def test_holdout_is_untouched():
    async def go():
        clock, mock, cc, client, _ = harness(ProxyConfig(holdout_share=1.0, keep_warm=False))
        a = Agent()
        await send(client, a)
        assert mock.bodies[-1] == a.body()
        assert cc.sessions["s1"].holdout
    run(go())


def build_session(agent, n=6):
    """Read a file, run the tests (big log) several times: older logs become superseded."""
    agent.tool_round("Read", {"file_path": "src/app.py"}, "def main(): return compute_total_amount()", [])
    for i in range(n):
        agent.tool_round("Bash", {"command": "pytest -q"}, BIG + f"\nrun {i}", [])


def test_edits_in_free_window_are_byte_stable_and_cached():
    async def go():
        cfg = ProxyConfig(holdout_share=0.0, keep_warm=False, choose_ttl=False)
        clock, mock, cc, client, _ = harness(cfg)
        a = Agent()
        await send(client, a)
        for i in range(6):
            a.tool_round("Bash", {"command": "pytest -q"}, BIG + f"\nrun {i}", [])
            clock.advance(5)
            await send(client, a)
        assert RETRIEVE_TOOL in mock.bodies[0]["tools"]          # injected from the first turn
        st = cc.sessions["s1"]
        assert not st.removed                                     # cache warm: edits wait
        clock.advance(400)                                        # idle > 5 min: free edit window
        a.tool_round("Bash", {"command": "ls"}, "a.py b.py", [])
        await send(client, a)
        assert len(st.removed) >= 4                               # superseded logs swapped for stubs
        sent = mock.bodies[-1]
        stubs = [c for m in sent["messages"] if isinstance(m["content"], list) for c in m["content"]
                 if c.get("type") == "tool_result" and "removed by context compiler" in json.dumps(c)]
        assert len(stubs) == len(st.removed)
        size_before = len(json.dumps(mock.bodies[-2]))
        assert len(json.dumps(sent)) < size_before * 0.6
        # next turn: stubs byte-identical, so the whole previous prompt is a cache hit
        clock.advance(5)
        a.tool_round("Bash", {"command": "git status"}, "clean", [])
        await send(client, a)
        prev_msgs, cur_msgs = mock.bodies[-2]["messages"], mock.bodies[-1]["messages"]
        for m1, m2 in zip(prev_msgs[:-1], cur_msgs[:-1]):
            assert json.dumps(m1, sort_keys=True) == json.dumps(m2, sort_keys=True)
        assert mock.usages[-1]["cache_read_input_tokens"] > 0.8 * (
            mock.usages[-1]["cache_read_input_tokens"] + mock.usages[-1]["cache_creation_input_tokens"])
    run(go())


def test_retrieve_is_answered_by_proxy_and_reinserted():
    state = {"asked": False}

    def responder(body):
        txt = json.dumps(body["messages"])
        if "removed by context compiler" in txt and not state["asked"]:
            stub_ids = [c["tool_use_id"] for m in body["messages"] if isinstance(m["content"], list)
                        for c in m["content"] if c.get("type") == "tool_result"
                        and "removed by context compiler" in json.dumps(c)]
            state["asked"] = True
            return [{"type": "text", "text": "Let me look at the old log."},
                    {"type": "tool_use", "id": "toolu_r1", "name": "cc_retrieve", "input": {"id": stub_ids[0]}}]
        return [{"type": "text", "text": "done"}]

    async def go():
        cfg = ProxyConfig(holdout_share=0.0, keep_warm=False, choose_ttl=False)
        clock, mock, cc, client, _ = harness(cfg, responder)
        a = Agent()
        await send(client, a)
        for i in range(5):
            a.tool_round("Bash", {"command": "pytest -q"}, BIG + f"\nrun {i}", [])
            clock.advance(5)
            await send(client, a)
        clock.advance(400)
        a.tool_round("Bash", {"command": "ls"}, "x", [])
        r = await send(client, a)
        st = cc.sessions["s1"]
        assert st.removed and st.retrieve_calls == 1
        assert r.json()["content"] == [{"type": "text", "text": "done"}]      # agent never sees cc_retrieve
        last = mock.bodies[-1]["messages"]
        assert last[-1]["content"][0]["type"] == "tool_result" and "value_0_alpha_measurement_0" in json.dumps(last[-1])
        # client continues; proxy re-inserts the hidden exchange so the prefix stays cached
        a.msgs.append({"role": "assistant", "content": [{"type": "text", "text": "done"}]})
        a.msgs.append({"role": "user", "content": "thanks, continue"})
        clock.advance(5)
        await send(client, a)
        sent = json.dumps(mock.bodies[-1]["messages"])
        assert "toolu_r1" in sent
        u = mock.usages[-1]
        assert u["cache_read_input_tokens"] > 0.8 * (u["cache_read_input_tokens"] + u["cache_creation_input_tokens"])
        assert st.budget.retrieve_rate > 0
    run(go())


def test_streaming_passthrough_and_synthesized():
    async def go():
        cfg = ProxyConfig(holdout_share=0.0, keep_warm=False, choose_ttl=False)
        clock, mock, cc, client, _ = harness(cfg)
        a = Agent()
        r = await send(client, a, stream=True)
        acc = SSEAccumulator()
        acc.feed(r.content)
        assert acc.message["content"][0]["text"] == "ok"
        assert cc.sessions["s1"].usage_totals["write"] > 0          # usage parsed from the stream
        for i in range(5):
            a.tool_round("Bash", {"command": "pytest -q"}, BIG + f"\nrun {i}", [])
            clock.advance(5)
            await send(client, a, stream=True)
        clock.advance(400)
        a.tool_round("Bash", {"command": "ls"}, "x", [])
        r = await send(client, a, stream=True)
        assert cc.sessions["s1"].removed
        assert mock.bodies[-1]["stream"] is False                    # buffered to intercept retrieves
        acc = SSEAccumulator()
        acc.feed(r.content)
        assert acc.message["content"][0]["text"] == "ok" and acc.message["stop_reason"] == "end_turn"
    run(go())


async def _until(cond, n=200):
    for _ in range(n):
        if cond():
            return True
        await asyncio.sleep(0)
    return cond()


def test_keep_warm_ping_saves_rewrite_and_disables_on_error():
    async def go():
        cfg = ProxyConfig(holdout_share=0.0, edits=False, choose_ttl=False, keep_warm=True)
        clock, mock, cc, client, (sleeps, gates) = harness(cfg)
        cc.gap_model = GapModel([20.0] * 50 + [450.0] * 50)        # users often return after 5-10 min
        a = Agent()
        a.tool_round("Read", {"file_path": "big.txt"}, BIG * 2, [])
        t0 = clock()
        await send(client, a)
        assert await _until(lambda: len(sleeps) == 1) and sleeps[0] == 280
        clock.t = t0 + 280
        gates[0].set()
        assert await _until(lambda: any(b.get("max_tokens") == 1 for b in mock.bodies))
        assert await _until(lambda: len(sleeps) == 2)               # loop waits for the next window
        clock.t = t0 + 450                                          # user returns after the 5-min TTL
        a.msgs.append({"role": "assistant", "content": [{"type": "text", "text": "ok"}]})
        a.msgs.append({"role": "user", "content": "next"})
        await send(client, a)
        u = mock.usages[-1]
        assert u["cache_read_input_tokens"] > 0.9 * (u["cache_read_input_tokens"] + u["cache_creation_input_tokens"])
        st = cc.sessions["s1"]
        assert st.pings == 1
        # without the ping the same return would have missed: 450 s > 300 s TTL
        # an upstream that rejects max_tokens=1 turns keep-warm off for the session
        mock.reject_max_tokens_1 = True
        assert await _until(lambda: len(sleeps) == 3)
        clock.t = t0 + 450 + 280
        gates[-1].set()
        assert await _until(lambda: not st.keep_warm_ok)
    run(go())


def test_ttl_downgrade_when_gaps_are_short():
    async def go():
        cfg = ProxyConfig(holdout_share=0.0, edits=False, keep_warm=False, choose_ttl=True)
        clock, mock, cc, client, _ = harness(cfg)
        cc.gap_model = GapModel([15.0] * 100)
        a = Agent()
        a.tool_round("Read", {"file_path": "x"}, BIG * 3, [])
        await send(client, a, ttl="1h")
        assert mock.bodies[-1]["messages"][-1]["content"][-1]["cache_control"]["ttl"] == "5m"
        # many 5-60 min gaps and a big cached prefix: the 1h premium on a small write pays off
        cc.gap_model = GapModel([15.0] * 50 + [1500.0] * 50)
        a.tool_round("Bash", {"command": "ls"}, "a.py", [])
        clock.advance(10)
        await send(client, a, ttl="1h")
        assert mock.bodies[-1]["messages"][-1]["content"][-1]["cache_control"]["ttl"] == "1h"
    run(go())


def test_outcomes_and_stats():
    async def go():
        cfg = ProxyConfig(holdout_share=0.5, keep_warm=False)
        clock, mock, cc, client, _ = harness(cfg)
        for i in range(12):
            a = Agent(session=f"s{i}")
            await send(client, a)
            r = await client.post("/cc/outcome", json={"session": f"s{i}", "success": True})
            assert r.status_code == 200
        stats = (await client.get("/cc/stats")).json()
        assert len(stats["sessions"]) == 12
        q = stats["quality"]
        assert q["n_treat"] + q["n_hold"] == 12
    run(go())
