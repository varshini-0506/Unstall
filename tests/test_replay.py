import json

from cacc.audit import audit_sessions, render
from cacc.replay import POLICIES, run_all, simulate, policy_config, Models
from cacc.predictor import annotate
from cacc.transcripts import load_file

BIG = "\n".join(f"row {i} metric_value_{i}_beta_{i * 13}" for i in range(300))


def _write_transcript(path, n_turns=12, gap=10.0, idle_at=None):
    """Synthetic Claude Code transcript with billed usage consistent with a growing prompt."""
    lines = []
    t = 1_700_000_000.0
    base = 20_000
    prompt = base + 10
    lines.append({"type": "user", "uuid": "u0", "timestamp": "x", "message": {"role": "user", "content": "go"}})
    import datetime as dt

    def ts(x):
        return dt.datetime.fromtimestamp(x, dt.timezone.utc).isoformat().replace("+00:00", "Z")
    lines[-1]["timestamp"] = ts(t)
    prev_prompt = 0
    for k in range(n_turns):
        if idle_at is not None and k == idle_at:
            t += 4000
        out = 50
        write = prompt - prev_prompt if k else prompt - 15_000
        if idle_at is not None and k == idle_at:
            write = prompt - 15_000          # 1h cache expired: only the provider-wide prefix survives
        read = prompt - write
        usage = {"input_tokens": 0, "cache_read_input_tokens": read, "cache_creation_input_tokens": write,
                 "output_tokens": out, "cache_creation": {"ephemeral_1h_input_tokens": write,
                                                          "ephemeral_5m_input_tokens": 0}}
        lines.append({"type": "assistant", "uuid": f"a{k}", "timestamp": ts(t), "message": {
            "id": f"msg{k}", "role": "assistant", "model": "m", "usage": usage,
            "content": [{"type": "tool_use", "id": f"t{k}", "name": "Bash", "input": {"command": "pytest -q"}}]}})
        res = BIG + f"\nrun {k}"
        lines.append({"type": "user", "uuid": f"r{k}", "timestamp": ts(t + 1), "message": {
            "role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{k}", "content": res}]}})
        prev_prompt = prompt
        prompt += out + len(res) // 4
        t += gap
    with open(path, "w", encoding="utf-8") as f:
        for o in lines:
            f.write(json.dumps(o) + "\n")


def test_transcript_calibration_matches_billed_prompt(tmp_path):
    p = tmp_path / "s.jsonl"
    _write_transcript(p)
    (s,) = load_file(str(p))
    assert s.n == 12 and s.base_tokens > 0
    for r in s.requests:
        est = s.base_tokens + sum(b.tokens for b in s.blocks[:r.n_blocks])
        assert abs(est - r.prompt_tokens) <= 0.01 * r.prompt_tokens + 5


def test_replay_none_reproduces_bill_and_policies_run(tmp_path):
    for i in range(3):
        _write_transcript(tmp_path / f"s{i}.jsonl", n_turns=20 + 5 * i, idle_at=10)
    from cacc.transcripts import load_dir
    sessions = []
    for i in range(3):
        sessions += load_file(str(tmp_path / f"s{i}.jsonl"))
    res, _ = run_all(sessions, policies=POLICIES)
    by = {}
    for r in res:
        by.setdefault(r.policy, 0.0)
        by[r.policy] += r.total
    actual = sum(r.actual_cost() for s in sessions for r in s.requests)
    assert abs(by["none"] - actual) / actual < 0.03
    # superseded test logs + an idle expiry: the planner must find the free window and save money
    assert by["autopilot_free_only"] < by["none"]
    assert by["autopilot_oracle"] < by["none"] and by["rolling_mask"] > by["none"]
    a = audit_sessions(sessions)
    md = render(a)
    assert "rewrites after idle expiry" in md and a.counts["idle_expiries"] == 3
