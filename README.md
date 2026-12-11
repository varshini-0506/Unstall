# Unstall

**Unstall your agents.**

Unstall is a drop-in gateway for self-hosted LLM engines (vLLM, SGLang, TGI, llama.cpp, Ollama)
that makes coding and tool-using agents **finish more tasks for less GPU**. It watches each agent
session and steps in only when the agent is stuck, retrying the same failing fix over and over
in a context full of failed attempts. Then it gives the model a clean context, trims old attempts,
or ends a hopeless loop. It learns from your own traffic which of these works best.

No change to the model, the engine, or the agent: change one base URL.

> **Status: alpha (0.1.0a1).** Tested on a real vLLM engine with a 7B model (results below).
> APIs and config may change before 1.0. Feedback and benchmark results are very welcome.

## Why

Most LLM traffic is now agent traffic: loops of *try → test → fix → retry*. On OpenRouter, agentic
workloads produced 79% of tokens by November 2026 (OpenRouter, *State of AI 2026*). Inference engines are
built to serve each request fast, not to help an agent session succeed. When an agent gets stuck,
every retry carries a longer history of failed attempts, which costs more GPU and makes the model
*less* likely to recover: models lose 39% of their performance on average in multi-turn
conversations (Laban et al., *LLMs Get Lost in Multi-Turn Conversation*, ICLR 2026).

## Results

All runs use vLLM 0.35.0 serving Qwen2.5-Coder-7B-Instruct on one RunPod RTX PRO 4000 (Blackwell,
24 GB), with concurrent coding agents that write code, see test failures and retry. Success is
judged on hidden tests the agent never sees. Every policy ran on every task.

### Harder problems: LiveCodeBench

95 problems released January–April 2025, after the model's release, with up to 10 turns per task
and 2 seeds. Agents got stuck in about 63% of sessions.

| Policy | Success | vs baseline (95% CI) | Cost per success vs baseline |
|---|---|---|---|
| baseline (keep) | 37.9% | | |
| **restart** | **48.4%** | **+10.5 pts** [+5.8, +15.8] | **−41.9%** [−50.8, −32.4] |
| learned (default) | 43.7% | **+5.8 pts** [+2.1, +10.0] | **−36.8%** [−46.1, −26.3] |
| restart@4 | 40.5% | +2.6 pts [−1.1, +6.3] | **−63.5%** [−68.1, −58.4] |

**A fresh context solved 28% more problems at 42% lower cost per solved problem.** On stuck
sessions it recovered 3.6× as many agents as retrying in the same context (32 against 9 of 121).
The gain held on both seeds, on easy and medium problems, and on both problem styles. The learner
found restart on its own, picking it for 78 of 119 stuck sessions.
[Full report](benchmarks/livecodebench-2026-12-11/REPORT.md).

### Easier problems: HumanEval+ and MBPP+

162 and 374 tasks, up to 6 turns, 1 seed. Most tasks pass on the first try, so only 8–14% of
sessions got stuck, and the gains are smaller.

| Benchmark | Policy | Success | vs baseline (95% CI) | Cost per success vs baseline |
|---|---|---|---|---|
| HumanEval+ | baseline (keep) | 84.6% | | |
| HumanEval+ | restart | 87.0% | **+2.5 pts** [+0.6, +4.9] | −6.3% (n.s.) |
| MBPP+ | baseline (keep) | 75.9% | | |
| MBPP+ | restart | 79.1% | **+3.2 pts** [+1.1, +5.6] | **−14.8%** [−21.6, −8.0] |
| MBPP+ | learned (default) | 78.6% | **+2.7 pts** [+0.8, +4.6] | **−16.1%** [−22.7, −9.8] |

That run also checked the Anthropic Messages and OpenAI Responses APIs, two replicas sharing Redis,
and the prefix cache (84% hit rate with restarts on), with 0 gateway errors in 4,768 sessions.
[Full report](benchmarks/runpod-2026-12-11/REPORT.md).

**Caveats:** one 7B model, and coding contest problems rather than repository-scale work.
Other models and SWE-bench-style agents are not tested yet.

## Quickstart

**1. Run an engine** with prefix caching and cached-token reporting:

```bash
vllm serve Qwen/Qwen2.5-Coder-7B-Instruct --port 8000 \
  --enable-prefix-caching --enable-prompt-tokens-details
```

**2. Install and start Unstall** in shadow mode. In shadow mode it observes and records what it
would do, but forwards every request unchanged:

```bash
pip install "unstall[gateway]"
unstall serve --upstream http://127.0.0.1:8000 --port 9000 --mode shadow
```

**3. Point your agent at Unstall** and give each agent run a stable session id:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:9000/v1", api_key="unused")
reply = client.chat.completions.create(
    model="Qwen/Qwen2.5-Coder-7B-Instruct",
    messages=[{"role": "user", "content": "Fix the failing test in utils.py"}],
    extra_headers={"x-unstall-session": "run-42"},
)
```

**4. Optionally, report the real outcome** when your harness knows it (CI passed, change
accepted). Unstall also infers outcomes from test output in the traffic.

```bash
curl -X POST localhost:9000/unstall/v1/sessions/run-42/close -d '{"success": true}'
```

**5. Check the numbers, then switch on.** Open `http://localhost:9000/unstall/ui`, or run
`unstall report`. When you're happy, restart with `--mode enforce`.

### Docker

```bash
docker compose -f deploy/docker-compose.yml up -d    # vLLM + Unstall on one GPU host
```

The gateway listens on `:9000` and starts in shadow mode. A Helm chart is in
`deploy/helm/unstall`.

## How it works

```
agent ──> Unstall :9000 ──> engine :8000 (vLLM / SGLang / TGI / llama.cpp / Ollama)
```

1. **Tracks each session**: attempts, test results, failed checks and loops, read from the traffic.
2. **Does nothing while things go well.** Requests pass straight through.
3. **Steps in when an agent is stuck** (by default after 2 failed checks in a row), with one policy:

   | Policy | What the model sees next |
   |---|---|
   | `keep` | Unchanged (the baseline) |
   | `drop` | Old failed attempts removed, the latest one kept |
   | `digest` | Old attempts replaced by a short note of what failed |
   | `restart` | A clean context: the original task with no failed attempts (plus a short note when the agent edits files) |
   | `restart@4` | Restart, and stop the session after 4 failed checks |
   | `stop` | The session is ended without calling the engine |

   The task prefix (system prompt and task) is kept byte-identical, so the engine's prefix
   cache still hits after a restart.
4. **Learns which policy works** per model or workload, using a Thompson-sampling bandit scored on
   success per unit of GPU cost. 10% of stuck sessions always get the baseline, so there is always
   a comparison. A guard switches off any policy that lowers success.
5. **Fails open**: any internal error forwards the request unchanged.

## Features

- **Three APIs**: OpenAI Chat Completions, Anthropic Messages (`/v1/messages`) and OpenAI Responses
  (`/v1/responses`), streaming and non-streaming. Every other route passes through.
- **Three modes**: `off`, `shadow` (observe only) and `enforce`.
- **Outcome labels**: explicit outcomes from your harness, rules over test and build output, and a
  learned labeler that is used only while it beats the rules.
- **Offline screen**: `unstall replay` estimates stop and budget policies from logged sessions
  and loads them as learner priors.
- **Operations**: a Prometheus `/metrics` endpoint, a `/unstall/ui` dashboard, `unstall report` and
  `export`, API keys, rate limits, in-flight caps, TLS, and replicas sharing state through Redis.
- **Experimental**: `unstall.kv`, a KV-cache splice that removes context from the middle of a
  cache about 25x faster than a re-prefill. It is not yet wired into vLLM or SGLang.

## Configuration

Settings come from a TOML file (`--config`), then `UNSTALL_<KEY>` environment variables, then CLI
flags. Run `unstall check-config` to validate them.

- Every option: [deploy/unstall.example.toml](deploy/unstall.example.toml)
- Engine flags, compatibility, sessions and replicas: [docs/ENGINES.md](docs/ENGINES.md)

## Development

```bash
git clone https://github.com/varshini-0506/Unstall && cd Unstall
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

The research code that led to Unstall, and the benchmark harness, are described in
[RESEARCH.md](RESEARCH.md). See [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

## License

[Apache-2.0](LICENSE)
