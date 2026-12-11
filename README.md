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

One run on a RunPod RTX PRO 4000 (Blackwell, 24 GB): vLLM 0.35.0 serving
Qwen2.5-Coder-7B-Instruct, with 24 concurrent coding agents on EvalPlus HumanEval+ (162 tasks) and
MBPP+ (374 tasks), and up to 6 turns per task. Each policy ran on every task. Success is judged on
hidden tests the agent never sees.

| Benchmark | Policy | Success | vs baseline (95% CI) | Cost per success vs baseline |
|---|---|---|---|---|
| HumanEval+ | baseline (keep) | 84.6% | | |
| HumanEval+ | restart | 87.0% | **+2.5 pts** [+0.6, +4.9] | −6.3% (n.s.) |
| HumanEval+ | learned (default) | 85.8% | +1.2 pts [0.0, +3.1] | **−8.1%** [−14.4, −1.4] |
| MBPP+ | baseline (keep) | 75.9% | | |
| MBPP+ | restart | 79.1% | **+3.2 pts** [+1.1, +5.6] | **−14.8%** [−21.6, −8.0] |
| MBPP+ | restart@4 | 79.4% | **+3.5 pts** [+1.3, +5.6] | **−23.8%** [−29.1, −18.1] |
| MBPP+ | learned (default) | 78.6% | **+2.7 pts** [+0.8, +4.6] | **−16.1%** [−22.7, −9.8] |

On stuck agents (2+ failed checks in a row), a fresh-context restart rescued **34%** of them,
against **12%** for retrying in the same context. The run had 4,768 sessions and 0 gateway
errors; the prefix cache still hit 84% of the time with restarts on.

Caveats: this is one seed and one 7B model, on short tasks where only 8–14% of sessions ever got
stuck. Long-horizon agents (SWE-bench style) are not tested yet. The full report, per-session
data and learner states are in [benchmarks/runpod-2026-12-11](benchmarks/runpod-2026-12-11/REPORT.md).

## Quickstart

**1. Run an engine** with prefix caching and cached-token reporting:

```bash
vllm serve Qwen/Qwen2.5-Coder-7B-Instruct --port 8000 \
  --enable-prefix-caching --enable-prompt-tokens-details
```

**2. Install and start Unstall** in shadow mode. In shadow mode it observes and records what it
would do, but forwards every request unchanged:

```bash
pip install "unstall[gateway] @ git+https://github.com/varshini-0506/Unstall"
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
