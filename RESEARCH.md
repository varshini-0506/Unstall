# Research code

Everything outside `unstall/` is the research that led to Unstall. It is kept for reproducibility
and is **not** part of the `unstall` package. None of it is needed to run the gateway.

| Path | What it is |
|---|---|
| `cacc/` | The first prototype, a cache-aware context compiler for hosted APIs (Anthropic prompt caching): block tracking, cache simulation, edit planning, a replay and audit tool for Claude Code logs, and an Anthropic-compatible proxy. `cacc/bandit.py`, `condenser.py` and `outcome.py` are aliases for the modules that moved into `unstall/`. |
| `agentbench/` | The agent testbed: EvalPlus HumanEval+ / MBPP+ and LiveCodeBench tasks, a sandboxed test runner, the multi-turn coding agent and the analysis scripts. |
| `e2e/` | End-to-end harness: a mock OpenAI-compatible engine with prefix-cache accounting, the concurrent agent client that runs A/B arms through the gateway, and the report builder. |
| `kvdemo/` | KV-cache editing benchmark (splice + RoPE fix vs re-prefill) used for `unstall/kv`. |
| `remote/` | RunPod launcher and pod scripts that ran the published benchmark, with a hard budget cap and self-termination. |
| `scripts/` | Experiment and labelling scripts for the prototype. |

## Prototype commands

```bash
python -m cacc replay
python -m cacc proxy --port 8787 --holdout 0.1
```

## Reproducing the RunPod benchmark

`remote/launch.py` starts a pod, ships the code, runs vLLM + Unstall + the agent harness on
HumanEval+ and MBPP+, downloads everything, and terminates the pod.

```bash
python remote/launch.py --dry-run
python remote/launch.py --script gateway --cloud SECURE --gpu "NVIDIA RTX PRO 4000 Blackwell" --max-usd 0.99
```

The LiveCodeBench run:

```bash
python remote/launch.py --script gateway --cloud SECURE --gpu "NVIDIA RTX PRO 4000 Blackwell" --max-usd 0.99 \
    --benches lcb --arms "keep,restart,restart@4,learn" --seeds 2 \
    --env "PHASES=1 5" --env "GW_POLICIES=keep,drop,digest,restart,restart@4" \
    --env "CLIENT_ARGS=--max-turns 10 --max-tokens 1024" --env "MAX_MODEL_LEN=20480"
```

The API key is read from `$RUNPOD_API_KEY` or `~/.runpod/api_key`. The published runs are in
[benchmarks/livecodebench-2026-12-11](benchmarks/livecodebench-2026-12-11/REPORT.md) and
[benchmarks/runpod-2026-12-11](benchmarks/runpod-2026-12-11/REPORT.md).
