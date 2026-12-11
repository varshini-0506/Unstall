# Unstall on a real engine: RunPod results, 11 Dec 2026

**Setup.** One Secure Cloud RTX PRO 4000 (Blackwell, 24 GB, driver 595.112.13). vLLM 0.35.0, torch 2.14.0+cu130, transformers 5.25.1. Model: Qwen/Qwen2.5-Coder-7B-Instruct (fp16). vLLM ran with `--enable-prefix-caching --enable-prompt-tokens-details`. unstall ran in enforce mode in front of it, with forced policies for the A/B arms.

**Agents.** 24 concurrent coding agents on HumanEval+ (162 tasks) and MBPP+ (374 tasks), one seed. Each agent writes code, the visible tests run, and failures are fed back, for up to 6 turns. Success is judged on the hidden EvalPlus tests.

**Run.** 27.5 minutes of pod time, $0.27. The pod terminated itself.

## 1. Headline

| Benchmark | Arm | Success | vs keep (95% CI) | Cost per success vs keep (95% CI) |
| --- | --- | --- | --- | --- |
| HumanEval+ | keep (control) | 84.6% | - | - |
| HumanEval+ | restart | 87.0% | **+2.5 pts** [+0.6, +4.9] | -6.3% [-15.6, +3.2] |
| HumanEval+ | restart@4 | 86.4% | +1.9 pts [0.0, +4.3] | **-11.4%** [-18.3, -3.9] |
| HumanEval+ | learn (bandit) | 85.8% | +1.2 pts [0.0, +3.1] | **-8.1%** [-14.4, -1.4] |
| MBPP+ | keep (control) | 75.9% | - | - |
| MBPP+ | restart | 79.1% | **+3.2 pts** [+1.1, +5.6] | **-14.8%** [-21.6, -8.0] |
| MBPP+ | restart@4 | 79.4% | **+3.5 pts** [+1.3, +5.6] | **-23.8%** [-29.1, -18.1] |
| MBPP+ | learn (bandit) | 78.6% | **+2.7 pts** [+0.8, +4.6] | **-16.1%** [-22.7, -9.8] |
| MBPP+ | stop | 76.2% | +0.3 pts [-1.1, +1.6] | **-25.6%** [-30.8, -20.1] |

The CIs are paired bootstrap intervals over tasks. Cost is weighted tokens: uncached prompt × 1, cached prompt × 0.1, generated × 8.

## 2. Where the gain comes from: stuck sessions

Policies act only after 2 failed checks in a row. Only 8% (HumanEval+) to 14% (MBPP+) of sessions reach that point; the rest pass early and are untouched. The table below covers the stuck sessions only, with both benchmarks combined.

| Policy on a stuck session | Stuck sessions | Rescued | Rescue rate | Mean cost per stuck session |
| --- | --- | --- | --- | --- |
| keep (retry in the same context) | 66 | 8 | **12%** | 4,786 |
| stop | 64 | 6 | 9% | 2,555 |
| digest | 63 | 11 | 17% | 5,560 |
| drop | 66 | 17 | 26% | 4,371 |
| restart@4 | 63 | 20 | 32% | 3,031 |
| learn (bandit's choice) | 67 | 20 | 30% | 3,570 |
| **restart** | 64 | 22 | **34%** | 3,896 |

A fresh-context restart rescued about 3x as many stuck agents as retrying in the same context (34% vs 12%), at about 19% lower cost per stuck session.

## 3. Feature checks on the real engine

| Feature | Result |
| --- | --- |
| Chat Completions through the gateway | 9,000+ requests, all HTTP 200; 0 gateway errors, 0 upstream errors |
| Anthropic Messages API (vLLM `/v1/messages`) | Works: 120 sessions, 0 errors (keep 90%, restart 92.5%, stop 90%) |
| OpenAI Responses API (vLLM `/v1/responses`) | Works: 120 sessions, 0 errors (keep 92.5%, restart 90%, stop 90%) |
| Prefix cache kept after a restart | Cache hit rate 84% with restart vs 87% with keep (HumanEval+) |
| Restarts performed | 410 (restart 255, restart@4 155) |
| Prompt tokens removed by policies | 348,558 |
| Stop on loop or budget | 115 sessions stopped by the gateway without calling the engine |
| Guard | Turned `stop` off automatically after 61 learner updates (its success on stuck sessions was below keep's) |
| Outcome labels | 3,992 sessions with explicit outcomes; traffic rule labels agreed 100%; the learned labeler reached 99.92% |
| Two replicas + Redis, no session affinity | 120 sessions, 0 errors; both replicas show identical learner counts |
| Learner choices (learn arm) | Mostly restart@4 (30) and restart (21) of 67 stuck sessions; drop 10, keep 5, digest 1 |
| Replay (offline screen) | Ran on 3,595 logged sessions; flagged its own enforce-mode bias as designed |
| Overhead check | Gateway with no policy (keep) vs direct to vLLM: -0.6 pts HumanEval+ (n.s.), +1.1 pts MBPP+; that is about 1 point of run-to-run noise |

## 4. KV splice benchmark (7B on the same GPU)

The test context has 3k to 14k tokens of stale logs removed, leaving about 550 tokens; then 12 questions are asked about the kept facts.

| Removed tokens | Full re-prefill | KV splice + RoPE fix | Splice + recompute (83 tokens) | Accuracy: re-prefill / splice / splice+recompute |
| --- | --- | --- | --- | --- |
| 2,393 | 104 ms | **4.4 ms** | 37.8 ms | 100% / 100% / 100% |
| 6,020 | 106 ms | **4.0 ms** | 37.9 ms | 100% / 92% / 83% |
| 13,548 | 107 ms | **3.8 ms** | 38.0 ms | 100% / 100% / 100% |

The splice builds the edited cache about 25x faster than re-prefilling. Its accuracy matched in 2 of 3 settings. In the 6,020-token setting, selective recompute made things worse, not better (83%), and the 12-question sample is too small to settle this. Still open: investigate the recompute window, and test with more questions.

## 5. Caveats

- One seed, one 7B model, single-turn-style coding tasks: most tasks are solved on the first try, so policies touch only 8 to 14% of sessions. Gains on long-horizon agents (SWE-bench style) are untested.
- The Messages and Responses runs (40 tasks each) are too small to compare policies; they verify that the APIs work.
- `restart@4` means restart plus a stop budget of 4 failed checks.
- vLLM logged 3 harmless warnings from a capability probe ("SM 120 requires CUDA >= 12.8") while running fine on CUDA 13.0.

## Files in this folder

- `e2e_*.jsonl`: every session, one row each (task, policy, turns, tokens, cost, hidden-test result)
- `e2e_*_summary.json`: per-policy and paired statistics for each phase
- `learner.json`, `learner_replica_*.json`: learner state (the replica files show the shared Redis state)
- `gateway_report.json`: the gateway's own report at the end of the run
- `replay.json`: replay-screen output
- `kv_edit_demo.json`: KV splice benchmark
- `metrics.txt`: Prometheus metrics at the end of the run
- `smoke*.json`, `launch.json`: API smoke checks and run metadata

The run was made before the project was renamed, so `metrics.txt` uses the old metric prefix
`agentgate_` (now `unstall_`). The databases and raw logs are not published.

To reproduce, see [RESEARCH.md](../../RESEARCH.md).
