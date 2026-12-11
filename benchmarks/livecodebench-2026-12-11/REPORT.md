# Unstall on LiveCodeBench: RunPod results, 11 Dec 2026

**Setup.** The run used one Secure Cloud NVIDIA RTX PRO 4000 Blackwell (24 GB), with vLLM 0.35.0
(PyTorch 2.14, CUDA 13.0) serving Qwen/Qwen2.5-Coder-7B-Instruct with prefix caching. Unstall ran
in enforce mode in front of it.

**Tasks.** 95 LiveCodeBench problems (easy and medium, released January–April 2025, after the
model's release): 52 AtCoder stdin/stdout programs and 43 LeetCode `class Solution` methods.

**Agents.** 24 concurrent agents, 2 seeds. Each agent writes a solution, runs the public examples,
sees the failures, and retries, for up to 10 turns. Success means passing every public and
private test (30–40 per problem), which the agent never sees.

**Arms.**
- `keep`: retry in the same context (the baseline).
- `restart`: a fresh context.
- `restart@4`: restart, then stop after 4 failed checks.
- `learn`: Unstall's learner chooses among keep, drop, digest, restart and restart@4.

**Run.** 31 minutes of pod time, $0.30, 760 sessions, 4,324 requests, all HTTP 200, 0 errors.

## 1. Headline

| Arm | Success | vs keep (95% CI) | Cost per success vs keep (95% CI) | Latency per success |
| --- | --- | --- | --- | --- |
| keep (baseline) | 37.9% | | | 121 s |
| **restart** | **48.4%** | **+10.5 pts** [+5.8, +15.8] | **−41.9%** [−50.8, −32.4] | 77 s |
| learn (default) | 43.7% | **+5.8 pts** [+2.1, +10.0] | **−36.8%** [−46.1, −26.3] | 81 s |
| restart@4 | 40.5% | +2.6 pts [−1.1, +6.3] | **−63.5%** [−68.1, −58.4] | 47 s |

The CIs are paired bootstrap intervals over (task, seed) pairs, 190 per arm. Cost is weighted
tokens: uncached prompt × 1, cached prompt × 0.1, generated × 8. Latency per success is the total
request time of all sessions divided by the number of successes.

**A fresh context solved 28% more problems at 42% lower cost per solved problem.**

## 2. It holds across every split

| Split | keep | restart | restart@4 | learn |
| --- | --- | --- | --- | --- |
| Seed 0 | 34.7% | 43.2% | 34.7% | 41.1% |
| Seed 1 | 41.1% | 53.7% | 46.3% | 46.3% |
| Easy (86 sessions per arm) | 69.8% | 86.0% | 73.3% | 77.9% |
| Medium (104 sessions per arm) | 11.5% | 17.3% | 13.5% | 15.4% |
| AtCoder, stdin (104) | 49.0% | 57.7% | 52.9% | 54.8% |
| LeetCode, functional (86) | 24.4% | 37.2% | 25.6% | 30.2% |

Head to head on the same task and seed, restart solved 22 problems that keep failed, and keep
solved 2 that restart failed.

## 3. Stuck sessions

The policies act only after 2 failed checks in a row. On this benchmark that happened in 62–64%
of sessions, against 8–14% on HumanEval+ and MBPP+.

| Arm | Stuck sessions | Rescued | Rescue rate | Mean turns |
| --- | --- | --- | --- | --- |
| keep | 121 | 9 | 7% | 9.6 |
| restart@4 | 118 | 14 | 12% | 4.7 |
| learn | 119 | 22 | 18% | 7.7 |
| **restart** | 121 | **32** | **26%** | 7.7 |

Retrying in the same context almost never recovers: 9 of 121. A fresh context recovered 32, or
3.6× as many.

## 4. The learner

With no prior knowledge, the learner chose **restart** for 78 of the 119 stuck sessions it handled.
Its estimates of success on stuck sessions were:

| Policy | Sessions | Estimated success |
| --- | --- | --- |
| restart | 199 | 45% |
| drop | 10 | 25% |
| digest | 6 | 25% |
| restart@4 | 133 | 20% |
| keep | 131 | 8% |

It finished 4.7 points behind always-restart. It spends some sessions exploring the other
policies, and 10% of stuck sessions always get `keep` as a holdout, so there is always a baseline.
The guard switched nothing off, since no policy was worse than keep. The outcome labels matched
the true results 100% of the time (760 explicit outcomes).

## 5. Caveats

- **One model and one benchmark, with 2 seeds.** The effect is consistent across seeds, difficulty
  levels and platforms, but other models and agent types still need testing.
- **Restarted agents pass the examples without solving the problem more often.** Solutions that
  passed the public examples but failed the hidden tests: restart 33, keep 7. A fresh attempt
  aims at the examples it is shown. Success above counts only hidden-test passes, so this is
  already reflected in the results.
- **`restart@4` trades success for cost.** It ends sessions after 4 failed checks. Use it where
  GPU cost matters more than the last few rescues.
- **These are coding contest problems, not repository-scale work.** SWE-bench-style tasks are the
  next test.
- **Hard problems were excluded.** A 7B model solves almost none of them.

## Files in this folder

- `e2e_lcb.jsonl`: every session, one row each (task id, difficulty, arm, policy, turns,
  tokens, cost, result). Problem text is not included.
- `e2e_lcb_summary.json`: per-arm and paired statistics.
- `learner.json`: learner state at the end of the run.
- `replay.json`: replay-screen output.
- `gateway_report.json`, `metrics.txt`: the gateway's own report and Prometheus metrics.
- `launch.json`, `smoke.json`: run metadata and the smoke check.

Problems come from [LiveCodeBench](https://livecodebench.github.io) (`code_generation_lite`,
file `test6.jsonl`). To reproduce, see [RESEARCH.md](../../RESEARCH.md).
