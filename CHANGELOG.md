# Changelog

All notable changes are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- LiveCodeBench benchmark: a task loader with stdin and LeetCode-style runners
  (`agentbench/lcb_tasks.py`), selected with `--bench lcb`.
- Benchmark results on LiveCodeBench in `benchmarks/livecodebench-2026-12-11`.
- Pod script options: `PHASES`, `CLIENT_ARGS`, `MAX_MODEL_LEN` and `GW_POLICIES`; the launcher
  passes extra settings with `--env KEY=VALUE`.

## [0.1.0a1] - 2026-12-11

First public alpha.

### Added

- OpenAI-compatible gateway for vLLM, SGLang, TGI, llama.cpp, Ollama and other engines, with
  `off`, `shadow` and `enforce` modes.
- Context policies for stuck agent sessions: `keep`, `drop`, `digest`, `restart`, `stop`, and
  failure budgets such as `restart@4`.
- A guarded Thompson-sampling learner that picks the policy per segment, with a holdout on
  `keep` and a guard that switches off policies that lower success.
- Hybrid outcome labelling: explicit outcomes, traffic rules, and a learned labeler.
- OpenAI Chat Completions, Anthropic Messages and OpenAI Responses APIs, streaming and
  non-streaming.
- Redis state backend for replicas; Prometheus metrics; `/unstall/ui` dashboard; `report`,
  `export`, `replay` and `check-config` commands; API keys, rate limits, in-flight caps and TLS.
- Dockerfile, docker-compose file and Helm chart.
- Experimental `unstall.kv`: a KV-cache splice with RoPE correction and selective recompute.
- Benchmark on vLLM 0.35.0 with Qwen2.5-Coder-7B-Instruct (HumanEval+ and MBPP+).
