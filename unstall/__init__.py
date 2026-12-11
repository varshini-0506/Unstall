"""unstall: a success-aware gateway for self-hosted LLM engines serving coding agents.

It sits between agents and any OpenAI-compatible engine (vLLM, SGLang, TGI, llama.cpp server,
Ollama, LMDeploy, TensorRT-LLM's OpenAI server). Per agent session it reads the traffic, infers
whether attempts are failing, detects failure loops, and applies a context policy once an agent is
stuck: keep / drop failed attempts / digest them / fresh restart / stop. A guarded bandit learns which
policy gives the most successful sessions per unit of engine compute, per workload segment, with a
holdout on the unchanged baseline.
"""
__version__ = "0.1.0a1"
