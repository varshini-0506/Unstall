# Running unstall in front of your engine

unstall is an OpenAI-compatible reverse proxy. Point agents at the gateway instead of the
engine; nothing in the engine changes.

```
agent ──HTTP──> unstall :9000 ──HTTP──> engine :8000 (vLLM / SGLang / TGI / llama.cpp / Ollama ...)
```

## What the gateway needs from the engine

| Need | Why | vLLM | SGLang | TGI | llama.cpp server | Ollama |
|---|---|---|---|---|---|---|
| `POST /v1/chat/completions` | the only rewritten route | yes | yes | yes (Messages API) | yes | yes |
| automatic prefix caching | a restart reuses the cached anchor (system prompt + task), so restarting costs almost nothing | on by default (V1); `--enable-prefix-caching` | on by default (RadixAttention) | on by default (v3+) | `--cache-reuse N` | slot reuse, partial |
| `usage` in responses | cost accounting | yes | yes | yes | yes | yes |
| `usage.prompt_tokens_details.cached_tokens` | cached-vs-uncached cost split, cache-hit metric | `--enable-prompt-tokens-details` | `--enable-cache-report` | no | no | no |
| `stream_options.include_usage` | usage on streamed requests | yes | yes | yes | yes | partial |

Without `cached_tokens` the gateway still works; cost then counts every prompt token as uncached
(set `w_cached = w_prefill`), or use `cost_metric = "latency"`.

## Recommended engine flags

vLLM:
```
vllm serve Qwen/Qwen2.5-Coder-7B-Instruct --port 8000 --enable-prefix-caching --enable-prompt-tokens-details
```
SGLang:
```
python -m sglang.launch_server --model-path Qwen/Qwen2.5-Coder-7B-Instruct --port 8000 --enable-cache-report
```

Then:
```
unstall serve --upstream http://127.0.0.1:8000 --port 9000 --mode shadow
```
Start in `shadow` mode: the gateway labels sessions, detects loops and records what it would do,
but forwards every request unchanged. Check `unstall report` and `/metrics`, then switch to
`enforce`.

## Session identity (important)

Policies are per agent session. Send `x-unstall-session: <stable id per agent run>` on every
request (or `metadata.session_id` in the body). Without it the gateway keys the session on the
system prompt + first user message, and two identical tasks running at the same time would share
state. Several gateway processes need session affinity on that header at the load balancer.

## Outcomes

The labeler infers success / failure from test and build output in tool results. If your harness
knows the real outcome (CI result, user accepted the change), report it; it always wins:
```
POST /unstall/v1/sessions/<id>/close  {"success": true}
```

## Agent compatibility notes

* Agents that resend their full history every turn (almost all) are supported; the restart cut is
  re-applied to each request and verified by a fingerprint of the cut-away prefix. If the agent
  compacts or rewrites its history, the cut is dropped and the session continues normally.
* Requests with the same session id but a different system prompt + task (title generation,
  summarisation side calls) are forwarded untouched.
* Agents that edit files: after a restart the files still contain earlier attempts' changes. With
  tools in the request the gateway adds a one-paragraph note saying so (`restart_note = "auto"`).
* Chat templates that reject two consecutive user messages: set `merge_consecutive_user = true`.
* The `stop` action answers without calling the engine: a final assistant message with no tool
  call, which ends the agent's loop. Use it only where ending a session early is acceptable.

## APIs

| Route | Policies | Notes |
|---|---|---|
| `/v1/chat/completions` | yes | stream + non-stream; token log-probs optionally captured (`capture_logprobs`) as a labeler feature and stripped from the reply |
| `/v1/messages` (Anthropic) | yes | tool_use / tool_result blocks understood; inserted notes are merged into the adjacent user turn |
| `/v1/responses` (OpenAI) | yes, for `input` lists | requests using `previous_response_id` / `conversation` keep history on the engine and pass through |
| everything else | passthrough | `/v1/models`, `/v1/completions`, `/v1/embeddings`, `/tokenize` ... |

## Labelling outcomes

1. Explicit outcome from your harness / CI (`POST /unstall/v1/sessions/<id>/close {"success": ...}`) always wins.
2. Otherwise the hybrid labeler: traffic rules (test / build verdicts, user reactions), and once
   `labeler_min_train` explicit outcomes exist, a logistic model on serving-side features (rule verdict,
   checks, failures, loop length, restarts, token log-probs). The model is used only while its
   prequential accuracy beats the rules. Uncertain sessions abstain: their cost counts, their outcome does not.

## Learning and the offline screen

Run in shadow mode with `log_requests = true` for a while, then
```
unstall replay --db unstall.db --apply http://gateway:9000
```
estimates from the unchanged sessions how `stop` and `keep@N` budgets would have done (those are
exactly derivable from the logs) and loads them as down-weighted learner priors. Policies that change
what the model sees (drop / digest / restart) cannot be estimated offline; the learner explores them
live, with the holdout and the guard protecting success.

## Several replicas

`state_backend = "redis"` (+ `redis_url`): sessions, per-session locks, learner counts, guard decisions
and labeler training records are shared, so requests of one session can land on any replica. With
`memory` (default), use one process, or session affinity on `x-unstall-session`. Helm chart:
`deploy/helm/unstall` (StatefulSet + optional Redis).

## Operations

* `GET /unstall/ui` dashboard; `GET /metrics` Prometheus; `unstall report`, `unstall export`.
* `rate_limit_rpm` / `rate_limit_burst` per API key, `max_inflight` engine requests per process.
* TLS: `ssl_certfile` / `ssl_keyfile`, or terminate at your ingress.
* Exact token counts for the "tokens removed" metric: `tokenizer = "<HF model id>"` (needs `transformers`).
* Restarts with agents that edit files: the response header `x-unstall-restart: <n>` marks a fresh
  start; a harness can reset its workspace (e.g. `git stash`) on it. Otherwise the gateway's note tells
  the model that earlier changes may still be in the files.

## In-engine KV editing (experimental, not used by the gateway)

The policies above cut only at points the engine's prefix cache already handles, so no engine
change is needed. Removing spans in the middle of a long context without a re-prefill needs access
to the engine's KV tensors. `unstall/kv/splice.py` has:

* the engine-neutral splice: gather kept positions + RoPE correction (Llama/Qwen/Mistral and GPT-J
  layouts, partial rotary, scaled RoPE)
* selective recompute (CacheBlend-style, one pass): the first tokens after each removed span are
  recomputed against the spliced cache with a custom attention mask, to recover accuracy on long contexts
* an adapter for HF transformers caches, benchmarked by `kvdemo/kv_edit_demo.py` (method E)

Not built: the adapters into vLLM's paged KV blocks (a KV connector) and SGLang's radix cache.
Those depend on each engine's internal, version-specific KV layout and must be developed against a
pinned engine version on a GPU; they are the next step once the splice accuracy is confirmed.
