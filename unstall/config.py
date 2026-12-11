"""Configuration: defaults < TOML file < environment variables (UNSTALL_<FIELD>)."""
from __future__ import annotations

import dataclasses
import os
import tomllib
from dataclasses import dataclass, field

POLICIES = ("keep", "drop", "digest", "restart", "stop")


@dataclass
class Config:
    # ---- network
    upstream_url: str = "http://127.0.0.1:8000"     # the engine's OpenAI-compatible server (no /v1)
    upstream_api_key: str = ""                      # sent as Bearer to the engine if set
    host: str = "0.0.0.0"
    port: int = 9000
    api_keys: list[str] = field(default_factory=list)   # if set, clients must send one as Bearer
    request_timeout_s: float = 600.0
    connect_timeout_s: float = 10.0
    max_body_mb: float = 32.0
    max_connections: int = 512

    # ---- behaviour
    mode: str = "enforce"            # off | shadow (decide + log, never change requests) | enforce
    policies: list[str] = field(default_factory=lambda: ["keep", "drop", "digest", "restart", "restart@4"])
    holdout_policy: str = "keep"
    fork_after_failures: int = 2     # consecutive failed checks before a policy is applied
    loop_min_repeats: int = 3        # same failure N times = loop (used by `stop` and in metrics)
    restart_every_failures: int = 1  # after the first restart, restart again after this many failed checks
    restart_temperature: float = 1.0 # sampling temperature after a restart (0 = leave the client's value)
    restart_note: str = "auto"       # auto (note only if the request has tools) | always | never
    stop_message: str = ("I am stopping here: the last {n} attempts failed and the approach is not "
                         "converging (last failure: {sig}). This needs a different plan or human input.")
    merge_consecutive_user: bool = False  # for chat templates that need strict user/assistant alternation
    session_header: str = "x-unstall-session"
    segment_by: str = "model"        # model | model+tools | header (x-unstall-segment) | none
    allow_force_policy: bool = False # honour x-unstall-policy (A/B tests, evaluation only)
    trust_client_outcome: bool = True  # accept POST /unstall/v1/sessions/{id}/outcome

    # ---- learner
    holdout_share: float = 0.1
    epsilon: float = 0.03
    guard_p: float = 0.9
    min_n_guard: int = 20
    learner_seed: int = 0
    min_label_confidence: float = 0.6  # below this the labeler abstains: cost counts, outcome does not
    hybrid_labeler: bool = True      # learn a model from explicit outcomes; use it where it beats the rules
    labeler_min_train: int = 50
    labeler_lr: float = 0.3
    labeler_l2: float = 0.01
    labeler_abstain_band: list[float] = field(default_factory=lambda: [0.35, 0.65])
    capture_logprobs: bool = False   # ask the engine for token log-probs (chat API) as a labeler feature

    # ---- cost model (engine compute proxy, in "token units")
    cost_metric: str = "tokens"      # tokens | latency
    w_prefill: float = 1.0           # per uncached prompt token
    w_cached: float = 0.1            # per cached prompt token (engine reports prompt_tokens_details)
    w_decode: float = 8.0            # per generated token (decode is ~memory-bound, far costlier/token)

    # ---- protection
    rate_limit_rpm: float = 0.0      # per API key (or client IP without keys), requests / minute; 0 = off
    rate_limit_burst: int = 60
    max_inflight: int = 0            # concurrent engine requests through this process; 0 = no limit
    ssl_certfile: str = ""           # serve HTTPS directly (else terminate TLS at a reverse proxy)
    ssl_keyfile: str = ""

    # ---- shared state for several gateway replicas
    state_backend: str = "memory"    # memory (one process; use session affinity) | redis
    redis_url: str = "redis://127.0.0.1:6379/0"
    redis_prefix: str = "unstall"
    learner_sync_s: float = 2.0      # how often a replica pulls the shared learner state

    # ---- exact token counts for the "removed tokens" metric (optional; else chars / 4)
    tokenizer: str = ""              # HF tokenizer name / path; needs `transformers` installed

    # ---- sessions and storage
    session_idle_s: float = 900.0    # a session closes (and is labelled) after this much silence
    max_sessions: int = 50000        # in-memory cap; least recently used are closed first
    sweep_every_s: float = 15.0
    store_path: str = "unstall.db" # SQLite; ":memory:" for none
    log_requests: bool = False       # per-request rows in the store (sizes, policy, usage, latency)
    log_level: str = "INFO"

    @classmethod
    def load(cls, path: str | None = None, env: dict | None = None) -> "Config":
        env = os.environ if env is None else env
        data: dict = {}
        path = path or env.get("UNSTALL_CONFIG")
        if path:
            with open(path, "rb") as f:
                data = tomllib.load(f)
            data = data.get("unstall", data)
        cfg = cls()
        names = {f.name: f for f in dataclasses.fields(cls)}
        for k, v in data.items():
            if k not in names:
                raise ValueError(f"unknown config key: {k}")
            setattr(cfg, k, v)
        for k, f in names.items():
            raw = env.get("UNSTALL_" + k.upper())
            if raw is None:
                continue
            cur = getattr(cfg, k)
            if isinstance(cur, bool):
                val = raw.strip().lower() in ("1", "true", "yes", "on")
            elif isinstance(cur, int):
                val = int(raw)
            elif isinstance(cur, float):
                val = float(raw)
            elif isinstance(cur, list):
                val = [x.strip() for x in raw.split(",") if x.strip()]
            else:
                val = raw
            setattr(cfg, k, val)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        from unstall.policies import parse_policy
        if self.mode not in ("off", "shadow", "enforce"):
            raise ValueError(f"mode must be off|shadow|enforce, not {self.mode!r}")
        for p in self.policies + [self.holdout_policy]:
            parse_policy(p)
        if self.holdout_policy not in self.policies:
            self.policies = [self.holdout_policy] + list(self.policies)
        if self.segment_by not in ("model", "model+tools", "header", "none"):
            raise ValueError("segment_by must be model|model+tools|header|none")
        if self.restart_note not in ("auto", "always", "never"):
            raise ValueError("restart_note must be auto|always|never")
        if self.cost_metric not in ("tokens", "latency"):
            raise ValueError("cost_metric must be tokens|latency")
        if self.state_backend not in ("memory", "redis"):
            raise ValueError("state_backend must be memory|redis")
        if len(self.labeler_abstain_band) != 2 or not 0 <= self.labeler_abstain_band[0] <= self.labeler_abstain_band[1] <= 1:
            raise ValueError("labeler_abstain_band must be [low, high] within [0, 1]")
        self.labeler_abstain_band = [float(x) for x in self.labeler_abstain_band]
        if self.fork_after_failures < 1:
            raise ValueError("fork_after_failures must be >= 1")
        self.upstream_url = self.upstream_url.rstrip("/")
        if self.upstream_url.endswith("/v1"):
            self.upstream_url = self.upstream_url[:-3]
