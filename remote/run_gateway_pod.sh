#!/bin/bash
# Runs ON the RunPod pod (started by `python remote/launch.py --script gateway`; never on the laptop).
#
# End-to-end test of unstall in front of a real vLLM engine:
#   vLLM (prefix caching + cached-token reporting) on :8100, unstall on :9000
#   phase 1  A/B on HumanEval+ over the chat API: direct, each policy forced, learner (24 concurrent agents)
#   phase 2  Anthropic Messages and OpenAI Responses APIs through the gateway (if vLLM serves them)
#   phase 3  two gateway replicas sharing state in Redis, requests round-robined (no affinity)
#   phase 4  MBPP+ A/B with the remaining time
#   phase 5  `unstall replay` on the logged sessions (offline screen -> priors)
#   phase 6  KV splice benchmark (drop + RoPE fix, + selective recompute) after stopping vLLM
#   results + logs served on :8000 under /$RUN_TOKEN, then the pod terminates itself
#
# REHEARSAL=1 runs the same script on any machine without a GPU: no installs, the CPU mock engine
# (e2e/mock_engine.py) instead of vLLM, an in-process Redis (fakeredis) instead of redis-server, toy
# tasks, no KV phase, no pod termination. Use it to catch script bugs before paying for a pod:
#   REHEARSAL=1 RUN_TOKEN=x SRV=/tmp/srv APP=$PWD PY=.venv/Scripts/python MAX_MINUTES=30 GRACE_MINUTES=0 \
#       bash remote/run_gateway_pod.sh
set -uo pipefail
REHEARSAL=${REHEARSAL:-0}
PY=${PY:-python3}
SRV=${SRV:-/srv}
APP=${APP:-/app}
RESULTS_PORT=${RESULTS_PORT:-8000}
[ "$REHEARSAL" = 1 ] && { MODEL=${MODEL:-mock-coder}; BENCHES=${BENCHES:-toy}; }

MODEL=${MODEL:-Qwen/Qwen2.5-Coder-7B-Instruct}
BENCHES=${BENCHES:-"humanevalplus mbppplus"}
ARMS=${ARMS:-"direct,keep,drop,digest,restart,restart@4,stop,learn"}
SEEDS=${SEEDS:-1}
CONCURRENCY=${CONCURRENCY:-24}
PHASES=${PHASES:-"1 2 3 4 5 6"}            # e.g. "1 5": main A/B + replay only
CLIENT_ARGS=${CLIENT_ARGS:-}               # extra agent_client flags for the main A/B (phases 1 and 4)
MAX_MODEL_LEN=${MAX_MODEL_LEN:-16384}
GW_POLICIES=${GW_POLICIES:-"keep,drop,digest,restart,restart@4,stop"}
VLLM_VERSION=${VLLM_VERSION:-}
MAX_MINUTES=${MAX_MINUTES:-150}
GRACE_MINUTES=${GRACE_MINUTES:-15}
RUN_TOKEN=${RUN_TOKEN:?RUN_TOKEN missing}
START=$(date +%s)
DEADLINE=$((START + (MAX_MINUTES - 12) * 60))

mkdir -p "$SRV/$RUN_TOKEN"
OUT=$SRV/$RUN_TOKEN
echo "<html></html>" > "$SRV/index.html"
(cd "$SRV" && exec "$PY" -m http.server "$RESULTS_PORT" > /dev/null 2>&1) &
exec > >(tee -a "$OUT/run.log") 2>&1

status() { printf '{"phase":"%s","msg":"%s","t":%s,"elapsed_s":%s}\n' "$1" "$2" "$(date +%s)" "$(( $(date +%s) - START ))" > "$OUT/status.json"; }
PIDS=()
stop_all() { for p in "${PIDS[@]}"; do kill "$p" 2> /dev/null; done; }
terminate() {
    echo "== $(date -u +%H:%M:%S) terminating pod ${RUNPOD_POD_ID:-?} ($1)"
    stop_all
    if [ "$REHEARSAL" = 1 ]; then kill $(jobs -p) 2> /dev/null; exit 0; fi
    sync
    if command -v runpodctl > /dev/null && [ -n "${RUNPOD_POD_ID:-}" ]; then runpodctl remove pod "$RUNPOD_POD_ID"; fi
    sleep 60; exit 0
}
( sleep $((MAX_MINUTES * 60)); echo "== watchdog: MAX_MINUTES=$MAX_MINUTES reached"; status capped "watchdog"; terminate watchdog ) &
fail() { echo "!! $1"; status error "$1"; cp /tmp/vllm.log /tmp/unstall.log "$OUT/" 2>/dev/null; sleep $((GRACE_MINUTES * 60 / 3)); terminate "error"; }
has_phase() { [[ " $PHASES " == *" $1 "* ]]; }
wait_http() {  # url, seconds, name
    for _ in $(seq 1 $(($2 / 5))); do curl -sf "$1" > /dev/null && return 0; sleep 5; done
    fail "$3 did not come up within $2 s"
}

export PYTHONPATH="$APP" CACC_SANDBOX=lenient PYTHONUNBUFFERED=1
cd "$APP"
if [ "$REHEARSAL" = 1 ]; then
    status setup "rehearsal: mock engine"
    nohup "$PY" -m e2e.mock_engine --port 8100 > /tmp/vllm.log 2>&1 &
    PIDS+=($!)
    wait_http http://127.0.0.1:8100/health 60 "mock engine"
else
    # 1) Is this host's GPU usable at all? The image's own torch, before anything is installed. A failure
    #    here is the machine, not our code: report "bad host" at once so the launcher tries another pod.
    status setup "checking the GPU"
    echo "== $(date -u) host: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
    nvidia-smi | head -4 | tail -1
    # init only: the image's torch may predate the GPU (e.g. Blackwell) and have no kernels for it, but it can
    # still start CUDA and name the card; a host that cannot do that is broken.
    gpu_init_ok() { timeout 180 "$PY" -c "import torch; torch.cuda.init(); print('$1: torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0), 'cc', torch.cuda.get_device_capability(0))"; }
    gpu_ok() { timeout 180 "$PY" -c "import torch; x = torch.ones(1024, device='cuda'); assert float(x.sum()) == 1024; print('$1: torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))"; }
    if ! gpu_init_ok "GPU check"; then
        ls -l /dev/nvidia* 2>&1 | head; status error "bad host: CUDA unusable before any install"
        sleep 60; terminate "bad host"
    fi

    # 2) vLLM. Its torch must match this host's driver; if the newest release does not start CUDA, fall
    #    back to a pinned release built for CUDA 12.8 (works with drivers >= 570).
    status setup "installing vLLM"
    "$PY" -m pip install -q --upgrade pip > /dev/null
    "$PY" -m pip install -q "vllm${VLLM_VERSION:+==$VLLM_VERSION}" || fail "vllm install failed"
    if ! gpu_ok "after vLLM install"; then
        echo "!! the installed torch cannot use this driver; installing vllm==${VLLM_FALLBACK:-0.10.1.1}"
        "$PY" -m pip show torch 2> /dev/null | head -2
        "$PY" -m pip install -q "vllm==${VLLM_FALLBACK:-0.10.1.1}" || fail "fallback vllm install failed"
        gpu_ok "after fallback install" || fail "CUDA unusable even with the fallback vLLM"
    fi
    "$PY" -m pip install -q "starlette>=0.37" "uvicorn[standard]>=0.30" "httpx>=0.27" "redis>=5" || fail "gateway deps failed"
    "$PY" -m pip install -q "evalplus==0.3.1" --no-deps && \
    "$PY" -m pip install -q wget appdirs tempdir multipledispatch || fail "evalplus install failed"
    "$PY" -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)" || fail "vllm import failed"

    case " $BENCHES " in *" lcb "*)       # fetch LiveCodeBench while vLLM loads (no GPU time spent waiting)
        ( "$PY" -c "from agentbench.lcb_tasks import _download; [_download(f) for f in '${LCB_FILES:-test6.jsonl}'.split(',')]" \
            > /tmp/lcb_download.log 2>&1 || echo "!! LiveCodeBench download failed" ) &
        LCB_PID=$! ;;
    esac
    status setup "starting vLLM with $MODEL"
    export HF_HUB_ENABLE_HF_TRANSFER=0
    nohup vllm serve "$MODEL" --port 8100 --enable-prefix-caching --enable-prompt-tokens-details \
        --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization 0.90 > /tmp/vllm.log 2>&1 &
    PIDS+=($!); ENGINE_PID=$!
    wait_http http://127.0.0.1:8100/health 1200 "vLLM"
fi
echo "== engine up after $(( ($(date +%s) - START) / 60 )) min"

status setup "starting unstall"
UNSTALL_MODE=enforce UNSTALL_ALLOW_FORCE_POLICY=true UNSTALL_LOG_REQUESTS=true UNSTALL_CAPTURE_LOGPROBS=true \
UNSTALL_POLICIES="$GW_POLICIES" UNSTALL_MIN_N_GUARD=10 \
UNSTALL_STORE_PATH="$OUT/unstall.db" \
    nohup "$PY" -m unstall serve --upstream http://127.0.0.1:8100 --port 9000 > /tmp/unstall.log 2>&1 &
PIDS+=($!)
wait_http http://127.0.0.1:9000/readyz 120 "unstall"

# one request through the gateway and one direct, to fail fast on API mismatches
curl -sf http://127.0.0.1:9000/v1/chat/completions -H 'content-type: application/json' \
    -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Say OK\"}],\"max_tokens\":4}" \
    > "$OUT/smoke.json" || fail "smoke request through the gateway failed"
echo "== smoke: $(head -c 300 "$OUT/smoke.json")"

left_min() { echo $(( (DEADLINE - $(date +%s)) / 60 )); }
GW1=http://127.0.0.1:9000
run_e2e() {  # bench, api, arms, out, extra args...
    local B=$1 API=$2 A=$3 O=$4; shift 4
    "$PY" -m e2e.agent_client --gateway "${GW:-$GW1}" --engine http://127.0.0.1:8100 --model "$MODEL" \
        --bench "$B" --api "$API" --arms "$A" --seeds "$SEEDS" --concurrency "$CONCURRENCY" --deadline "$DEADLINE" \
        --out "$OUT/$O.jsonl" "$@" || echo "!! client exited with an error ($O)"
    [ -s "$OUT/$O.jsonl" ] && "$PY" -m e2e.report --inp "$OUT/$O.jsonl" --out "$OUT/${O}_summary.json" > /dev/null
}

# ---- phase 1: main A/B on HumanEval+ (chat API), every arm
FIRST=${BENCHES%% *}
status running "phase 1: $FIRST, arms $ARMS"
echo "== $(date -u +%H:%M:%S) phase 1: e2e on $FIRST"
[ -n "${LCB_PID:-}" ] && wait "$LCB_PID"   # the LiveCodeBench download started while vLLM was loading
run_e2e "$FIRST" chat "$ARMS" "e2e_$FIRST" $CLIENT_ARGS

# ---- phase 2: the other two APIs through the gateway (skipped if the engine lacks the route)
for API in messages responses; do
    has_phase 2 || continue
    [ "$(left_min)" -lt 25 ] && { echo "== skipping $API: deadline"; continue; }
    if [ "$API" = messages ]; then
        BODY="{\"model\":\"$MODEL\",\"max_tokens\":8,\"messages\":[{\"role\":\"user\",\"content\":\"Say OK\"}]}"
        ROUTE=/v1/messages
    else
        BODY="{\"model\":\"$MODEL\",\"max_output_tokens\":16,\"input\":[{\"role\":\"user\",\"content\":\"Say OK\"}]}"
        ROUTE=/v1/responses
    fi
    code=$(curl -s -o "$OUT/smoke_$API.json" -w '%{http_code}' "$GW1$ROUTE" -H 'content-type: application/json' -d "$BODY")
    echo "== smoke $API: HTTP $code $(head -c 200 "$OUT/smoke_$API.json")"
    if [ "$code" = 200 ]; then
        status running "phase 2: $API API"
        run_e2e "$FIRST" "$API" "keep,restart,stop" "e2e_api_$API" --limit 40
    fi
done

# ---- phase 3: two gateway replicas sharing state through Redis, no session affinity
if has_phase 3 && [ "$(left_min)" -gt 25 ]; then
    status running "phase 3: two replicas + redis"
    REDIS_OK=0
    if [ "$REHEARSAL" = 1 ]; then
        nohup "$PY" -c "from fakeredis import TcpFakeServer; TcpFakeServer(('127.0.0.1', 6379), server_type='redis').serve_forever()" \
            > /tmp/redis.log 2>&1 &
        PIDS+=($!); sleep 2; REDIS_OK=1
    else
        (apt-get update -qq && apt-get install -y -qq redis-server) > /tmp/apt.log 2>&1 || echo "!! redis install failed"
        command -v redis-server > /dev/null && redis-server --port 6379 --daemonize yes --save "" --appendonly no && REDIS_OK=1
    fi
    if [ $REDIS_OK = 1 ]; then
        for P in 9001 9002; do
            UNSTALL_MODE=enforce UNSTALL_ALLOW_FORCE_POLICY=true UNSTALL_STATE_BACKEND=redis \
            UNSTALL_REDIS_URL=redis://127.0.0.1:6379/0 UNSTALL_POLICIES="keep,drop,digest,restart,restart@4,stop" \
            UNSTALL_STORE_PATH="$OUT/unstall_replica_$P.db" UNSTALL_MIN_N_GUARD=10 \
                nohup "$PY" -m unstall serve --upstream http://127.0.0.1:8100 --port $P > /tmp/unstall_$P.log 2>&1 &
            PIDS+=($!)
        done
        ok=0; for _ in $(seq 1 24); do curl -sf http://127.0.0.1:9001/readyz > /dev/null && curl -sf http://127.0.0.1:9002/readyz > /dev/null && { ok=1; break; }; sleep 5; done
        [ $ok = 1 ] || echo "!! replicas did not come up (see unstall_900*.log)"
        [ $ok = 1 ] && GW=http://127.0.0.1:9001,http://127.0.0.1:9002 run_e2e "$FIRST" chat "restart,learn" "e2e_replicas" --limit 60
        sleep 5                                                         # let both replicas sync
        curl -s http://127.0.0.1:9001/unstall/v1/learner > "$OUT/learner_replica_9001.json"
        curl -s http://127.0.0.1:9002/unstall/v1/learner > "$OUT/learner_replica_9002.json"
        cp /tmp/unstall_900[12].log "$OUT/" 2>/dev/null
    fi
fi

# ---- phase 4: remaining benchmarks (fills the time budget)
for B in ${BENCHES#* }; do
    has_phase 4 || continue
    [ "$B" = "$FIRST" ] && continue
    [ "$(left_min)" -lt 35 ] && { echo "== skipping $B: deadline"; continue; }
    status running "phase 4: $B"
    echo "== $(date -u +%H:%M:%S) e2e on $B"
    DEADLINE_SAVE=$DEADLINE; DEADLINE=$((DEADLINE - 18 * 60))      # keep time for the KV benchmark
    run_e2e "$B" chat "$ARMS" "e2e_$B" $CLIENT_ARGS
    DEADLINE=$DEADLINE_SAVE
done

# ---- phase 5: offline replay of the logged unchanged sessions -> priors (exercises `unstall replay`)
has_phase 5 && UNSTALL_POLICIES="$GW_POLICIES,keep@3,keep@4" "$PY" -m unstall replay --db "$OUT/unstall.db" > "$OUT/replay.json" 2>&1 || echo "!! replay failed"

# ---- phase 6: KV splice benchmark on the same GPU (vLLM stopped first)
if has_phase 6 && [ "$REHEARSAL" != 1 ] && [ "$(left_min)" -gt 8 ]; then
    status running "phase 6: KV splice benchmark"
    kill "${ENGINE_PID:-0}" 2> /dev/null; pkill -f "vllm serve"; sleep 20
    timeout $(( $(left_min) * 60 - 120 )) "$PY" kvdemo/kv_edit_demo.py --model "$MODEL" --units 8 20 45 \
        --questions 30 --out "$OUT/kv_edit_demo.json" > "$OUT/kv_edit_demo.log" 2>&1 || echo "!! KV benchmark failed"
fi

status packing "packing results"
curl -s http://127.0.0.1:9000/metrics > "$OUT/metrics.txt"
curl -s http://127.0.0.1:9000/unstall/v1/learner > "$OUT/learner.json"
"$PY" -m unstall report --db "$OUT/unstall.db" > "$OUT/gateway_report.json" 2>/dev/null
ls "$OUT"/e2e_*plus.jsonl > /dev/null 2>&1 && "$PY" -m e2e.report --inp "$OUT"/e2e_*plus.jsonl --out "$OUT/e2e_summary.json" > /dev/null
cp /tmp/vllm.log /tmp/unstall.log "$OUT/" 2>/dev/null
stop_all
tar --force-local -czf "$OUT/results.tar.gz" -C "$OUT" --exclude results.tar.gz . 2>/dev/null
status done "results.tar.gz ready"
echo "== $(date -u +%H:%M:%S) done in $(( ($(date +%s) - START) / 60 )) min; waiting ${GRACE_MINUTES} min for the download"
sleep $((GRACE_MINUTES * 60))
terminate "grace period over"
