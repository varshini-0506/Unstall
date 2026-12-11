#!/bin/bash
# Runs ON the RunPod pod (started by remote/launch.py; never run it on the laptop).
#
# 1. installs pinned torch / transformers + the EvalPlus data loader
# 2. downloads the model, checks the GPU
# 3. runs the agent testbed on each benchmark in $BENCHES until the deadline
# 4. analyzes, packs results.tar.gz, and serves the results folder over the pod's HTTP proxy
#    under a secret path ($RUN_TOKEN) so the launcher can fetch them
# 5. terminates the pod itself: right after a grace period for the download, on any failure,
#    and at MAX_MINUTES no matter what (watchdog)
set -uo pipefail

MODEL=${MODEL:-Qwen/Qwen2.5-Coder-7B-Instruct}
BENCHES=${BENCHES:-"humanevalplus mbppplus"}
SEEDS=${SEEDS:-1}
MAX_MINUTES=${MAX_MINUTES:-150}
GRACE_MINUTES=${GRACE_MINUTES:-15}
RUN_TOKEN=${RUN_TOKEN:?RUN_TOKEN missing}
START=$(date +%s)
DEADLINE=$((START + (MAX_MINUTES - 12) * 60))     # leave time for analysis, packing, download

mkdir -p /srv/"$RUN_TOKEN"
OUT=/srv/$RUN_TOKEN
echo "<html></html>" > /srv/index.html              # no directory listing at the root
cd /srv && nohup python3 -m http.server 8000 > /dev/null 2>&1 &
exec > >(tee -a "$OUT/run.log") 2>&1

status() { printf '{"phase":"%s","msg":"%s","t":%s,"elapsed_s":%s}\n' "$1" "$2" "$(date +%s)" "$(( $(date +%s) - START ))" > "$OUT/status.json"; }

terminate() {
    echo "== $(date -u +%H:%M:%S) terminating pod ${RUNPOD_POD_ID:-?} ($1)"
    sync
    if command -v runpodctl > /dev/null && [ -n "${RUNPOD_POD_ID:-}" ]; then
        runpodctl remove pod "$RUNPOD_POD_ID"
    fi
    sleep 60; exit 0
}

( sleep $((MAX_MINUTES * 60)); echo "== watchdog: MAX_MINUTES=$MAX_MINUTES reached"; status capped "watchdog"; terminate watchdog ) &

fail() { echo "!! $1"; status error "$1"; sleep $((GRACE_MINUTES * 60 / 3)); terminate "error"; }

status setup "installing packages"
echo "== $(date -u) setup on $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader)"
python3 -m pip install -q --upgrade pip > /dev/null
python3 -m pip install -q "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu126 || fail "torch install failed"
python3 -m pip install -q "transformers==5.27.0" accelerate hf_transfer || fail "transformers install failed"
python3 -m pip install -q "evalplus==0.3.1" --no-deps && \
python3 -m pip install -q datasets wget appdirs tempdir multipledispatch || fail "evalplus install failed"
python3 -c "import torch; assert torch.cuda.is_available(); x=torch.ones(1024,1024,device='cuda'); print('cuda ok', torch.__version__, torch.cuda.get_device_name(0), float((x@x).sum()))" || fail "CUDA not usable"

status setup "downloading $MODEL"
export HF_HUB_ENABLE_HF_TRANSFER=1
python3 -c "from huggingface_hub import snapshot_download; snapshot_download('$MODEL', allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.py'])" \
    || fail "model download failed"

cd /app
export CACC_SANDBOX=lenient PYTHONUNBUFFERED=1
for B in $BENCHES; do
    if [ "$(date +%s)" -gt $((DEADLINE - 300)) ]; then echo "== skipping $B: deadline"; continue; fi
    status running "$B"
    echo "== $(date -u +%H:%M:%S) benchmark $B"
    python3 -m agentbench.runner --bench "$B" --model "$MODEL" --seeds "$SEEDS" --out "$OUT/$B.jsonl" \
        --deadline "$DEADLINE" || echo "!! runner exited with an error on $B"
    if [ -s "$OUT/$B.jsonl" ]; then
        python3 -m agentbench.analyze_v2 --inp "$OUT/$B.jsonl" --out "$OUT/${B}_summary.json" > /dev/null \
            || echo "!! analysis failed on $B"
    fi
done

status packing "packing results"
tar --force-local -czf "$OUT/results.tar.gz" -C "$OUT" --exclude results.tar.gz . 2>/dev/null
status done "results.tar.gz ready"
echo "== $(date -u +%H:%M:%S) done in $(( ($(date +%s) - START) / 60 )) min; waiting ${GRACE_MINUTES} min for the download"
sleep $((GRACE_MINUTES * 60))
terminate "grace period over"
