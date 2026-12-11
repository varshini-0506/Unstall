"""Launch the agent testbed on a RunPod GPU pod, watch it, fetch results, and terminate the pod.

Run on the laptop (no GPU needed). The RunPod API key is read from the RUNPOD_API_KEY environment
variable or from ~/.runpod/api_key; it is never printed, logged or put in a URL.

    python remote/launch.py --dry-run          # show the plan and the request (no key needed)
    python remote/launch.py --prices           # live prices of the candidate GPUs
    python remote/launch.py                    # launch (budget cap 1.9 USD by default)

Budget safety, three layers:
  * the pod's own watchdog terminates it at MAX_MINUTES (computed from the price and --max-usd)
  * this launcher terminates it when the spend estimate reaches --max-usd, or if the pod is not
    reachable within --startup-minutes, or on Ctrl-C / any error
  * the pod terminates itself GRACE minutes after finishing, even if this launcher is gone
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import secrets
import sys
import tarfile
import time

import httpx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GQL = "https://api.runpod.io/graphql"
IMAGE = "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04"
# 24 GB+ cards that fit Qwen2.5-Coder-7B in fp16, fastest per dollar first
CANDIDATES = ["NVIDIA GeForce RTX 3090", "NVIDIA RTX A5000", "NVIDIA RTX A6000", "NVIDIA GeForce RTX 4090",
              "NVIDIA L4", "NVIDIA L40S", "NVIDIA RTX PRO 4000 Blackwell"]   # best decode bandwidth per dollar first (7B decode is memory-bound)
CHUNK = 16000           # base64 characters per environment variable
SETUP_MIN = 12          # install + model download + load, before the first task
_CORE = ["cacc/__init__.py", "cacc/outcome.py", "cacc/condenser.py", "cacc/probe.py", "cacc/bandit.py",
         "unstall/__init__.py", "unstall/outcome.py", "unstall/condenser.py", "unstall/bandit.py",
         "agentbench/__init__.py", "agentbench/tasks.py", "agentbench/sandbox.py", "agentbench/harness.py",
         "agentbench/evalplus_tasks.py", "agentbench/lcb_tasks.py"]
SCRIPTS = {
    # in-process testbed (HF transformers engine, policies forked inside one process)
    "testbed": _CORE + ["agentbench/runner.py", "agentbench/analyze_v2.py", "remote/run_pod.sh"],
    # production path: vLLM engine + unstall gateway + concurrent agent client over HTTP
    "gateway": _CORE + ["unstall/__main__.py", "unstall/config.py",
                        "unstall/messages.py", "unstall/formats.py", "unstall/policies.py",
                        "unstall/labeler.py", "unstall/learner.py", "unstall/state.py", "unstall/store.py",
                        "unstall/metrics.py", "unstall/gateway.py", "unstall/server.py",
                        "unstall/kv/__init__.py", "unstall/kv/splice.py", "kvdemo/kv_edit_demo.py",
                        "e2e/__init__.py", "e2e/agent_client.py", "e2e/report.py", "remote/run_gateway_pod.sh"],
}
SCRIPT_FILE = {"testbed": "run_pod.sh", "gateway": "run_gateway_pod.sh"}
RESULT_FILES = {"testbed": ["humanevalplus.jsonl", "mbppplus.jsonl"],
                "gateway": ["e2e_lcb.jsonl", "e2e_lcb_summary.json", "learner.json", "e2e_humanevalplus.jsonl", "e2e_mbppplus.jsonl", "e2e_api_messages.jsonl",
                            "e2e_api_responses.jsonl", "e2e_replicas.jsonl", "kv_edit_demo.json", "unstall.db",
                            "vllm.log", "unstall.log"]}


def pack_code(script: str = "testbed") -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:xz", preset=9) as tar:
        for rel in SCRIPTS[script]:
            data = open(os.path.join(ROOT, rel), "rb").read()
            if rel.endswith(".sh"):
                data = data.replace(b"\r\n", b"\n")   # Windows line endings break bash on the pod
            info = tarfile.TarInfo(rel)
            info.size, info.mode, info.mtime = len(data), 0o755, int(time.time())
            tar.addfile(info, io.BytesIO(data))
    return base64.b64encode(buf.getvalue()).decode()


class RunPod:
    def __init__(self, key: str):
        self.c = httpx.Client(timeout=60, headers={"Authorization": f"Bearer {key}",
                                                   "Content-Type": "application/json"})

    def q(self, query: str, variables: dict | None = None) -> dict:
        r = self.c.post(GQL, json={"query": query, "variables": variables or {}})
        r.raise_for_status()
        d = r.json()
        if d.get("errors"):
            raise RuntimeError("; ".join(e.get("message", "?") for e in d["errors"]))
        return d["data"]

    def prices(self) -> list[dict]:
        d = self.q("query { gpuTypes { id displayName memoryInGb securePrice communityPrice } }")
        return [g for g in d["gpuTypes"] if g["id"] in CANDIDATES]

    def create(self, gpu: str, cloud: str, env: dict, name: str) -> dict:
        # The web server starts first (so the launcher can tell "container up" from "image still pulling"),
        # then the code is reassembled from CODE_B64_0..N-1 (small env values) and every step is logged
        # to boot.txt, which the launcher prints.
        boot = ("bash -c 'mkdir -p /app /srv/$RUN_TOKEN && cd /srv && (python3 -m http.server 8000 > /dev/null 2>&1 &) ; "
                "B=/srv/$RUN_TOKEN/boot.txt; echo \"container up $(date -u +%T), $CODE_N chunks\" > $B; "
                "for i in $(seq 0 $((CODE_N - 1))); do v=CODE_B64_$i; printf %s \"${!v}\"; done > /tmp/code.b64; "
                "echo \"code: $(wc -c < /tmp/code.b64) of $CODE_LEN base64 chars\" >> $B; "
                "base64 -d /tmp/code.b64 | tar xJf - -C /app >> $B 2>&1 && echo unpacked >> $B && "
                "bash /app/remote/$POD_SCRIPT >> $B 2>&1; echo \"script exited $?\" >> $B; sleep 600'")
        inp = {"cloudType": cloud, "gpuCount": 1, "gpuTypeId": gpu, "name": name, "imageName": IMAGE,
               "containerDiskInGb": 40, "volumeInGb": 0, "minVcpuCount": 2, "minMemoryInGb": 15, "ports": "8000/http", "dockerArgs": boot,
               "env": [{"key": k, "value": v} for k, v in env.items()]}
        d = self.q("mutation($input: PodFindAndDeployOnDemandInput) { podFindAndDeployOnDemand(input: $input) "
                   "{ id costPerHr machineId } }", {"input": inp})
        return d["podFindAndDeployOnDemand"]

    def runtime(self, pod_id: str) -> dict | None:
        d = self.q("query($input: PodFilter!) { pod(input: $input) { desiredStatus runtime { uptimeInSeconds } } }",
                   {"input": {"podId": pod_id}})
        return d.get("pod")

    def terminate(self, pod_id: str) -> None:
        for _ in range(3):
            try:
                self.q("mutation($input: PodTerminateInput!) { podTerminate(input: $input) }",
                       {"input": {"podId": pod_id}})
                print(f"== pod {pod_id} terminated (billing stopped)")
                return
            except Exception as e:  # noqa: BLE001
                if "not found" in str(e):
                    print(f"== pod {pod_id} already gone (billing stopped)")
                    return
                print(f"!! terminate failed ({e}); retrying")
                time.sleep(5)
        print(f"!! COULD NOT TERMINATE pod {pod_id}: terminate it in the RunPod console now")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-usd", type=float, default=1.9)
    ap.add_argument("--max-minutes", type=int, default=240, help="upper bound regardless of price")
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    ap.add_argument("--benches", default="humanevalplus mbppplus")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--cloud", default="COMMUNITY", choices=["COMMUNITY", "SECURE"])
    ap.add_argument("--gpu", default="", help="force one GPU type id")
    ap.add_argument("--exclude", default="", help="comma-separated GPU type ids to skip (e.g. a pool with bad hosts)")
    ap.add_argument("--startup-minutes", type=int, default=20)
    ap.add_argument("--retries", type=int, default=2, help="new pods to try after a bad host (same total cap)")
    ap.add_argument("--key-file", default=os.path.join(os.path.expanduser("~"), ".runpod", "api_key"))
    ap.add_argument("--script", default="testbed", choices=sorted(SCRIPTS),
                    help="testbed: in-process runner; gateway: vLLM + unstall end-to-end")
    ap.add_argument("--arms", default="direct,keep,drop,digest,restart,restart@4,stop,learn", help="gateway script only")
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                    help="extra setting for the pod script, e.g. PHASES='1 5' (repeatable)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--prices", action="store_true")
    a = ap.parse_args()

    code = pack_code(a.script)
    print(f"code bundle: {len(code) / 1024:.0f} KB (base64)")
    if a.dry_run:
        print(f"image {IMAGE}\nmodel {a.model}\nbenches {a.benches}, seeds {a.seeds}\n"
              f"GPU preference {CANDIDATES}\ncap {a.max_usd} USD / {a.max_minutes} min")
        return
    key = os.environ.get("RUNPOD_API_KEY")
    if not key and os.path.exists(a.key_file):
        key = open(a.key_file, encoding="utf-8").read().strip()
    if not key:
        sys.exit(f"No RunPod key: set RUNPOD_API_KEY or put the key in {a.key_file}")
    rp = RunPod(key)
    price_field = "communityPrice" if a.cloud == "COMMUNITY" else "securePrice"
    gpus = [g for g in rp.prices() if g.get(price_field)]
    gpus.sort(key=lambda g: CANDIDATES.index(g["id"]))
    if a.gpu:
        gpus = [g for g in gpus if g["id"] == a.gpu]
    if a.exclude:
        skip = {x.strip() for x in a.exclude.split(",")}
        gpus = [g for g in gpus if g["id"] not in skip]
    for g in gpus:
        print(f"  {g['displayName']:12s} {g['memoryInGb']} GB  {a.cloud.lower()} {g[price_field]} USD/h")
    if a.prices:
        return

    run_id = time.strftime("%Y%m%d-%H%M%S")
    spent_total = 0.0
    for attempt in range(1, a.retries + 2):
        budget = a.max_usd - spent_total
        if attempt > 1:
            print(f"== attempt {attempt}: {budget:.2f} USD of the cap left")
        outcome, spent = run_once(a, rp, gpus, code, budget, f"{run_id}-{attempt}", price_field)
        spent_total += spent
        print(f"== attempt {attempt}: {outcome}; spent so far ~{spent_total:.2f} USD of {a.max_usd:.2f}")
        if outcome not in RETRYABLE:
            break
        if a.max_usd - spent_total < MIN_RETRY_USD:
            print("!! not enough budget left for another attempt")
            break
    print(f"== finished: ~{spent_total:.2f} USD estimated in total")


RETRYABLE = ("bad_host", "unreachable")
MIN_RETRY_USD = 0.40     # a retry needs room for setup plus a useful amount of testing


def run_once(a, rp, gpus, code, budget_usd, run_id, price_field) -> tuple[str, float]:
    """One pod, start to finish. Returns (outcome, estimated USD). The pod is always terminated."""
    token = secrets.token_urlsafe(18)
    pod = None
    price = 0.0
    for g in gpus:
        price = float(g[price_field])
        minutes = min(a.max_minutes, int(budget_usd / price * 60) - 5)
        if minutes < SETUP_MIN + 30:
            print(f"skip {g['id']}: {price} USD/h leaves only {minutes} min in the budget")
            continue
        chunks = [code[i:i + CHUNK] for i in range(0, len(code), CHUNK)]
        env = {**{f"CODE_B64_{i}": c for i, c in enumerate(chunks)}, "CODE_N": str(len(chunks)),
               "CODE_LEN": str(len(code)), "RUN_TOKEN": token, "MODEL": a.model, "BENCHES": a.benches,
               "POD_SCRIPT": SCRIPT_FILE[a.script], "ARMS": a.arms,
               "SEEDS": str(a.seeds), "MAX_MINUTES": str(minutes),
               **dict(kv.split("=", 1) for kv in a.env)}
        try:
            pod = rp.create(g["id"], a.cloud, env, f"cacc-agentbench-{run_id}")
            print(f"== pod {pod['id']} on {g['displayName']} at {pod['costPerHr']} USD/h, cap {minutes} min")
            break
        except Exception as e:  # noqa: BLE001
            print(f"   {g['id']} not available: {e}")
    if not pod:
        print("!! no GPU available within the budget; nothing was started")
        return "no_gpu", 0.0

    pod_id, cost_hr = pod["id"], float(pod["costPerHr"] or 0) or price
    base = f"https://{pod_id}-8000.proxy.runpod.net/{token}"
    t0 = time.time()
    seen_log = 0
    seen_boot = 0
    out_dir = os.path.join(ROOT, "results", "runpod", run_id)
    os.makedirs(out_dir, exist_ok=True)
    web = httpx.Client(timeout=60, follow_redirects=True)
    reached = False
    outcome = "unknown"
    try:
        while True:
            time.sleep(30)
            mins = (time.time() - t0) / 60
            spent = cost_hr * mins / 60
            st = None
            up_s = None
            try:
                info = rp.runtime(pod_id) or {}
                up_s = (info.get("runtime") or {}).get("uptimeInSeconds")
            except Exception:  # noqa: BLE001
                pass
            try:
                b = web.get(f"{base}/boot.txt")
                if b.status_code == 200 and len(b.text) > seen_boot:
                    for line in b.text[seen_boot:].splitlines():
                        print("   boot|", line[:200], flush=True)
                    seen_boot = len(b.text)
                    reached = True
            except Exception:  # noqa: BLE001
                pass
            try:
                r = web.get(f"{base}/status.json")
                if r.status_code == 200:
                    st = r.json()
                    reached = True
                lg = web.get(f"{base}/run.log")
                if lg.status_code == 200 and len(lg.text) > seen_log:
                    seen_log = len(lg.text)
            except Exception:  # noqa: BLE001
                pass
            phase = (f"{st['phase']}: {st.get('msg', '')}" if st else
                     ("starting (container not running yet: image pulling)" if up_s is None
                      else f"starting (container up {up_s} s, web server not reachable)"))
            print(f"-- {mins:5.1f} min  ~{spent:.2f} USD  {phase}", flush=True)
            if not reached and mins > a.startup_minutes:
                print("!! pod never became reachable: giving up")
                outcome = "unreachable"
                break
            if not reached and up_s is not None and up_s > 300:
                print("!! container has been up 5 min but its web server is unreachable: giving up")
                outcome = "unreachable"
                break
            if st and st["phase"] in ("done", "error", "capped"):
                if st["phase"] == "done":
                    r = web.get(f"{base}/results.tar.gz")
                    if r.status_code == 200:
                        with tarfile.open(fileobj=io.BytesIO(r.content), mode="r:gz") as tar:
                            tar.extractall(out_dir, filter="data")
                        print(f"== results saved to {out_dir}")
                    outcome = "done"
                else:
                    for name in RESULT_FILES[a.script] + ["run.log", "status.json"]:
                        rr = web.get(f"{base}/{name}")
                        if rr.status_code == 200:
                            open(os.path.join(out_dir, name), "wb").write(rr.content)
                    print(f"!! pod ended with phase {st['phase']}: {st.get('msg')}")
                    outcome = "bad_host" if str(st.get("msg", "")).startswith("bad host") else st["phase"]
                break
            if spent >= budget_usd - 0.05:
                print("!! budget reached: fetching what exists and stopping")
                for name in RESULT_FILES[a.script] + ["run.log"]:
                    rr = web.get(f"{base}/{name}")
                    if rr.status_code == 200:
                        open(os.path.join(out_dir, name), "wb").write(rr.content)
                outcome = "budget"
                break
    except KeyboardInterrupt:
        print("!! interrupted")
        outcome = "interrupted"
    finally:
        # keep every log the pod has, whatever happened (results.tar.gz holds them too when the run finished)
        for name in ("boot.txt", "run.log", "status.json", "vllm.log", "unstall.log"):
            try:
                rr = web.get(f"{base}/{name}")
                if rr.status_code == 200 and not os.path.exists(os.path.join(out_dir, name)):
                    open(os.path.join(out_dir, name), "wb").write(rr.content)
            except Exception:  # noqa: BLE001
                pass
        rp.terminate(pod_id)
        mins = (time.time() - t0) / 60
        print(f"== total {mins:.1f} min, estimated cost {cost_hr * mins / 60:.2f} USD")
        json.dump({"pod": pod_id, "gpu_cost_per_hr": cost_hr, "minutes": round(mins, 1), "outcome": outcome,
                   "est_usd": round(cost_hr * mins / 60, 2), "model": a.model, "benches": a.benches},
                  open(os.path.join(out_dir, "launch.json"), "w"), indent=1)
    if outcome == "interrupted":
        raise KeyboardInterrupt
    return outcome, cost_hr * (time.time() - t0) / 3600


if __name__ == "__main__":
    main()
