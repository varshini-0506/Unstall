"""HTTP layer: a reverse proxy in front of any engine, speaking three APIs.

  POST /v1/chat/completions   OpenAI Chat Completions      } policies applied,
  POST /v1/messages           Anthropic Messages           } stream and non-stream
  POST /v1/responses          OpenAI Responses (input list; server-side history passes through)
  *    anything else          passed through unchanged (models, completions, embeddings, tokenize ...)

  POST /unstall/v1/sessions/{sid}/outcome {"success": bool}     explicit outcome (CI, user feedback)
  POST /unstall/v1/sessions/{sid}/close   [{"success": bool}]   close + label + learn now
  GET  /unstall/v1/sessions/{sid}         live session state
  GET  /unstall/v1/sessions?hours=24      recently closed sessions
  GET  /unstall/v1/report?hours=24        success / cost per policy
  GET  /unstall/v1/learner                learner + labeler summary
  POST /unstall/v1/learner/prior          {"segment","policy","successes","failures","mean_cost","weight"}
  GET  /unstall/ui                        dashboard
  GET  /healthz  /readyz  /metrics

Response headers on managed requests: x-unstall-session, x-unstall-policy, x-unstall-action,
and x-unstall-restart: <n> when this request was a fresh-context restart (harnesses that edit
files can reset their workspace on it).

Failure handling: any error inside the gateway's own logic forwards the original request unchanged
(fail open) and is counted in unstall_gateway_errors_total. Engine errors are passed through.
"""
from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import time

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from starlette.routing import Route

from unstall.config import Config
from unstall.formats import FORMATS, ChatFormat
from unstall.gateway import Gateway

log = logging.getLogger("unstall")
HOP = {"host", "content-length", "connection", "keep-alive", "transfer-encoding", "te", "trailer", "upgrade",
       "proxy-authorization", "proxy-authenticate", "accept-encoding"}


def _err(status: int, msg: str, typ: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse({"error": {"message": msg, "type": typ, "code": status}}, status_code=status)


class RateLimiter:
    """Token bucket per client key (in-process; with several replicas each enforces its own share)."""

    def __init__(self, rpm: float, burst: int):
        self.rate = rpm / 60.0
        self.burst = max(1, burst)
        self.b: dict[str, tuple[float, float]] = {}

    def allow(self, key: str) -> bool:
        if self.rate <= 0:
            return True
        now = time.monotonic()
        tokens, t = self.b.get(key, (float(self.burst), now))
        tokens = min(self.burst, tokens + (now - t) * self.rate)
        if tokens < 1:
            self.b[key] = (tokens, now)
            return False
        self.b[key] = (tokens - 1, now)
        if len(self.b) > 100000:
            self.b.clear()
        return True


def _lp_stats(choices) -> list:
    out = []
    for ch in choices or []:
        lp = ch.get("logprobs") if isinstance(ch, dict) else None
        if isinstance(lp, dict):
            out += [x.get("logprob") for x in lp.get("content") or [] if isinstance(x, dict) and x.get("logprob") is not None]
    return out


def create_app(cfg: Config | None = None, gateway: Gateway | None = None,
               transport: httpx.AsyncBaseTransport | None = None) -> Starlette:
    cfg = cfg or Config.load()
    gw = gateway or Gateway(cfg)
    state: dict = {}
    limiter = RateLimiter(cfg.rate_limit_rpm, cfg.rate_limit_burst)
    inflight = asyncio.Semaphore(cfg.max_inflight) if cfg.max_inflight > 0 else None

    def client_key(req: Request) -> str:
        tok = req.headers.get("authorization", "") or req.headers.get("x-api-key", "")
        return tok[-16:] if tok else (req.client.host if req.client else "?")

    def upstream_headers(req: Request) -> dict:
        h = {k: v for k, v in req.headers.items() if k.lower() not in HOP and not k.lower().startswith("x-unstall")}
        if cfg.upstream_api_key:
            h["authorization"] = f"Bearer {cfg.upstream_api_key}"
            h.pop("x-api-key", None)
        elif cfg.api_keys:
            h.pop("authorization", None)      # the client's gateway key is not the engine's key
            h.pop("x-api-key", None)
        return h

    def authorized(req: Request) -> bool:
        if not cfg.api_keys:
            return True
        tok = req.headers.get("authorization", "")
        tok = tok[7:] if tok.lower().startswith("bearer ") else req.headers.get("x-api-key", "")
        return any(hmac.compare_digest(tok, k) for k in cfg.api_keys)

    def guard(req: Request):
        if not authorized(req):
            return _err(401, "invalid gateway API key", "authentication_error")
        if not limiter.allow(client_key(req)):
            gw.metrics.inc("rate_limited_total", help="requests refused by the rate limit")
            return JSONResponse({"error": {"message": "rate limit exceeded", "type": "rate_limit_error", "code": 429}},
                                status_code=429, headers={"retry-after": "5"})
        return None

    @contextlib.asynccontextmanager
    async def lifespan(_app):
        state["client"] = httpx.AsyncClient(
            base_url=cfg.upstream_url, transport=transport,
            timeout=httpx.Timeout(cfg.request_timeout_s, connect=cfg.connect_timeout_s),
            limits=httpx.Limits(max_connections=cfg.max_connections, max_keepalive_connections=cfg.max_connections))
        await gw.start()
        log.info("unstall up: mode=%s upstream=%s policies=%s backend=%s", cfg.mode, cfg.upstream_url,
                 cfg.policies, cfg.state_backend)
        try:
            yield
        finally:
            await gw.shutdown()
            await state["client"].aclose()

    async def acquire() -> bool:
        if inflight is None:
            return True
        try:
            await asyncio.wait_for(inflight.acquire(), timeout=cfg.request_timeout_s)
            return True
        except asyncio.TimeoutError:
            return False

    def release() -> None:
        if inflight is not None:
            inflight.release()

    # ------------------------------------------------------------ managed model routes
    def make_handler(fmt):
        async def handler(req: Request):
            bad = guard(req)
            if bad is not None:
                return bad
            raw = await req.body()
            if len(raw) > cfg.max_body_mb * 1e6:
                return _err(413, f"request body over {cfg.max_body_mb} MB")
            try:
                body = json.loads(raw)
                assert isinstance(body, dict)
            except Exception:  # noqa: BLE001
                return _err(400, "body must be a JSON object")

            st, decision, out, chat = None, None, body, None
            try:
                chat = fmt.to_chat(body)
                st, side = await gw.session_for(req.headers, body, chat)
                async with gw.backend.lock(st):
                    st = await gw.backend.get(st.sid) or st
                    out, decision = gw.prepare(st, body, chat, fmt, req.headers, side)
                    await gw.backend.put(st)
            except Exception:  # noqa: BLE001
                log.exception("gateway logic failed; forwarding the request unchanged")
                gw.metrics.inc("gateway_errors_total", help="internal errors (request forwarded unchanged)")
                out, decision = body, None

            hdr = {}
            if st is not None:
                hdr["x-unstall-session"] = st.sid
            if decision is not None:
                hdr["x-unstall-policy"] = decision.policy or "none"
                hdr["x-unstall-action"] = decision.action if not decision.note else f"{decision.action}; {decision.note}"
                if decision.restarted and st is not None:
                    hdr["x-unstall-restart"] = str(st.n_restarts)
            n_in = len(chat or [])

            async def finish(usage, lat, status, lps=None):
                if st is None:
                    return
                try:
                    async with gw.backend.lock(st):
                        cur = await gw.backend.get(st.sid) or st
                        gw.account(cur, usage, lat, decision, status, n_in, fmt.name, lps)
                        if not cur.closed:
                            await gw.backend.put(cur)
                except Exception:  # noqa: BLE001
                    log.exception("accounting failed")

            if decision is not None and decision.action == "stop":
                await finish(None, 0.0, 200)
                if body.get("stream"):
                    return StreamingResponse(fmt.stop_stream(body, decision.stop_text), media_type="text/event-stream",
                                             headers=hdr)
                return JSONResponse(fmt.stop_json(body, decision.stop_text), headers=hdr)

            strip_lp = False
            if cfg.capture_logprobs and isinstance(fmt, ChatFormat) and decision is not None and not out.get("logprobs"):
                out = {**out, "logprobs": True}
                strip_lp = True

            if not await acquire():
                return _err(503, "gateway at max_inflight", "overloaded")
            t0 = time.perf_counter()
            client: httpx.AsyncClient = state["client"]
            if out.get("stream"):
                out, want_usage = fmt.prepare_stream(out)
                return await _stream(client, req, fmt, out, hdr, want_usage, strip_lp, t0, finish)  # releases
            try:
                r = await client.post(fmt.route, content=json.dumps(out), headers=upstream_headers(req))
            except httpx.HTTPError as e:
                gw.metrics.inc("upstream_errors_total", help="engine unreachable / timed out")
                return _err(502, f"engine error: {type(e).__name__}", "upstream_error")
            finally:
                release()
            lat = time.perf_counter() - t0
            content, usage, lps = r.content, None, None
            if r.headers.get("content-type", "").startswith("application/json"):
                try:
                    obj = r.json()
                    usage = fmt.usage(obj)
                    if isinstance(fmt, ChatFormat):
                        lps = _lp_stats(obj.get("choices"))
                        if strip_lp:
                            for ch in obj.get("choices") or []:
                                if isinstance(ch, dict):
                                    ch.pop("logprobs", None)
                            content = json.dumps(obj).encode()
                except ValueError:
                    pass
            await finish(usage, lat, r.status_code, lps)
            rh = {k: v for k, v in r.headers.items() if k.lower() not in HOP and k.lower() != "content-encoding"}
            return Response(content, status_code=r.status_code, headers={**rh, **hdr})
        return handler

    async def _stream(client, req, fmt, out, hdr, want_usage, strip_lp, t0, finish):
        upstream = client.build_request("POST", fmt.route, content=json.dumps(out), headers=upstream_headers(req))
        try:
            r = await client.send(upstream, stream=True)
        except httpx.HTTPError as e:
            release()
            gw.metrics.inc("upstream_errors_total", help="engine unreachable / timed out")
            return _err(502, f"engine error: {type(e).__name__}", "upstream_error")
        if r.status_code != 200:
            content = await r.aread()
            await r.aclose()
            release()
            await finish(None, time.perf_counter() - t0, r.status_code)
            return Response(content, status_code=r.status_code,
                            headers={"content-type": r.headers.get("content-type", "application/json"), **hdr})

        async def gen():
            acc = {"strip_logprobs": strip_lp}
            buf = b""
            try:
                async for chunk in r.aiter_bytes():
                    buf += chunk.replace(b"\r\n", b"\n")
                    while b"\n\n" in buf:
                        ev, buf = buf.split(b"\n\n", 1)
                        fwd = fmt.stream_event(ev, want_usage, acc)
                        if fwd is not None:
                            yield fwd
                if buf.strip():
                    yield buf
            finally:
                await r.aclose()
                release()
                await finish(acc.get("usage"), time.perf_counter() - t0, 200, acc.get("logprobs"))

        return StreamingResponse(gen(), status_code=200, headers={"cache-control": "no-cache", **hdr},
                                 media_type=r.headers.get("content-type", "text/event-stream"))

    # ------------------------------------------------------------ passthrough
    async def passthrough(req: Request):
        bad = guard(req)
        if bad is not None:
            return bad
        client: httpx.AsyncClient = state["client"]
        url = httpx.URL(path="/" + req.path_params["path"], query=req.url.query.encode())
        upstream = client.build_request(req.method, url, content=await req.body(), headers=upstream_headers(req))
        try:
            r = await client.send(upstream, stream=True)
        except httpx.HTTPError as e:
            return _err(502, f"engine error: {type(e).__name__}", "upstream_error")
        rh = {k: v for k, v in r.headers.items() if k.lower() not in HOP and k.lower() != "content-encoding"}

        async def gen():
            try:
                async for c in r.aiter_bytes():
                    yield c
            finally:
                await r.aclose()
        return StreamingResponse(gen(), status_code=r.status_code, headers=rh)

    # ------------------------------------------------------------ admin
    def admin(fn):
        async def wrapped(req: Request):
            if not authorized(req):
                return _err(401, "invalid gateway API key", "authentication_error")
            return await fn(req)
        return wrapped

    @admin
    async def outcome(req: Request):
        if not cfg.trust_client_outcome:
            return _err(403, "explicit outcomes are disabled (trust_client_outcome=false)")
        try:
            b = await req.json()
            success = b["success"]
            assert isinstance(success, bool)
        except Exception:  # noqa: BLE001
            return _err(400, 'body must be {"success": true|false}')
        st = await gw.set_outcome(req.path_params["sid"], success)
        if st is None:
            return _err(404, "unknown or already closed session")
        return JSONResponse({"ok": True, "sid": st.sid})

    @admin
    async def close(req: Request):
        sid = req.path_params["sid"]
        st = await gw.backend.get(sid)
        if st is None:
            return _err(404, "unknown or already closed session")
        raw = await req.body()
        success = None
        if raw.strip():
            try:
                b = json.loads(raw)
                if isinstance(b, dict) and isinstance(b.get("success"), bool):
                    success = b["success"]
            except ValueError:
                return _err(400, "body must be JSON")
        async with gw.backend.lock(st):
            st = await gw.backend.get(sid)
            if st is None:
                return _err(404, "already closed")
            if success is not None and cfg.trust_client_outcome:
                st.explicit_success = success
            row = await gw.close(st, "client")
        return JSONResponse(row)

    @admin
    async def session_info(req: Request):
        st = await gw.backend.get(req.path_params["sid"])
        if st is None:
            return _err(404, "unknown or already closed session")
        d = st.to_dict()
        return JSONResponse(d)

    @admin
    async def sessions_recent(req: Request):
        hours = float(req.query_params.get("hours", 24))
        limit = int(req.query_params.get("limit", 500))
        rows = await asyncio.to_thread(gw.store.sessions, time.time() - hours * 3600, 100000)
        return JSONResponse(rows[-limit:])

    @admin
    async def report(req: Request):
        from unstall.__main__ import report as make_report
        hours = float(req.query_params.get("hours", 24))
        rows = await asyncio.to_thread(gw.store.sessions, time.time() - hours * 3600, 1000000)
        return JSONResponse(make_report(rows))

    @admin
    async def learner(req: Request):
        return JSONResponse({**gw.learner.summary(), "labeler": gw.labeler.summary(), "mode": cfg.mode,
                             "policies": cfg.policies})

    @admin
    async def prior(req: Request):
        try:
            b = await req.json()
            await gw.set_prior(str(b["segment"]), str(b["policy"]), float(b["successes"]), float(b["failures"]),
                               float(b["mean_cost"]), float(b.get("weight", 0.5)))
        except Exception as e:  # noqa: BLE001
            return _err(400, f"bad prior: {e}")
        return JSONResponse({"ok": True})

    async def ui(_req: Request):
        return HTMLResponse(UI_HTML)

    async def healthz(_req: Request):
        return PlainTextResponse("ok")

    async def readyz(_req: Request):
        try:
            h = {"authorization": f"Bearer {cfg.upstream_api_key}"} if cfg.upstream_api_key else None
            r = await state["client"].get("/v1/models", headers=h, timeout=5)
            ok = r.status_code < 500
        except httpx.HTTPError:
            ok = False
        return PlainTextResponse("ready" if ok else "engine unreachable", status_code=200 if ok else 503)

    async def metrics(_req: Request):
        return PlainTextResponse(gw.metrics.render(), media_type="text/plain; version=0.0.4")

    routes = [Route(route, make_handler(fmt), methods=["POST"]) for route, fmt in FORMATS.items()]
    routes += [
        Route("/unstall/v1/sessions", sessions_recent, methods=["GET"]),
        Route("/unstall/v1/sessions/{sid}/outcome", outcome, methods=["POST"]),
        Route("/unstall/v1/sessions/{sid}/close", close, methods=["POST"]),
        Route("/unstall/v1/sessions/{sid}", session_info, methods=["GET"]),
        Route("/unstall/v1/report", report, methods=["GET"]),
        Route("/unstall/v1/learner", learner, methods=["GET"]),
        Route("/unstall/v1/learner/prior", prior, methods=["POST"]),
        Route("/unstall/ui", ui), Route("/healthz", healthz), Route("/readyz", readyz), Route("/metrics", metrics),
        Route("/{path:path}", passthrough, methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS"]),
    ]
    app = Starlette(routes=routes, lifespan=lifespan)
    app.state.gateway = gw
    return app


UI_HTML = """<!doctype html><html><head><meta charset="utf-8"><title>unstall</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{font:14px/1.45 system-ui,sans-serif;margin:24px;color:#1b1b1b;background:#fafafa}
h1{font-size:20px;margin:0 0 4px}h2{font-size:15px;margin:22px 0 8px}
table{border-collapse:collapse;background:#fff;border:1px solid #ddd}
td,th{padding:5px 10px;border-bottom:1px solid #eee;text-align:right}th{background:#f2f2f2}
td:first-child,th:first-child{text-align:left}.muted{color:#666}.bad{color:#b00}
input{padding:4px 6px;width:260px}
</style></head><body>
<h1>unstall</h1><div class="muted" id="meta">loading...</div>
<div style="margin-top:8px">API key (only if the gateway needs one): <input id="key" type="password">
<button onclick="save()">use</button> &nbsp; window <select id="hours"><option>1</option><option selected>24</option>
<option>168</option></select> h</div>
<h2>Success and cost per policy (closed sessions)</h2><div id="report"></div>
<h2>Learner (per segment)</h2><div id="learner"></div>
<h2>Labeler</h2><div id="labeler"></div>
<h2>Recent sessions</h2><div id="recent"></div>
<script>
const $=id=>document.getElementById(id);
function save(){localStorage.setItem('agk',$('key').value);load()}
async function j(u){const k=localStorage.getItem('agk');const r=await fetch(u,{headers:k?{authorization:'Bearer '+k}:{}});
 if(!r.ok)throw new Error(u+': '+r.status);return r.json()}
function table(rows,cols){if(!rows.length)return '<span class="muted">none yet</span>';
 return '<table><tr>'+cols.map(c=>'<th>'+c+'</th>').join('')+'</tr>'+rows.map(r=>'<tr>'+cols.map(c=>{
 let v=r[c];if(typeof v==='number'&&!Number.isInteger(v))v=v.toFixed(3);return '<td>'+(v??'')+'</td>'}).join('')+'</tr>').join('')+'</table>'}
async function load(){
 const h=$('hours').value;
 try{
  const [rep,lr,rec]=await Promise.all([j('/unstall/v1/report?hours='+h),j('/unstall/v1/learner'),
                                       j('/unstall/v1/sessions?limit=30&hours='+h)]);
  $('meta').textContent='mode '+lr.mode+' | policies '+lr.policies.join(', ')+' | holdout '+lr.holdout+' | learner step '+lr.step;
  $('report').innerHTML=table(Object.entries(rep).map(([p,d])=>({policy:p,...d})),
   ['policy','sessions','success','failure','unknown','success_rate','cost_per_success','latency_per_success_s','cache_hit_rate']);
  let lrows=[];for(const [seg,arms] of Object.entries(lr.segments))for(const [a,d] of Object.entries(arms))lrows.push({segment:seg,policy:a,...d});
  $('learner').innerHTML=table(lrows,['segment','policy','sessions','success_mean','mean_cost','disabled']);
  $('labeler').innerHTML=table([lr.labeler],['explicit_outcomes','using_model','rule_accuracy','model_accuracy']);
  $('recent').innerHTML=table(rec.reverse().map(r=>({...r,closed:new Date(r.closed*1000).toLocaleTimeString()})),
   ['closed','sid','policy','outcome','outcome_source','n_requests','n_restarts','cost','reason']);
 }catch(e){$('meta').innerHTML='<span class="bad">'+e.message+' (set the API key?)</span>'}}
$('hours').onchange=load;$('key').value=localStorage.getItem('agk')||'';load();setInterval(load,10000);
</script></body></html>"""
