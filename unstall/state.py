"""Where session state, learner counts and labeler training data live.

memory  one gateway process. Several processes need session affinity on the session header at the
        load balancer, and each learns on its own.
redis   any number of replicas, no affinity needed:
          sessions      JSON per session (TTL), a sorted set of last-seen times for idle closing
                        (a replica claims an expired session with ZREM, so exactly one closes it)
          locks         one Redis lock per session around decide / account / close
          learner       per segment x policy counters (HINCRBYFLOAT); replicas pull them every
                        `learner_sync_s` seconds, guard decisions are shared flags
          labeler       explicit-outcome training records in a list; every replica replays it in
                        order, so all replicas hold the same model
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import time
from collections import OrderedDict

from unstall.policies import SessionState


class MemoryBackend:
    shared = False

    def __init__(self, cfg):
        self.cfg = cfg
        self.sessions: "OrderedDict[str, SessionState]" = OrderedDict()

    async def start(self):
        pass

    async def stop(self):
        pass

    async def get(self, sid: str) -> SessionState | None:
        st = self.sessions.get(sid)
        if st is not None:
            self.sessions.move_to_end(sid)
        return st

    async def put(self, st: SessionState) -> None:
        self.sessions[st.sid] = st
        self.sessions.move_to_end(st.sid)

    async def remove(self, sid: str) -> None:
        self.sessions.pop(sid, None)

    @contextlib.asynccontextmanager
    async def lock(self, st: SessionState):
        async with st.lock:
            yield

    async def claim_expired(self, now: float) -> list[SessionState]:
        out = [s for s in self.sessions.values() if now - s.last_seen > self.cfg.session_idle_s]
        out += list(self.sessions.values())[: max(0, len(self.sessions) - self.cfg.max_sessions)]
        seen, res = set(), []
        for s in out:
            if s.sid not in seen:
                seen.add(s.sid)
                res.append(s)
        return res

    async def count(self) -> int:
        return len(self.sessions)

    async def all(self) -> list[SessionState]:
        return list(self.sessions.values())

    # learner / labeler sharing: nothing to do in one process
    async def push_learner(self, seg, arm, ds, df, cost, n):
        pass

    async def disable_arm(self, seg, arm):
        pass

    async def pull_learner(self):
        return None

    async def push_label_record(self, rec):
        return False

    async def label_records(self, start: int):
        return []


class RedisBackend:
    shared = True

    def __init__(self, cfg):
        self.cfg = cfg
        self.p = cfg.redis_prefix
        self.r = None

    async def start(self):
        try:
            import redis.asyncio as aioredis
        except ImportError as e:  # noqa: F841
            raise RuntimeError("state_backend=redis needs `pip install redis`") from None
        self.r = aioredis.from_url(self.cfg.redis_url, decode_responses=True)
        await self.r.ping()

    async def stop(self):
        if self.r is not None:
            await self.r.aclose()

    def _k(self, *parts) -> str:
        return ":".join((self.p,) + parts)

    async def get(self, sid):
        raw = await self.r.get(self._k("s", sid))
        return SessionState.from_dict(json.loads(raw)) if raw else None

    async def put(self, st):
        ttl = int(self.cfg.session_idle_s * 4) + 60
        pipe = self.r.pipeline()
        pipe.set(self._k("s", st.sid), json.dumps(st.to_dict()), ex=ttl)
        pipe.zadd(self._k("last"), {st.sid: st.last_seen})
        await pipe.execute()

    async def remove(self, sid):
        pipe = self.r.pipeline()
        pipe.delete(self._k("s", sid))
        pipe.zrem(self._k("last"), sid)
        await pipe.execute()

    @contextlib.asynccontextmanager
    async def lock(self, st):
        lk = self.r.lock(self._k("l", st.sid), timeout=60, blocking_timeout=60)
        got = await lk.acquire()
        try:
            yield
        finally:
            if got:
                with contextlib.suppress(Exception):
                    await lk.release()

    async def claim_expired(self, now):
        sids = await self.r.zrangebyscore(self._k("last"), 0, now - self.cfg.session_idle_s, start=0, num=500)
        out = []
        for sid in sids:
            if await self.r.zrem(self._k("last"), sid):       # only one replica wins the claim
                st = await self.get(sid)
                if st is not None:
                    out.append(st)
        return out

    async def count(self):
        return await self.r.zcard(self._k("last"))

    async def all(self):
        return []

    async def push_learner(self, seg, arm, ds, df, cost, n):
        k = self._k("b", seg, arm)
        pipe = self.r.pipeline()
        pipe.hincrbyfloat(k, "s", ds)
        pipe.hincrbyfloat(k, "f", df)
        pipe.hincrbyfloat(k, "cost_sum", cost)
        pipe.hincrbyfloat(k, "n", n)
        pipe.sadd(self._k("bkeys"), f"{seg}\x00{arm}")
        await pipe.execute()

    async def disable_arm(self, seg, arm):
        await self.r.hset(self._k("b", seg, arm), "disabled", 1)

    async def pull_learner(self):
        keys = await self.r.smembers(self._k("bkeys"))
        stats: dict = {}
        for key in keys:
            seg, arm = key.split("\x00", 1)
            h = await self.r.hgetall(self._k("b", seg, arm))
            stats.setdefault(seg, {})[arm] = {"s": 1.0 + float(h.get("s", 0)), "f": 1.0 + float(h.get("f", 0)),
                                              "cost_sum": float(h.get("cost_sum", 0)), "n": int(float(h.get("n", 0))),
                                              "disabled": h.get("disabled") == "1"}
        return stats

    async def push_label_record(self, rec):
        await self.r.rpush(self._k("lab"), json.dumps(rec))
        return True

    async def label_records(self, start):
        return [json.loads(x) for x in await self.r.lrange(self._k("lab"), start, start + 9999)]


def make_backend(cfg):
    return RedisBackend(cfg) if cfg.state_backend == "redis" else MemoryBackend(cfg)


async def sync_loop(gw) -> None:
    """Replica sync: pull shared learner counts and replay new labeler records."""
    offset = 0
    while True:
        try:
            stats = await gw.backend.pull_learner()
            if stats is not None:
                gw.learner.apply_shared(stats)
            recs = await gw.backend.label_records(offset)
            for r in recs:
                gw.labeler.learn(r)
            offset += len(recs)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            import logging
            logging.getLogger("unstall").exception("shared state sync failed")
        await asyncio.sleep(gw.cfg.learner_sync_s)


__all__ = ["MemoryBackend", "RedisBackend", "make_backend", "sync_loop", "time"]
