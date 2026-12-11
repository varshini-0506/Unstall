"""Self-hosted mode demo: remove stale context at the KV-cache level instead of re-prefilling.

An agent context = facts (file contents the agent still needs) interleaved with stale test logs.
After the logs are removed, the model answers questions about the facts. Four ways to get the
edited context's KV cache:

  A  full_recompute  prefill the edited prompt from scratch                 (gold reference)
  B  prefix_reuse    keep KV before the first removed block, re-prefill the rest   (what vLLM /
                     SGLang automatic prefix caching does today; exact)
  C  kv_drop_rerope  delete the removed positions from the existing KV and rotate later keys
                     back by the removed length (no recompute; approximate: later tokens were
                     encoded while the logs were visible)
  D  kv_drop_gap     delete removed positions, keep original positions (gaps), no rotation

Reported: time to produce the edited cache, answer accuracy vs gold answers, and agreement of
the first answer token's distribution with A (top-1 match, KL).
"""
from __future__ import annotations

import argparse
import json
import random
import time

import torch
import sys as _sys
import os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

DEV = "cuda"


def make_context(n_units: int, seed: int = 0):
    rng = random.Random(seed)
    segs, facts = [], []
    services = [f"svc_{w}" for w in ("alpha", "bravo", "cedar", "delta", "ember", "fjord", "gamma", "harbor",
                                       "indigo", "juniper", "kepler", "lumen", "marble", "nova", "onyx", "pylon",
                                       "quartz", "raven", "sierra", "tundra", "umber", "vortex", "willow", "xenon",
                                       "yarrow", "zephyr", "atlas", "basalt", "cobalt", "dune", "echo", "flint",
                                       "garnet", "helix", "iris", "jade", "krypton", "lotus", "mesa", "nimbus")]
    keys = ["timeout_ms", "max_retries", "pool_size", "port", "batch_limit", "cache_ttl_s", "shard_count"]
    n_facts = 12
    # facts spread evenly across the context; the stale logs between them grow with n_units
    fact_units = {round(f * (n_units - 1) / max(1, n_facts - 1)) for f in range(n_facts)} if n_units > 1 else {0}
    per_unit = {u: 0 for u in range(n_units)}
    for f in range(n_facts):
        per_unit[round(f * (n_units - 1) / max(1, n_facts - 1))] += 1
    _ = fact_units
    i = -1
    for u in range(n_units):
        for _j in range(per_unit[u]):
            i += 1
            name = services[i % len(services)]
            key = rng.choice(keys)
            val = str(rng.randint(1000, 9999))
            body = (f"# config/{name}.yaml\nowner: team-{rng.randint(10, 99)}\n"
                    f"region: eu-{rng.randint(1, 9)}\n{name}_{key}: {val}\n")
            segs.append(("fact", f"Tool output (Read config/{name}.yaml):\n{body}"))
            facts.append((len(segs) - 1, name, f"{name}_{key}", val))
        log = ["Tool output (Bash: pytest -q):"]
        for _ in range(8):
            log.append(f"tests/test_mod{rng.randint(1, 30)}.py::test_case_{rng.randint(1, 500)} "
                       f"{'FAILED' if rng.random() < 0.3 else 'PASSED'} "
                       f"[{rng.randint(1, 99)}%] AssertionError: expected {rng.randint(0, 9999)} got {rng.randint(0, 9999)}")
        log.append(f"===== {rng.randint(1, 40)} failed, {rng.randint(100, 400)} passed in {rng.random() * 30:.2f}s =====\n")
        segs.append(("stale", "\n".join(log)))
    return segs, facts


class Ctx:
    def __init__(self, tok, segs):
        head = "<|im_start|>system\nYou are a coding agent. Answer with the value only.<|im_end|>\n<|im_start|>user\n"
        self.head = tok(head, add_special_tokens=False).input_ids
        self.seg_ids = [tok(s, add_special_tokens=False).input_ids for _, s in segs]
        self.kinds = [k for k, _ in segs]
        self.spans = []
        p = len(self.head)
        for ids in self.seg_ids:
            self.spans.append((p, p + len(ids)))
            p += len(ids)
        self.full = self.head + [t for ids in self.seg_ids for t in ids]

    def edited(self):
        return self.head + [t for ids, k in zip(self.seg_ids, self.kinds) if k != "stale" for t in ids]

    def removed_mask(self):
        keep = torch.ones(len(self.full), dtype=torch.bool)
        for (a, b), k in zip(self.spans, self.kinds):
            if k == "stale":
                keep[a:b] = False
        return keep


RECOMPUTE_WINDOW = 32


def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def cache_kv(cache):
    return [(l.keys, l.values) for l in cache.layers]


@torch.no_grad()
def prefill(model, ids, cache=None):
    x = torch.tensor([ids], device=DEV)
    out = model(input_ids=x, past_key_values=cache if cache is not None else DynamicCache(config=model.config),
                use_cache=True, logits_to_keep=1)
    return out.past_key_values, out.logits[:, -1]


def sync():
    torch.cuda.synchronize()


def timed(fn, reps=3):
    best, res = float("inf"), None
    for _ in range(reps):
        sync()
        t = time.perf_counter()
        res = fn()
        sync()
        best = min(best, time.perf_counter() - t)
    return best, res


@torch.no_grad()
def kv_drop(model, full_cache, keep: torch.Tensor, rerope: bool):
    keep_d = keep.to(DEV)
    idx = keep_d.nonzero().squeeze(-1)
    shift = None
    if rerope:
        removed_before = torch.cumsum((~keep_d).long(), 0)[idx]          # positions to move back
        rot = model.model.rotary_emb
        inv = rot.inv_freq.to(DEV).float()
        freqs = (-removed_before.float())[:, None] * inv[None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = (emb.cos() * getattr(rot, "attention_scaling", 1.0))[None, None]
        sin = (emb.sin() * getattr(rot, "attention_scaling", 1.0))[None, None]
        shift = (cos, sin)
    data = []
    for k, v in cache_kv(full_cache):
        k2 = k.index_select(2, idx)
        v2 = v.index_select(2, idx)
        if shift is not None:
            cos, sin = shift
            kf = k2.float()
            k2 = (kf * cos + rotate_half(kf) * sin).to(k.dtype)
        data.append((k2, v2))
    return DynamicCache(ddp_cache_data=data, config=model.config)


@torch.no_grad()
def answer(model, tok, cache, q_ids, pos_offset=None, max_new=8):
    """Greedy-decode an answer on top of `cache`, then crop the cache back."""
    base_len = cache.get_seq_length()
    ids = torch.tensor([q_ids], device=DEV)
    kw = {}
    if pos_offset is not None:
        kw["position_ids"] = torch.arange(pos_offset, pos_offset + len(q_ids), device=DEV)[None]
    out = model(input_ids=ids, past_key_values=cache, use_cache=True, **kw)
    first_logits = out.logits[:, -1].float()
    gen = []
    nxt = first_logits.argmax(-1)
    pos = (pos_offset + len(q_ids)) if pos_offset is not None else None
    for _ in range(max_new):
        t = nxt.item()
        if t in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")):
            break
        gen.append(t)
        kw = {"position_ids": torch.tensor([[pos]], device=DEV)} if pos is not None else {}
        out = model(input_ids=nxt[None], past_key_values=cache, use_cache=True, **kw)
        nxt = out.logits[:, -1].argmax(-1)
        if pos is not None:
            pos += 1
    extra = cache.get_seq_length() - base_len
    if extra > 0:
        cache.crop(-extra)
    assert cache.get_seq_length() == base_len
    return tok.decode(gen).strip(), first_logits


def run(model_name: str, units: list[int], n_questions: int, seed: int):
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float16).to(DEV).eval()
    results = []
    # warm-up: kernels, allocator, GPU clocks
    wsegs, _ = make_context(3, seed + 999)
    wctx = Ctx(tok, wsegs)
    for _ in range(3):
        wc, _ = prefill(model, wctx.full)
        kv_drop(model, wc, wctx.removed_mask(), rerope=True)
    del wc
    for n in units:
        segs, facts = make_context(n, seed)
        ctx = Ctx(tok, segs)
        full, edited = ctx.full, ctx.edited()
        keep = ctx.removed_mask()
        first_removed = int((~keep).nonzero()[0])
        # the full (pre-edit) context's KV already exists in a serving system; build it once
        full_cache, _ = prefill(model, full)
        t_a, (cache_a, _) = timed(lambda: prefill(model, edited))
        prefix_ids = full[:first_removed]

        def apc():
            pc = DynamicCache(ddp_cache_data=[(k[:, :, :first_removed].clone(), v[:, :, :first_removed].clone())
                                              for k, v in cache_kv(full_cache)], config=model.config)
            return prefill(model, edited[first_removed:], pc)
        t_b, (cache_b, _) = timed(apc)
        t_c, cache_c = timed(lambda: kv_drop(model, full_cache, keep, rerope=True))
        t_d, cache_d = timed(lambda: kv_drop(model, full_cache, keep, rerope=False))
        # E: C + selective recompute of the tokens right after each removed span (unstall.kv.splice)
        from unstall.kv.splice import choose_recompute, selective_recompute_hf
        rc_idx = choose_recompute(keep, window=RECOMPUTE_WINDOW)
        t_e, cache_e = timed(lambda: selective_recompute_hf(model, kv_drop(model, full_cache, keep, rerope=True),
                                                            edited, rc_idx))
        assert cache_a.get_seq_length() == cache_c.get_seq_length() == len(edited)
        rng = random.Random(seed + n)
        qs = rng.sample(facts, min(n_questions, len(facts)))
        stats = {m: {"correct": 0, "top1": 0, "kl": 0.0} for m in "ABCDEF"}
        for seg_i, name, key, val in qs:
            q = (f"\nQuestion: What is the value of {key}?<|im_end|>\n"
                 f"<|im_start|>assistant\n")
            q_ids = tok(q, add_special_tokens=False).input_ids
            ans_a, la = answer(model, tok, cache_a, q_ids)
            outs = {"A": (ans_a, la),
                    "B": answer(model, tok, cache_b, q_ids),
                    "C": answer(model, tok, cache_c, q_ids),
                    "D": answer(model, tok, cache_d, q_ids, pos_offset=len(full)),
                    "E": answer(model, tok, cache_e, q_ids),
                    "F": answer(model, tok, full_cache, q_ids)}   # F: no removal at all
            pa = F.log_softmax(la, -1)
            for m, (txt, logits) in outs.items():
                s = stats[m]
                s["correct"] += val in txt
                pm = F.log_softmax(logits, -1)
                s["top1"] += int(pm.argmax() == pa.argmax())
                s["kl"] += float(F.kl_div(pm, pa, log_target=True, reduction="sum"))
        nq = len(qs)
        row = {"units": n, "tokens_full": len(full), "tokens_edited": len(edited),
               "removed_tokens": len(full) - len(edited), "first_removed_pos": first_removed,
               "ms_A_full_recompute": 1000 * t_a, "ms_B_prefix_reuse": 1000 * t_b,
               "ms_C_kv_drop_rerope": 1000 * t_c, "ms_D_kv_drop_gap": 1000 * t_d,
               "ms_E_drop_rerope_recompute": 1000 * t_e, "recomputed_tokens": len(rc_idx), "questions": nq}
        for m, s in stats.items():
            row[f"acc_{m}"] = s["correct"] / nq
            row[f"top1_vs_A_{m}"] = s["top1"] / nq
            row[f"kl_vs_A_{m}"] = s["kl"] / nq
        results.append(row)
        print(json.dumps(row))
        del full_cache, cache_a, cache_b, cache_c, cache_d, cache_e
        torch.cuda.empty_cache()
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--units", type=int, nargs="*", default=[8, 20, 45, 75])
    ap.add_argument("--questions", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/kv_edit_demo.json")
    ap.add_argument("--recompute-window", type=int, default=32)
    a = ap.parse_args()
    RECOMPUTE_WINDOW = a.recompute_window
    print(torch.cuda.get_device_name(0))
    res = run(a.model, a.units, a.questions, a.seed)
    import os
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"model": a.model, "gpu": torch.cuda.get_device_name(0), "results": res}, f, indent=1)
