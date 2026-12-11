"""KV-cache splice: delete token spans from an existing KV cache without recomputing the rest.

STATUS: experimental. The gateway does NOT need this: its policies only cut at points the engine's
own prefix cache already handles (anchor kept byte-identical, everything after it re-prefilled).
This module is for the next step, removing spans in the middle of a long context (old tool output)
without paying a full re-prefill. It is engine-neutral tensor code; wiring it into an engine needs
that engine's KV access (see docs/ENGINES.md):

  * HF transformers / in-process engines: works directly (`splice_hf_cache`).
  * vLLM: KV lives in paged blocks; needs a KV connector (LMCache-style) or a custom block-table op.
  * SGLang: radix-tree KV pool; needs a custom op on the token-to-KV index.

Method (measured in kvdemo/: 14-20 ms vs 110-1126 ms for re-prefill, but accuracy falls on long
contexts, 85% -> 42% at 18.6K tokens, because kept tokens' KV still encodes attention to the removed
ones; selective recompute of the most-affected tokens is the known fix and is not implemented):
  1. keep = positions to keep; gather K and V along the sequence axis
  2. RoPE fix: a kept key that had s removed tokens before it moves s positions left, so rotate it by
     -s * theta (values carry no position and are untouched)
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RopeSpec:
    inv_freq: "object"              # torch tensor [rotary_dim / 2]
    attention_scaling: float = 1.0  # HF rotary_emb.attention_scaling (YaRN / longrope); 1.0 otherwise
    rotary_dim: int | None = None   # partial rotary (e.g. some GPT-NeoX-style models); None = head_dim
    neox_style: bool = True         # rotate_half layout (Llama/Qwen/Mistral); False = interleaved (GPT-J)


def _rotate_half(x):
    import torch
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def _rotate_interleaved(x):
    import torch
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def shifts_for(keep) -> "object":
    """For each kept position: how many removed positions came before it."""
    import torch
    keep = keep.bool()
    removed_before = torch.cumsum((~keep).long(), 0)
    return removed_before[keep.nonzero().squeeze(-1)]


def rerope_keys(k, shift, rope: RopeSpec):
    """Rotate keys [..., T, D] back by `shift` [T] positions."""
    import torch
    rd = rope.rotary_dim or k.shape[-1]
    inv = rope.inv_freq.to(k.device, torch.float32)
    freqs = (-shift.to(k.device, torch.float32))[:, None] * inv[None, :]          # [T, rd/2]
    if rope.neox_style:
        emb = torch.cat((freqs, freqs), dim=-1)
        rot = _rotate_half
    else:
        emb = torch.repeat_interleave(freqs, 2, dim=-1)
        rot = _rotate_interleaved
    # attention_scaling multiplies both cos and sin at rotation time, so the original key carries it
    # once; the inverse shift must not apply it again: use the pure rotation here.
    cos, sin = emb.cos(), emb.sin()
    kr, kp = k[..., :rd].float(), k[..., rd:]
    out = kr * cos + rot(kr) * sin
    return torch.cat((out.to(k.dtype), kp), dim=-1) if rd < k.shape[-1] else out.to(k.dtype)


def splice_layers(layers, keep, rope: RopeSpec, seq_dim: int = 2):
    """layers: list of (K, V) with the sequence on `seq_dim` (HF: [B, H, T, D]). Returns new (K, V) list."""
    import torch
    keep = keep.to(layers[0][0].device).bool()
    idx = keep.nonzero().squeeze(-1)
    shift = shifts_for(keep)
    any_shift = bool((shift != 0).any())
    out = []
    for k, v in layers:
        k2 = k.index_select(seq_dim, idx)
        v2 = v.index_select(seq_dim, idx)
        if any_shift:
            k2 = rerope_keys(k2.transpose(seq_dim, -2), shift, rope).transpose(seq_dim, -2) if seq_dim != -2 \
                else rerope_keys(k2, shift, rope)
        out.append((k2.contiguous(), v2.contiguous()))
    return out


def splice_hf_cache(model, cache, keep):
    """HF transformers DynamicCache -> new DynamicCache with the positions where keep=False removed."""
    from transformers import DynamicCache
    rot = model.model.rotary_emb
    head_dim = cache.layers[0].keys.shape[-1]
    rd = rot.inv_freq.shape[0] * 2
    rope = RopeSpec(inv_freq=rot.inv_freq, attention_scaling=float(getattr(rot, "attention_scaling", 1.0)),
                    rotary_dim=rd if rd < head_dim else None)
    layers = splice_layers([(lay.keys, lay.values) for lay in cache.layers], keep, rope)
    return DynamicCache(ddp_cache_data=layers, config=model.config)


def plan_edit(total_tokens: int, first_removed: int, removed_tokens: int, max_splice_fraction: float = 0.5,
              max_context_for_splice: int = 8192) -> str:
    """'prefix' (recompute from the first removed token: exact, engine-native) or 'splice'.

    Conservative defaults from the kvdemo measurements: splice only where accuracy held up (contexts
    up to ~8K tokens) and when most of the suffix survives (otherwise re-prefill is cheap anyway)."""
    suffix = total_tokens - first_removed
    if suffix <= 0 or removed_tokens <= 0:
        return "prefix"
    if total_tokens > max_context_for_splice:
        return "prefix"
    if removed_tokens / suffix > max_splice_fraction:
        return "prefix"
    return "splice"


# ---------------------------------------------------------------- selective recompute

def choose_recompute(keep, window: int = 32, budget: float = 0.15) -> "object":
    """New-position indices to recompute after a splice: the first `window` kept tokens after each
    removed span (they attended most to the removed text), capped at `budget` of the kept tokens."""
    import torch
    keep = keep.bool().cpu()
    new_pos = torch.cumsum(keep.long(), 0) - 1                      # new index of each kept token
    picks: list[int] = []
    prev_removed = False
    run = 0
    for i in range(len(keep)):
        if not keep[i]:
            prev_removed, run = True, 0
            continue
        if prev_removed and run < window:
            picks.append(int(new_pos[i]))
            run += 1
            if run >= window:
                prev_removed = False
    cap = max(1, int(budget * int(keep.sum())))
    return torch.tensor(sorted(set(picks))[:cap], dtype=torch.long)


def selective_recompute_hf(model, cache, kept_ids, idx):
    """Recompute the KV of the kept tokens at new positions `idx` against the spliced cache, in one
    forward pass (CacheBlend-style, single pass: the other kept tokens keep their spliced KV).

    Each recomputed token attends to every cache position before it except the stale entries of the
    tokens being recomputed, and to the recomputed tokens up to itself. The fresh K/V are written back
    into their positions and the appended entries are cropped."""
    import torch
    if idx is None or len(idx) == 0:
        return cache
    dev = cache.layers[0].keys.device
    idx = idx.to(dev)
    T = cache.get_seq_length()
    R = len(idx)
    ids = torch.as_tensor(kept_ids, device=dev)[idx][None]
    pos = idx[None]
    col_pos = torch.arange(T, device=dev)
    stale = torch.zeros(T, dtype=torch.bool, device=dev)
    stale[idx] = True
    allow_cache = (col_pos[None, :] < idx[:, None]) & ~stale[None, :]                # [R, T]
    allow_new = idx[None, :] <= idx[:, None]                                          # [R, R]
    allow = torch.cat((allow_cache, allow_new), dim=1)
    dtype = cache.layers[0].keys.dtype
    mask = torch.zeros(R, T + R, dtype=dtype, device=dev).masked_fill(~allow, torch.finfo(dtype).min)[None, None]
    with torch.no_grad():
        model(input_ids=ids, position_ids=pos, past_key_values=cache, attention_mask=mask, use_cache=True,
              logits_to_keep=1)
    for lay in cache.layers:
        lay.keys[:, :, idx] = lay.keys[:, :, T:T + R]
        lay.values[:, :, idx] = lay.values[:, :, T:T + R]
    cache.crop(-R)                                   # drop the appended copies (transformers 5 API)
    return cache
