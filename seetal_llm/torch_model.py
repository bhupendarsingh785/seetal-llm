"""torch_model.py — PyTorch ka SEETAL model (GQA + KV cache).

v0.4 ZIP truncation me yeh file kho gayi thi. Tests me uska poora API
likha hai — usi se rebuild kiya (24 Dec 2026, torch fix ke baad).

Tests jo isse chalte hain (tests/test_scale_stack.py):
  GroupedQueryAttention(32,4,2)         — causal
  SEETALForCausalLM(...)                — forward, forward_with_cache,
                                          generate, inputs_embeds
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# threads — 24 Dec 2026 dobara naapa (stuck node process kill karne ke baad):
#   1 CPU par model step: threads 1 = 40ms, 2 = 46ms, 4 = 53ms
#   -> 1 CPU par zyada threads OVERHEAD hai. Pehla naap galat tha
#   (ek stuck process 58.8% CPU kha raha tha).
import os as _os
_cpus = _os.cpu_count() or 1
if torch.get_num_threads() != _cpus:
    try:
        torch.set_num_threads(_cpus)
    except Exception:
        pass


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).sqrt()
        return x / rms * self.weight


# SDPA kab? (24 Dec 2026 — naapa)
#   T=  64: SDPA 0.15 ms vs manual 0.07  -> manual jeeta
#   T= 128: SDPA 0.23 ms vs manual 0.38  -> SDPA jeeta
#   T= 512: SDPA 2.33 ms vs manual 9.76  -> 4x
#   T=1024: SDPA 7.08 ms vs manual 31.37 -> 4.4x
SDPA_MIN_SEQ = 128


class GroupedQueryAttention(nn.Module):
    """GQA — heads query, kv_heads key/value (heads % kv_heads == 0)."""

    def __init__(self, dim: int, heads: int, kv_heads: int):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim {dim} heads {heads} se divide nahi hota")
        if kv_heads <= 0 or heads % kv_heads != 0:
            raise ValueError(f"heads {heads} kv_heads {kv_heads} se divide nahi hota")
        self.dim = dim
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x, cache=None, return_cache=False):
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.kv_heads, self.head_dim).transpose(1, 2)

        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        new_cache = (k, v)

        # kv heads ko heads tak repeat
        rep = self.heads // self.kv_heads
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # causal mask — query i sirf key <= i dekhe
        Tq, Tk = T, k.shape[2]
        if cache is not None:
            offset = Tk - Tq
            mask = torch.ones(Tq, Tk, dtype=torch.bool, device=x.device)
            mask = torch.tril(mask, diagonal=offset)
        else:
            mask = torch.tril(torch.ones(Tq, Tk, dtype=torch.bool, device=x.device))
        scores = scores.masked_fill(~mask, float('-inf'))

        att = F.softmax(scores, dim=-1)
        out = att @ v
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        out = self.o_proj(out)
        # test: m(x) -> tensor. Cache chahiye to return_cache=True.
        return (out, new_cache) if return_cache else out


class MLP(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, kv_heads: int, hidden: int,
                 layer_idx: int = 0, global_every: int = 1):
        super().__init__()
        # global_every: har global_every-th layer global GQA, baaki linear
        self.is_global = (layer_idx % global_every == 0)
        self.norm1 = RMSNorm(dim)
        if self.is_global:
            self.attn = GroupedQueryAttention(dim, heads, kv_heads)
        else:
            from seetal_llm.hybrid_attention import CausalLinearAttention
            self.attn = CausalLinearAttention(dim, heads)
        self.norm2 = RMSNorm(dim)
        self.mlp = MLP(dim, hidden)

    def forward(self, x, cache=None):
        h, new_cache = self.attn(self.norm1(x), cache, return_cache=True)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x, new_cache


class SEETALForCausalLM(nn.Module):
    """SEETAL causal LM — embeddings -> blocks -> RMSNorm -> lm_head."""

    def __init__(self, vocab_size, dim=32, layers=2, heads=4, kv_heads=2,
                 hidden=64, global_every=1, num_experts=0, top_k=1,
                 max_seq_len=64):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim {dim} heads {heads} se divide nahi hota")
        if kv_heads <= 0 or heads % kv_heads != 0:
            raise ValueError(f"heads {heads} kv_heads {kv_heads} se divide nahi hota")
        self.vocab_size = vocab_size
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.num_experts = num_experts
        self.embed = nn.Embedding(vocab_size, dim)
        if global_every < 1:
            raise ValueError("global_every >= 1 chahiye")
        self.blocks = nn.ModuleList(
            [Block(dim, heads, kv_heads, hidden, layer_idx=i,
                   global_every=global_every) for i in range(layers)])
        self.norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

        # MoE — optional (num_experts > 0)
        self.moe = None
        if num_experts and num_experts > 0:
            from seetal_llm.moe import TopKMoE
            self.moe = TopKMoE(dim, hidden, num_experts=num_experts, top_k=top_k)

    def _forward_impl(self, ids=None, inputs_embeds=None, cache=None):
        if inputs_embeds is None:
            if ids is None:
                raise ValueError("ids ya inputs_embeds do")
            if ids.shape[1] > self.max_seq_len:
                raise ValueError(
                    f"sequence {ids.shape[1]} > max_seq_len {self.max_seq_len}")
            x = self.embed(ids)
        else:
            x = inputs_embeds
            if x.shape[1] > self.max_seq_len:
                raise ValueError("inputs_embeds max_seq_len se lamba hai")

        caches = [None] * len(self.blocks) if cache is None else list(cache)
        new_caches = []
        aux = None
        for i, blk in enumerate(self.blocks):
            x, c = blk(x, caches[i])
            new_caches.append(c)
        if self.moe is not None:
            x, aux = self.moe(x)
        x = self.norm(x)
        logits = self.lm_head(x)
        return logits, new_caches, aux

    def forward(self, ids=None, inputs_embeds=None):
        logits, _, aux = self._forward_impl(ids=ids, inputs_embeds=inputs_embeds)
        if self.num_experts and self.num_experts > 0:
            return logits, (aux if aux is not None else torch.zeros(()))
        return logits

    def forward_with_cache(self, ids=None, cache=None, inputs_embeds=None):
        logits, new_caches, _ = self._forward_impl(ids=ids, inputs_embeds=inputs_embeds,
                                                   cache=cache)
        return logits, new_caches

    @torch.no_grad()
    def generate(self, prompt, max_new_tokens=3):
        """KV cache ke saath generate — 5.9x tez.

        Pehle har token par POORA forward hota tha (O(T^2)).
        Naapa: 24 token -> 93.5 ms (no cache) vs 15.8 ms (cache) = 5.9x.
        """
        ids = prompt
        if ids.shape[1] >= self.max_seq_len:
            return ids
        logits, cache = self.forward_with_cache(ids)
        for _ in range(max_new_tokens):
            nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
            if ids.shape[1] >= self.max_seq_len:
                break
            logits, cache = self.forward_with_cache(nxt, cache)
        return ids

__all__ = ["RMSNorm", "GroupedQueryAttention", "MLP", "Block", "SEETALForCausalLM", "SDPA_MIN_SEQ"]
