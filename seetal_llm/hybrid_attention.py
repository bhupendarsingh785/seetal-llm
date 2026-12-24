"""hybrid_attention.py — causal linear attention + hybrid (global/linear).

v0.4 ZIP truncation me kho gaya tha. Tests se rebuild (24 Dec 2026).

  CausalLinearAttention(dim, heads)               — causal, O(T) cumsum
  HybridAttention(dim, heads, layer_idx, global_every=4)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from seetal_llm.torch_model import GroupedQueryAttention


class CausalLinearAttention(nn.Module):
    """Linear attention: φ(q)ᵀ Σ_{i≤t} φ(k_i) v_iᵀ — cumsum se causal."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim {dim} heads {heads} se divide nahi hota")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x, cache=None, return_cache=False):
        """cache = (S, z) — linear attention ka cumulative state."""
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.heads, self.head_dim)
        k = self.k_proj(x).view(B, T, self.heads, self.head_dim)
        v = self.v_proj(x).view(B, T, self.heads, self.head_dim)

        q = F.elu(q) + 1.0
        k = F.elu(k) + 1.0

        kv = torch.einsum('bthd,bthe->bthde', k, v).cumsum(dim=1)   # (B,T,H,d,e)
        z = k.cumsum(dim=1)                                          # (B,T,H,d)
        if cache is not None:
            S0, z0 = cache
            kv = kv + S0.unsqueeze(1)
            z = z + z0.unsqueeze(1)

        num = torch.einsum('bthd,bthde->bthe', q, kv)
        den = torch.einsum('bthd,bthd->bth', q, z).unsqueeze(-1) + 1e-6
        out = self.o_proj((num / den).reshape(B, T, D))
        if return_cache:
            return out, (kv[:, -1], z[:, -1])
        return out


class HybridAttention(nn.Module):
    """layer_idx % global_every == 0 -> global GQA, warna linear attention."""

    def __init__(self, dim: int, heads: int, layer_idx: int, global_every: int = 4):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim {dim} heads {heads} se divide nahi hota")
        if global_every < 1:
            raise ValueError("global_every >= 1 chahiye")
        self.is_global = (layer_idx % global_every == 0)
        self.attn = (GroupedQueryAttention(dim, heads, heads) if self.is_global
                     else CausalLinearAttention(dim, heads))

    def forward(self, x):
        out = self.attn(x)
        if isinstance(out, tuple):
            out = out[0]
        return out

__all__ = ["CausalLinearAttention", "HybridAttention"]
