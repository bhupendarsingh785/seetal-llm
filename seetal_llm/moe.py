"""moe.py — Top-K Mixture of Experts (PyTorch).

v0.4 ZIP truncation me kho gaya tha. Tests se rebuild (24 Dec 2026).

  TopKMoE(dim, hidden, num_experts=4, top_k=2)
    forward(x) -> (y, aux)
    y.shape == x.shape · aux finite · router.weight.grad
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TopKMoE(nn.Module):
    def __init__(self, dim: int, hidden: int, num_experts: int = 4, top_k: int = 2):
        super().__init__()
        if num_experts < 2:
            raise ValueError(f"num_experts {num_experts} — kam se kam 2 chahiye")
        if top_k < 1 or top_k > num_experts:
            raise ValueError(f"top_k {top_k} num_experts {num_experts} ke andar hona chahiye")
        self.dim = dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(dim, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [nn.Sequential(nn.Linear(dim, hidden, bias=False),
                           nn.GELU(),
                           nn.Linear(hidden, dim, bias=False))
             for _ in range(num_experts)])

    def forward(self, x):
        B, T, D = x.shape
        flat = x.reshape(-1, D)                       # (N, D)
        logits = self.router(flat)                    # (N, E)
        probs = F.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, self.top_k, dim=-1)

        out = torch.zeros_like(flat)
        for e in range(self.num_experts):
            mask = (topk_idx == e).any(dim=-1)        # is expert ko kitne token gaye
            if not mask.any():
                continue
            w = (topk_vals * (topk_idx == e)).sum(dim=-1, keepdim=True)
            out[mask] += w[mask] * self.experts[e](flat[mask])

        # load-balancing aux loss (Switch Transformer style)
        frac = torch.zeros(self.num_experts, device=x.device, dtype=probs.dtype)
        for e in range(self.num_experts):
            frac[e] = (topk_idx == e).float().mean()
        aux = self.num_experts * (frac * probs.mean(dim=0)).sum()

        return out.reshape(B, T, D), aux

__all__ = ["TopKMoE"]
