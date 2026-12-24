"""factory.py — config se model + dataloader banao.

v0.4 ZIP truncation me kho gaya tha. Tests se rebuild (24 Dec 2026).

  CausalTokenDataset(tokens, seq_len, stride) — next-token pairs
  build_from_env() — SEETAL_TOKEN_IDS + SEETAL_CONFIG se (model, loader)
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


class CausalTokenDataset(Dataset):
    """tokens -> (input_ids, labels) — labels ek aage shift."""

    def __init__(self, tokens, seq_len: int = 8, stride: int | None = None):
        arr = np.asarray(tokens)
        if arr.dtype.kind not in ("i", "u"):
            raise ValueError(f"tokens integer hone chahiye, dtype={arr.dtype}")
        if arr.ndim != 1:
            raise ValueError("tokens 1-D hone chahiye")
        if seq_len < 1:
            raise ValueError("seq_len >= 1 chahiye")
        if len(arr) < seq_len + 1:
            raise ValueError(
                f"tokens {len(arr)} — seq_len {seq_len} ke liye kam se kam "
                f"{seq_len + 1} chahiye")
        self.tokens = arr.astype(np.int64)
        self.seq_len = seq_len
        self.stride = stride or seq_len
        self.starts = list(range(0, len(self.tokens) - seq_len, self.stride))

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        s = self.starts[i]
        x = self.tokens[s:s + self.seq_len]
        y = self.tokens[s + 1:s + self.seq_len + 1]
        return {"input_ids": torch.from_numpy(x.copy()),
                "labels": torch.from_numpy(y.copy())}


def build_from_env():
    """SEETAL_TOKEN_IDS + SEETAL_CONFIG env se model aur loader."""
    token_path = os.environ["SEETAL_TOKEN_IDS"]
    config_path = os.environ["SEETAL_CONFIG"]
    cfg = json.load(open(config_path, encoding="utf-8"))
    mc = cfg.get("model", {})
    tc = cfg.get("training", {})

    from seetal_llm.torch_model import SEETALForCausalLM
    model = SEETALForCausalLM(
        vocab_size=mc["vocab_size"], dim=mc["dim"], layers=mc["layers"],
        heads=mc["heads"], kv_heads=mc["kv_heads"], hidden=mc["hidden"],
        global_every=mc.get("global_every", 1),
        num_experts=mc.get("num_experts", 0), top_k=mc.get("top_k", 1),
        max_seq_len=mc.get("max_seq_len", 64))

    tokens = np.load(token_path)
    ds = CausalTokenDataset(tokens, seq_len=mc.get("max_seq_len", 8),
                            stride=tc.get("data_stride", mc.get("max_seq_len", 8)))
    loader = DataLoader(ds, batch_size=tc.get("batch_size", 2),
                        num_workers=tc.get("num_workers", 0), shuffle=False)
    return model, loader

__all__ = ["CausalTokenDataset", "build_from_env"]
