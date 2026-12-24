"""train.py — simple training loop (single-process, CPU).

v0.4 ZIP truncation me kho gaya tha. Tests se rebuild (24 Dec 2026).

  train_loop(model, loader, steps=1, parallelism='none', precision='fp32',
             log_every=1, checkpoint_dir=d, resume_from=None)
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F


def _loss(logits, labels):
    if isinstance(logits, tuple):
        logits = logits[0]
    if logits.dim() == 3:
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)),
                               labels.reshape(-1))
    return F.cross_entropy(logits, labels.reshape(-1))


def train_loop(model, loader, steps=1, parallelism="none", precision="fp32",
               log_every=1, checkpoint_dir=None, resume_from=None,
               lr=1e-3, device="cpu"):
    """steps tak train karo. checkpoint_dir ho to step-<n>.pt save karo."""
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    start_step = 0
    if resume_from:
        ck = torch.load(resume_from, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        start_step = int(ck.get("step", 0))

    model.train()
    it = iter(loader)
    for step in range(start_step + 1, steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        ids = batch["input_ids"].to(device)
        labels = batch.get("labels", ids).to(device)

        opt.zero_grad()
        out = model(ids)
        loss = _loss(out, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if checkpoint_dir and log_every and step % log_every == 0:
            os.makedirs(checkpoint_dir, exist_ok=True)
            path = os.path.join(checkpoint_dir, f"step-{step}.pt")
            torch.save({"model": model.state_dict(),
                        "optimizer": opt.state_dict(),
                        "step": step}, path)
    return {"steps": steps, "loss": float(loss.detach())}

__all__ = ["train_loop"]
