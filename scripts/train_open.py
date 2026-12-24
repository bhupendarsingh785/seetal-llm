#!/usr/bin/env python3
"""train_open.py — open-source corpus par SEETAL train karo (val loss ke saath).

    python3 scripts/train_open.py --steps 2000 --d-model 64 --layers 3

Kya karta hai:
  1. data/corpus-open.txt padho, tokenizer banao (BPE)
  2. train + val encode
  3. train() se train karo
  4. **val loss + perplexity** naapo (train se alag data)
  5. checkpoint + reports/train-open.json

Honest note: chhota model, chhota corpus. Yeh "language competence" ka
saboot nahi — sirf ek reproducible baseline hai.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from seetal_llm.modern import ModernTransformer      # noqa: E402
from seetal_llm.tokenizer import train_tokenizer     # noqa: E402
from seetal_llm.train import train, cross_entropy, get_batch  # noqa: E402

CKPT = os.environ.get("SEETAL_LLM_CKPT") or os.path.join(ROOT, "checkpoints")


def val_loss(model, ids, block, batch_size, n_batches=20, seed=123):
    """Val set par average cross-entropy + perplexity."""
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(n_batches):
        x, y = get_batch(ids, block, batch_size, rng)
        logits = model.forward(x)
        loss, _ = cross_entropy(logits, y)
        losses.append(float(loss))
    m = float(np.mean(losses))
    return m, float(np.exp(min(m, 20)))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "corpus-open.txt"))
    ap.add_argument("--val", default=os.path.join(ROOT, "data", "corpus-open-val.txt"))
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--vocab", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    text = open(a.data, encoding="utf-8").read()
    vtext = open(a.val, encoding="utf-8").read()
    print(f"train: {len(text):,} chars | val: {len(vtext):,} chars")

    tok = train_tokenizer(text, vocab_size=a.vocab)
    ids = np.array(tok.encode(text), dtype=np.int64)
    vids = np.array(tok.encode(vtext), dtype=np.int64)
    print(f"tokens: train {len(ids):,} | val {len(vids):,} | vocab {int(ids.max())+1}")

    m = ModernTransformer(int(ids.max()) + 1, d_model=a.d_model, n_heads=a.heads,
                          n_kv_heads=max(1, a.heads // 4), n_layers=a.layers,
                          max_len=a.block, seed=a.seed)
    print(f"params: {m.n_params():,}")

    v0, p0 = val_loss(m, vids, a.block, a.batch)
    print(f"val (pehle): loss {v0:.3f}  ppl {p0:.1f}")

    t0 = time.time()
    hist = train(m, ids, steps=a.steps, block=a.block, batch_size=a.batch,
                 lr=a.lr, warmup=max(10, a.steps // 20), seed=a.seed,
                 log_every=max(1, a.steps // 10), eval_every=0)
    secs = time.time() - t0

    v1, p1 = val_loss(m, vids, a.block, a.batch)
    print(f"val (baad me): loss {v1:.3f}  ppl {p1:.1f}")
    print(f"time {secs:.1f}s | loss {hist['loss'][0]:.3f} -> {hist['final']:.3f}")

    os.makedirs(CKPT, exist_ok=True)
    m.save(os.path.join(CKPT, "model.npz"))
    from seetal_llm.cli import _save_tok
    _save_tok(tok, os.path.join(CKPT, "tokenizer"))

    rep = {
        "when": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "data": os.path.basename(a.data),
        "train_chars": len(text), "val_chars": len(vtext),
        "train_tokens": int(len(ids)), "val_tokens": int(len(vids)),
        "vocab": int(ids.max()) + 1,
        "params": int(m.n_params()),
        "d_model": a.d_model, "layers": a.layers, "block": a.block,
        "batch": a.batch, "steps": a.steps, "lr": a.lr, "seed": a.seed,
        "val_loss_before": round(v0, 4), "val_ppl_before": round(p0, 2),
        "val_loss_after": round(v1, 4), "val_ppl_after": round(p1, 2),
        "train_loss_first": round(float(hist["loss"][0]), 4),
        "train_loss_final": round(float(hist["final"]), 4),
        "seconds": round(secs, 1),
        "note": "chhota model + chhota open corpus — baseline, competence ka saboot nahi",
    }
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    with open(os.path.join(ROOT, "reports", "train-open.json"), "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=1, ensure_ascii=False)
    print("report: reports/train-open.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
