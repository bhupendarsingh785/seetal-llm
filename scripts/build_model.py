#!/usr/bin/env python3
"""build_model.py — checkpoint na ho to chhota model banao.

CI ke liye. Checkpoint mile to kuch nahi karta.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CKPT = os.path.join(ROOT, "checkpoints", "model.npz")


def main():
    if os.path.exists(CKPT):
        print(f"checkpoint maujood: {CKPT}")
        return 0
    sys.path.insert(0, ROOT)
    import numpy as np
    from seetal_llm.modern import ModernTransformer
    from seetal_llm.tokenizer import train_tokenizer

    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    corpus = os.path.join(ROOT, "data", "corpus.txt")
    if os.path.exists(corpus):
        text = open(corpus, encoding="utf-8").read()
    else:
        text = ("seetal hindi test corpus " * 800)
    tok = train_tokenizer(text, vocab_size=600)
    m = ModernTransformer(tok.get_vocab_size(), d_model=64, n_heads=4,
                          n_kv_heads=2, n_layers=3, max_len=64, seed=1)
    m.save(CKPT)
    print(f"model banaya: {CKPT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
