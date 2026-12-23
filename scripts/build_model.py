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
        # Placeholder — kaafi lamba chahiye BPE training ke liye.
        text = ('seetal hindi test corpus seekhna galti se jeekhne badh '
                'hindi varnamala shabd vakya ganit bhautik rasayan ') * 800
    tok = train_tokenizer(text, vocab_size=600)

    # TOKENIZER KA TYPE BADALTA HAI — do bug isse hue:
    #   CI (run 51387339470): 'ScratchBPE' has no attribute 'get_vocab_size'
    #   local:                'HFTokenizer' has no attribute 'vocab_size'
    #
    # Kyun: `train_tokenizer` tokenizers library mile to HFTokenizer
    # deta hai, warna ScratchBPE. Dono ke attributes alag hain.
    #
    # FIX: teenon naam try karo, jo mile woh use karo.
    # HFTokenizer ke andar asli tokenizer `.tok` me hai — wahan
    # get_vocab_size() milta hai. ScratchBPE me seedha .vocab_size.
    vsize = None
    candidates = [tok]
    if getattr(tok, "tok", None) is not None:
        candidates.insert(0, tok.tok)          # andar wala pehle
    for obj in candidates:
        for attr in ("get_vocab_size", "vocab_size", "size"):
            v = getattr(obj, attr, None)
            if v is None:
                continue
            vsize = v() if callable(v) else v
            if vsize:
                break
        if vsize:
            break
    if not vsize:
        raise SystemExit(f"tokenizer ka vocab size nahi mila: {type(tok).__name__}")
    print(f"tokenizer: {type(tok).__name__} | vocab {vsize}")

    m = ModernTransformer(int(vsize), d_model=64, n_heads=4,
                          n_kv_heads=2, n_layers=3, max_len=64, seed=1)
    m.save(CKPT)
    # TOKENIZER BHI SAVE KARO — model ke saath, warna mismatch.
    #
    # BUG: model placeholder corpus se banta tha (vocab 118), par
    # truth_check committed tokenizer (443) use karta tha ->
    # 'index 224 out of bounds for axis 0 with size 118' (CI run 51388356401).
    # Tokenizer aur model ka vocab HAMESHA match karna chahiye.
    tok_path = os.path.join(os.path.dirname(CKPT), "tokenizer.json")
    try:
        tok.save(tok_path)
        print(f"tokenizer banaya: {tok_path}")
    except Exception as e:
        print(f"tokenizer save fail: {e}")
    print(f"model banaya: {CKPT} (vocab {vsize})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
