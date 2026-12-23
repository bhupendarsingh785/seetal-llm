#!/usr/bin/env python3
"""export_web.py — model ko browser ke liye export karo.

## Kyun

Chromium me model **khud chal sake** — koi Python server nahi, koi API
nahi. Yeh prompt §2 ka asli matlab hai: apna model, apna inference.

## Kya export hota hai

- weights: float32 -> base64 (compact, binary-safe)
- config: JSON (dims, heads, vocab)
- tokenizer vocab: JSON (id -> bytes)

## Size

778K params = ~3.1 MB float32 -> ~4.2 MB base64.
Chhote model (100K) = ~400 KB -> 540 KB base64. Browser-friendly.

    python3 scripts/export_web.py [--model checkpoints/model.npz] [--out web]
"""
import argparse
import base64
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def export(model_path, out_dir, tok_path=None):
    from seetal_llm.modern import ModernTransformer

    m = ModernTransformer.load(model_path)
    os.makedirs(out_dir, exist_ok=True)

    weights = {}
    total = 0
    for k, v in m.p.items():
        arr = np.ascontiguousarray(v, dtype=np.float32)
        weights[k] = base64.b64encode(arr.tobytes()).decode('ascii')
        total += arr.size

    meta = {
        'vocab_size': m.vocab_size,
        'd_model': m.d_model,
        'n_heads': m.n_heads,
        'n_kv_heads': m.n_kv_heads,
        'n_layers': m.n_layers,
        'max_len': m.max_len,
        'd_head': m.d_head,
        'gqa': m.gqa,
        'hidden': m.hidden,
        'params': int(total),
    }

    payload = {'meta': meta, 'weights': weights}

    # tokenizer vocab — id -> bytes (base64)
    #
    # BUG THA: sirf ScratchBPE ka vocab export hota tha (`if 'merges'`).
    # Model HF tokenizer use karta hai -> vocab khaali -> browser me
    # decode() '' deta tha. Naapa: output sirf prompt dikha raha tha.
    vocab = {}
    if tok_path:
        # 1) HF tokenizer — get_vocab() se
        try:
            from tokenizers import Tokenizer as HFTok
            hf = HFTok.from_file(tok_path + '.json')
            hv = hf.get_vocab()

            # ByteLevel BPE: token string me bytes UNICODE CHARS me mapped
            # hain (jaise 'Ġ' = space, 'à¤¹' = UTF-8 bytes for 'ह').
            # Direct .encode() karne se GALAT bytes milte hain.
            # Inverse mapping chahiye — GPT-2 ka bytes_to_unicode ka ulta.
            bs = (list(range(ord('!'), ord('~') + 1)) +
                  list(range(ord('¡'), ord('¬') + 1)) +
                  list(range(ord('®'), ord('ÿ') + 1)))
            cs = bs[:]
            n = 0
            for b in range(256):
                if b not in bs:
                    bs.append(b)
                    cs.append(256 + n)
                    n += 1
            char_to_byte = {chr(c): b for b, c in zip(bs, cs)}

            for token, tid in hv.items():
                raw = bytes(char_to_byte.get(ch, ord(ch) & 0xFF) for ch in token)
                vocab[str(tid)] = base64.b64encode(raw).decode('ascii')
            print(f'  vocab: HF tokenizer se {len(vocab)} entry (ByteLevel decoded)')
        except Exception:
            # 2) ScratchBPE fallback
            try:
                with open(tok_path + '.json', encoding='utf-8') as f:
                    td = json.load(f)
                if 'merges' in td:
                    v = {i: bytes([i]) for i in range(256)}
                    for a, b, i in td['merges']:
                        v[i] = v.get(a, b'') + v.get(b, b'')
                    vocab = {str(i): base64.b64encode(b).decode('ascii')
                             for i, b in v.items()}
                    print(f'  vocab: ScratchBPE se {len(vocab)} entry')
            except Exception as e:
                print(f'  tokenizer warn: {e}', file=sys.stderr)

    payload['vocab'] = vocab

    out_path = os.path.join(out_dir, 'model.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, separators=(',', ':'))

    size = os.path.getsize(out_path)
    print(f'exported: {out_path}')
    print(f'  params: {total:,}')
    print(f'  size:   {size / 1024 / 1024:.2f} MB')
    print(f'  layers: {m.n_layers} | d_model: {m.d_model} | heads: {m.n_heads}/{m.n_kv_heads}')
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=os.path.join(ROOT, 'checkpoints', 'model.npz'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'web'))
    ap.add_argument('--tok', default=None)
    a = ap.parse_args()
    tok = a.tok or os.path.join(ROOT, 'checkpoints', 'tokenizer')
    if not os.path.exists(a.model):
        print(f'model nahi mila: {a.model}', file=sys.stderr)
        return 1
    return export(a.model, a.out, tok)


if __name__ == '__main__':
    sys.exit(main())
