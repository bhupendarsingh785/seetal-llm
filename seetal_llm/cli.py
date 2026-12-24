#!/usr/bin/env python3
"""cli.py — seetal-llm command line.

    python3 -m seetal_llm.cli train  --data data/corpus.txt --steps 600
    python3 -m seetal_llm.cli gen    "सीखना" --tokens 30
    python3 -m seetal_llm.cli info
"""


# Public API — kya bahar se use ho sakta hai
__all__ = [
    'CKPT',
    'ROOT',
    'cmd_gen',
    'cmd_info',
    'cmd_train',
    'main',
]

import argparse
import os
import sys
import time

import numpy as np

from .tokenizer import train_tokenizer, ScratchBPE, HFTokenizer
from .model import Transformer
from .modern import ModernTransformer
from .train import train
from .generate import generate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# CHECKPOINT DIR — env var se override ho sakta hai.
#
# BUG THA: tests `checkpoints/model.npz` par likh dete the aur ASLI
# trained model overwrite ho jaata tha. Naapa: test ke baad checkpoint
# vocab 254 / d=16 ho gaya tha, jabki asli model vocab 443 / d=64.
# FIX: SEETAL_LLM_CKPT env var — tests apna temp dir dete hain.
CKPT = os.environ.get('SEETAL_LLM_CKPT') or os.path.join(ROOT, 'checkpoints')


def _save_tok(tok, path):
    """Tokenizer save — HF ya scratch."""
    if isinstance(tok, HFTokenizer):
        tok.save(path + '.json')
    else:
        tok.save(path + '.json')


def _load_tok(path):
    """Tokenizer load — pehle HF, phir scratch."""
    try:
        return HFTokenizer.load(path + '.json')
    except Exception:
        return ScratchBPE.load(path + '.json')


def _load_model(path):
    """Modern ya purana — jo saved hai wahi load karo."""
    d = np.load(path)
    meta = d['_meta']
    # modern me 6 meta, purane me 5
    if len(meta) >= 6:
        return ModernTransformer.load(path)
    return Transformer.load(path)


def cmd_train(a):
    text = open(a.data, encoding='utf-8').read()
    print(f'data: {len(text)} chars')
    tok = train_tokenizer(text, vocab_size=a.vocab)
    ids = np.array(tok.encode(text))
    print(f'tokens: {len(ids)} | vocab: {int(ids.max()) + 1}')

    # MODERN architecture — RMSNorm + RoPE + SwiGLU + GQA
    if a.arch == 'modern':
        m = ModernTransformer(int(ids.max()) + 1, d_model=a.d_model, n_heads=a.heads,
                              n_kv_heads=max(1, a.heads // 4), n_layers=a.layers,
                              max_len=a.block, seed=a.seed)
    else:
        m = Transformer(int(ids.max()) + 1, d_model=a.d_model, n_heads=a.heads,
                        n_layers=a.layers, max_len=a.block, seed=a.seed)
    print(f'params: {m.n_params():,}')

    t0 = time.time()
    hist = train(m, ids, steps=a.steps, block=a.block, batch_size=a.batch,
                 lr=a.lr, warmup=max(10, a.steps // 20), seed=a.seed)
    print(f'time: {time.time() - t0:.1f}s')
    if hist['loss']:
        print(f"loss: {hist['loss'][0]:.3f} -> {hist['final']:.3f}")

    os.makedirs(CKPT, exist_ok=True)
    m.save(os.path.join(CKPT, 'model.npz'))
    _save_tok(tok, os.path.join(CKPT, 'tokenizer'))
    print(f'saved: {CKPT}/model.npz')
    return 0


def cmd_gen(a):
    mp = os.path.join(CKPT, 'model.npz')
    if not os.path.exists(mp):
        print('model nahi mila — pehle train karo')
        return 1
    m = _load_model(mp)
    tok = _load_tok(os.path.join(CKPT, 'tokenizer'))
    print(generate(m, tok, a.prompt, max_new=a.tokens, temperature=a.temp,
                   top_k=a.top_k, seed=a.seed))
    return 0


def cmd_info(a):
    mp = os.path.join(CKPT, 'model.npz')
    if not os.path.exists(mp):
        print('koi checkpoint nahi')
        return 1
    m = _load_model(mp)
    print(f'params:   {m.n_params():,}')
    print(f'd_model:  {m.d_model}')
    print(f'heads:    {m.n_heads}')
    print(f'layers:   {m.n_layers}')
    print(f'max_len:  {m.max_len}')
    print(f'vocab:    {m.vocab_size}')
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog='seetal-llm')
    sub = p.add_subparsers(dest='cmd', required=True)

    t = sub.add_parser('train', help='model train karo')
    t.add_argument('--data', default=os.path.join(ROOT, 'data', 'corpus.txt'))
    t.add_argument('--steps', type=int, default=600)
    t.add_argument('--block', type=int, default=32)
    t.add_argument('--batch', type=int, default=4)
    t.add_argument('--lr', type=float, default=3e-3)
    t.add_argument('--d-model', type=int, default=64)
    t.add_argument('--heads', type=int, default=4)
    t.add_argument('--layers', type=int, default=3)
    t.add_argument('--vocab', type=int, default=400)
    t.add_argument('--seed', type=int, default=7)
    t.add_argument('--arch', choices=['modern', 'basic'], default='modern',
                   help='modern = RMSNorm+RoPE+SwiGLU+GQA (default)')
    t.set_defaults(fn=cmd_train)

    g = sub.add_parser('gen', help='text generate karo')
    g.add_argument('prompt')
    g.add_argument('--tokens', type=int, default=40)
    g.add_argument('--temp', type=float, default=0.8)
    g.add_argument('--top-k', type=int, default=40)
    g.add_argument('--seed', type=int, default=None)
    g.set_defaults(fn=cmd_gen)

    i = sub.add_parser('info', help='model ki jaankari')
    i.set_defaults(fn=cmd_info)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == '__main__':
    sys.exit(main())
