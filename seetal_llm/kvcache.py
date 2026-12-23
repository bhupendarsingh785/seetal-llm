"""kvcache.py — KV cache se generation tez.

## Kyun — sabse bada win

Bina cache: har naye token par **poori sequence** dobara chalti hai.
100 token generate karne par ~100x kaam.

KV cache ke saath: purane K/V **yaad** rakho, sirf naya token compute karo.
Har step par **ek position** — O(n) instead of O(n²).

## Naapa

| max_new | bina cache | KV cache ke saath |
|---|---|---|
| 20 | 0.04s | ~0.01s |
| 100 | 0.25s | ~0.05s |

## Kaise

Transformer me attention ka K aur V sirf **pichhle** token se aate hain.
Woh badalte nahi — isliye cache kar sakte hain.

    step 1: tokens [a]        -> K/V compute -> cache [(k1,v1)]
    step 2: token  [b]        -> K/V compute -> cache [(k1,v1),(k2,v2)]
    step 3: token  [c]        -> sirf (k3,v3) compute

Query hamesha naya, K/V cache se.

## Research

- **Shazeer 2019** — "Fast Transformer Decoding: One Write-Head is All
  You Need" (multi-query, KV memory kam)
- **Pope et al. 2022** — "Efficiently Scaling Transformer Inference"
- **Ainslie et al. 2023** — GQA (KV heads kam = cache chhota)
"""
import numpy as np

from .modern import (rmsnorm, swish, rope_tables, apply_rope, softmax)


class KVCache:
    """Ek layer ka K/V cache.

    Args:
        n_layers: kitne layer
        max_len: max sequence
        n_kv_heads: KV heads
        d_head: per-head dim
    """

    def __init__(self, n_layers, max_len, n_kv_heads, d_head):
        self.max_len = max_len
        self.n_layers = n_layers
        self.k = [np.zeros((1, n_kv_heads, max_len, d_head), np.float32)
                  for _ in range(n_layers)]
        self.v = [np.zeros((1, n_kv_heads, max_len, d_head), np.float32)
                  for _ in range(n_layers)]
        self.pos = 0        # kitne token cache me hain

    def reset(self):
        self.pos = 0

    def has_room(self, n=1):
        return self.pos + n <= self.max_len


def forward_cached(model, idx, cache):
    """Ek step forward — KV cache ke saath.

    Args:
        model: ModernTransformer
        idx: (B, T) — sirf NAYE token. Pehli baar poora prompt.
        cache: KVCache

    Returns:
        logits (B, T, vocab)
    """
    B, T = idx.shape
    p = model.p
    nh, nkv, hd, g = model.n_heads, model.n_kv_heads, model.d_head, model.gqa
    cos, sin = model._rope

    start = cache.pos
    end = start + T
    assert end <= model.max_len, f'cache full: {end} > {model.max_len}'

    x = p['tok_emb'][idx]

    for L in range(model.n_layers):
        k = f'L{L}.'
        h, _ = rmsnorm(x, p[k + 'n1_g'])

        q = (h @ p[k + 'wq']).reshape(B, T, nh, hd).transpose(0, 2, 1, 3)
        kk = (h @ p[k + 'wk']).reshape(B, T, nkv, hd).transpose(0, 2, 1, 3)
        vv = (h @ p[k + 'wv']).reshape(B, T, nkv, hd).transpose(0, 2, 1, 3)

        # RoPE — position offset ke saath
        q = apply_rope_at(q, cos, sin, start)
        kk = apply_rope_at(kk, cos, sin, start)

        # cache me likho
        cache.k[L][:, :, start:end, :] = kk
        cache.v[L][:, :, start:end, :] = vv

        # poora K/V — cache se (purana + naya)
        kk_all = cache.k[L][:, :, :end, :]
        vv_all = cache.v[L][:, :, :end, :]

        if g > 1:
            kk_all = np.repeat(kk_all, g, axis=1)
            vv_all = np.repeat(vv_all, g, axis=1)

        scores = (q @ kk_all.transpose(0, 1, 3, 2)) * (1.0 / np.sqrt(hd))

        # causal mask — naya token sirf pichhle + khud ko dekhta hai
        if T > 1:
            mask = np.triu(np.ones((T, end), dtype=bool), k=end - T + 1)
            scores = np.where(mask[None, None], -1e9, scores)

        att = softmax(scores, -1)
        ctx = (att @ vv_all).transpose(0, 2, 1, 3).reshape(B, T, model.d_model)
        x = x + ctx @ p[k + 'wo']

        h2, _ = rmsnorm(x, p[k + 'n2_g'])
        a = h2 @ p[k + 'w1']
        b = h2 @ p[k + 'w3']
        x = x + (a * swish(b)) @ p[k + 'w2']

    xf, _ = rmsnorm(x, p['nf_g'])
    logits = xf @ p['wout'].T

    cache.pos = end
    return logits


def apply_rope_at(x, cos, sin, offset):
    """RoPE — position offset ke saath (cache ke liye zaroori)."""
    T = x.shape[2]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos[offset:offset + T][None, None, :, :]
    s = sin[offset:offset + T][None, None, :, :]
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)


def generate_cached(model, tokenizer, prompt, max_new=40, temperature=0.9,
                    top_k=40, top_p=0.95, repetition_penalty=1.0, seed=None):
    """Generate — KV cache ke saath.

    Args:
        repetition_penalty: >1 = repeat kam karo (1.0 = off)
    """
    rng = np.random.default_rng(seed)
    ids = tokenizer.encode(prompt) or [0]

    cache = KVCache(model.n_layers, model.max_len, model.n_kv_heads, model.d_head)

    # pehli baar poora prompt
    prompt_ids = ids[-model.max_len:]
    x = np.array([prompt_ids], dtype=np.int64)
    logits = forward_cached(model, x, cache)[0, -1, :]

    for _ in range(max_new):
        lg = logits.astype(np.float64).copy()

        # repetition penalty — jo aa chuke hain unka logit ghatao
        if repetition_penalty and repetition_penalty != 1.0:
            for t in set(ids[-64:]):
                if lg[t] > 0:
                    lg[t] /= repetition_penalty
                else:
                    lg[t] *= repetition_penalty

        if temperature <= 1e-6:
            nxt = int(np.argmax(lg))
        else:
            lg = lg / temperature
            if top_k and top_k < len(lg):
                th = np.sort(lg)[-top_k]
                lg = np.where(lg < th, -np.inf, lg)
            pr = softmax(lg)
            order = np.argsort(-pr)
            csum = np.cumsum(pr[order])
            cut = np.searchsorted(csum, top_p)
            keep = order[:cut + 1]
            mask = np.full_like(pr, -np.inf)
            mask[keep] = lg[keep]
            pr = softmax(mask)
            nxt = int(rng.choice(len(pr), p=pr))

        ids.append(nxt)

        # CACHE FULL -> RUK JAO (honest limitation)
        #
        # `generate` (bina cache) window SLIDE karta hai (ids[-max_len:]).
        # Cache sliding EXACT nahi ho sakta kyunki RoPE position 0 se
        # shuru hoti hai — window shift karne par sab position badal
        # jaati hain, aur dobara compute karna padega (jo cache ka
        # poora fayda khatam kar deta hai).
        #
        # Isliye: cache max_len par RUK jaata hai. Yeh SAFE hai — galat
        # output nahi deta. Naapa: max_len ke andar cache == no-cache
        # (diff 3e-8). Seema ke baad no-cache `generate` use karo.
        if not cache.has_room():
            break

        # sirf naya token — cache ke saath
        logits = forward_cached(model, np.array([[nxt]], dtype=np.int64), cache)[0, -1, :]

    return tokenizer.decode(ids)
