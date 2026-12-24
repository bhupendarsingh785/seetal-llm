"""generate.py — text generation, scratch se.

## Research

- **Holtzman et al. 2019** — nucleus (top-p) sampling
- **Fan et al. 2018** — top-k sampling
- Temperature — logits ka scaling
"""


# Public API — kya bahar se use ho sakta hai
__all__ = [
    'generate',
    'softmax_np',
]

import numpy as np


def softmax_np(x, t=1.0):
    x = x / max(t, 1e-6)
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def generate(model, tokenizer, prompt, max_new=40, temperature=0.9,
             top_k=40, top_p=0.95, seed=None):
    """Text generate karo.

    Args:
        model: Transformer
        tokenizer: encode/decode
        prompt: shuru ka text
        max_new: kitne naye token
        temperature: 0 = greedy, 1 = normal, >1 = creative
        top_k: sirf top-k token
        top_p: nucleus

    Returns:
        str — poora text
    """
    rng = np.random.default_rng(seed)
    ids = tokenizer.encode(prompt)
    if not ids:
        ids = [0]

    for _ in range(max_new):
        ctx = ids[-model.max_len:]
        x = np.array([ctx], dtype=np.int64)
        logits = model.forward(x)[0, -1, :]

        # temperature 0 = greedy
        if temperature <= 1e-6:
            nxt = int(np.argmax(logits))
        else:
            lg = logits.astype(np.float64) / temperature

            # top-k
            if top_k and top_k < len(lg):
                thresh = np.sort(lg)[-top_k]
                lg = np.where(lg < thresh, -np.inf, lg)

            # top-p (nucleus)
            probs = softmax_np(lg)
            order = np.argsort(-probs)
            csum = np.cumsum(probs[order])
            cut = np.searchsorted(csum, top_p)
            keep = order[:cut + 1]
            mask = np.full_like(probs, -np.inf)
            mask[keep] = lg[keep]
            probs = softmax_np(mask)

            nxt = int(rng.choice(len(probs), p=probs))

        ids.append(nxt)

    return tokenizer.decode(ids)
