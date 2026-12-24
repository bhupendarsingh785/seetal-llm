"""optim.py — training upgrades: gradient accumulation, validation split.

## Kyun

1 GB RAM me batch size 4 se zyada nahi. Par **gradient accumulation** se
bade effective batch ka fayda milta hai — 4 micro-batch × 8 accumulate =
32 ka effective batch, same memory.

Aur **validation split** ke bina pata nahi chalta ki model **rat** raha
hai ya **seekh** raha hai. Train loss girta rehta hai chahe overfit ho.

## Research

- **Goyal et al. 2017** — "Accurate, Large Minibatch SGD" (linear scaling)
- **Ott et al. 2018** — "Scaling Neural Machine Translation" (accumulation)
- **Srivastava et al. 2014** — Dropout (overfitting se bachao)
"""


# Public API — kya bahar se use ho sakta hai
__all__ = [
    'accumulate_grad',
    'split_data',
    'train_with_val',
]

import numpy as np


def split_data(ids, val_frac=0.1):
    """Train/val split — document boundary par, random nahi.

    Random split se leakage hota hai (same document dono taraf).
    Isliye **aakhir** ka hissa val ke liye.

    Args:
        ids: token array
        val_frac: kitna hissa validation

    Returns:
        (train_ids, val_ids)
    """
    n = len(ids)
    cut = int(n * (1 - val_frac))
    return ids[:cut], ids[cut:]


def accumulate_grad(model, batches, lr_scale=1.0):
    """Kai micro-batch ka gradient jodo, phir ek step.

    Args:
        model: Transformer (forward/backward/step ke saath)
        batches: [(x, y), ...]
        lr_scale: lr multiplier (usually 1)

    Returns:
        mean loss
    """
    from .train import cross_entropy

    total = 0.0
    # pehle sab gradient zero
    model.g = {k: np.zeros_like(v) for k, v in model.p.items()}

    for x, y in batches:
        logits = model.forward(x)
        loss, dl = cross_entropy(logits, y)
        total += loss
        # backward — par gradient ADD karo, overwrite nahi
        g = model.backward(dl)
        for k in model.g:
            model.g[k] += g[k]

    # average
    n = max(1, len(batches))
    for k in model.g:
        model.g[k] /= n

    model.step(lr=model._cur_lr if hasattr(model, '_cur_lr') else 1e-3)
    return total / n


def train_with_val(model, train_ids, val_ids, steps=200, block=32,
                   batch_size=2, accum=4, lr=3e-3, warmup=20, seed=0,
                   eval_every=50, verbose=True):
    """Train with gradient accumulation + validation.

    Args:
        accum: kitne micro-batch jodo (effective batch = batch_size*accum)
        eval_every: kitne step par validation

    Returns:
        dict — history
    """
    from .train import cross_entropy, get_batch, lr_at
    from .evaluate import evaluate_loss

    rng = np.random.default_rng(seed)
    hist = {'train': [], 'val': [], 'step': []}
    best_val = float('inf')
    best_step = 0

    for s in range(steps):
        cur_lr = lr_at(s, steps, lr, warmup)
        model._cur_lr = cur_lr

        # gradient accumulation
        model.g = {k: np.zeros_like(v) for k, v in model.p.items()}
        total = 0.0
        for _ in range(accum):
            x, y = get_batch(train_ids, block, batch_size, rng)
            logits = model.forward(x)
            loss, dl = cross_entropy(logits, y)
            total += loss
            g = model.backward(dl)
            for k in model.g:
                model.g[k] += g[k]
        for k in model.g:
            model.g[k] /= accum

        model.step(lr=cur_lr, clip=1.0)
        tr = total / accum

        if not np.isfinite(tr):
            if verbose:
                print(f'  step {s}: loss {tr} — ruk gaya')
            break

        hist['train'].append(tr)
        hist['step'].append(s)

        if eval_every and s % eval_every == 0 and s > 0:
            v = evaluate_loss(model, val_ids, block=block,
                              batch_size=batch_size, batches=5)['loss']
            hist['val'].append((s, v))
            if v < best_val:
                best_val, best_step = v, s
            if verbose:
                gap = v - tr
                flag = ' ⚠️ OVERFIT' if gap > 0.5 else ''
                print(f'  step {s:4d}  train {tr:.4f}  val {v:.4f}  gap {gap:+.3f}{flag}')

        if verbose and s % 50 == 0 and s % eval_every != 0:
            print(f'  step {s:4d}  train {tr:.4f}  lr {cur_lr:.2e}')

    hist['final_train'] = float(np.mean(hist['train'][-10:])) if hist['train'] else None
    hist['best_val'] = best_val if best_val < float('inf') else None
    hist['best_step'] = best_step
    return hist
