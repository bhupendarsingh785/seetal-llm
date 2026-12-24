"""train.py — training loop, scratch se.

## Research

- **Radford et al. 2019** — GPT-2 (next-token prediction, Adam, grad clip)
- **Kingma & Ba 2015** — Adam
- **Pascanu et al. 2013** — gradient clipping (blow-up se bachao)
- **Loshchilov & Hutter 2019** — warmup + cosine decay

## Kyun grad clipping

Transformer me gradient kabhi kabhi 10-100x chhalak jaata hai. Clip karke
update ka size seemit rakhte hain. Bina clip ke loss NaN ho jaata hai.
"""


# Public API — kya bahar se use ho sakta hai
__all__ = [
    'cross_entropy',
    'get_batch',
    'lr_at',
    'train',
]

import numpy as np


def get_batch(data, block, batch_size, rng):
    """Random windows — (B, block) input aur target."""
    if block < 1 or batch_size < 1:
        raise ValueError("block and batch_size must be positive")
    if len(data) <= block + 1:
        raise ValueError("data must contain more than block + 1 tokens")
    ix = rng.integers(0, len(data) - block - 1, size=batch_size)
    x = np.stack([data[i:i + block] for i in ix])
    y = np.stack([data[i + 1:i + block + 1] for i in ix])
    return x, y


def cross_entropy(logits, target):
    """Mean cross-entropy + dlogits."""
    B, T, V = logits.shape
    z = logits.reshape(-1, V).astype(np.float64)
    z = z - z.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    t = target.reshape(-1)
    n = len(t)
    loss = -logp[np.arange(n), t].mean()

    d = np.exp(logp)
    d[np.arange(n), t] -= 1
    d = (d / n).reshape(B, T, V).astype(np.float32)
    return float(loss), d


def lr_at(step, total, base_lr, warmup):
    """Warmup + cosine decay."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return base_lr * 0.5 * (1 + np.cos(np.pi * prog))


def train(model, data, steps=200, block=64, batch_size=4, lr=3e-3,
          warmup=20, seed=0, log_every=20, eval_every=100, verbose=True):
    """Train karo.

    Args:
        model: Transformer
        data: np.array of token ids
        steps: kitne step
        block: context length
        batch_size: batch
        lr: peak learning rate
        warmup: warmup steps

    Returns:
        dict — history
    """
    rng = np.random.default_rng(seed)
    hist = {'loss': [], 'step': [], 'lr': []}
    best = None

    for s in range(steps):
        x, y = get_batch(data, block, batch_size, rng)
        logits = model.forward(x)
        loss, dl = cross_entropy(logits, y)
        model.backward(dl)
        cur_lr = lr_at(s, steps, lr, warmup)
        model.step(lr=cur_lr, clip=1.0)

        if not np.isfinite(loss):
            if verbose:
                print(f'  ⚠️  step {s}: loss {loss} — ruk gaya')
            break

        hist['loss'].append(loss)
        hist['step'].append(s)
        hist['lr'].append(cur_lr)

        if verbose and (s % log_every == 0 or s == steps - 1):
            avg = np.mean(hist['loss'][-log_every:]) if len(hist['loss']) >= log_every else loss
            print(f'  step {s:4d}  loss {loss:.4f}  avg {avg:.4f}  lr {cur_lr:.2e}')

        if eval_every and s and s % eval_every == 0:
            if best is None or loss < best:
                best = loss

    hist['final'] = float(np.mean(hist['loss'][-10:])) if hist['loss'] else None
    hist['best'] = best
    return hist
