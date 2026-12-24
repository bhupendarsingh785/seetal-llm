"""nn.py — shared neural primitives. Ek jagah, dono model import karein.

## Kyun

`softmax` aur `causal_mask` dono `model.py` (basic) aur `modern.py`
(production) me duplicate the. Audit ne pakda.

**Niyam: ek function ek jagah.** Dono yahan se import karte hain.

## Kya hai

| function | kya |
|---|---|
| `softmax` | numerically stable softmax |
| `causal_mask` | future block karne ka mask |
| `gelu` / `gelu_grad` | GELU (basic model) |
| `swish` / `swish_grad` | SiLU/Swish (SwiGLU) |
| `layernorm` / `layernorm_back` | LayerNorm (basic model) |
| `rmsnorm` / `rmsnorm_back` | RMSNorm (modern) |
| `rope_tables` / `apply_rope` / `apply_rope_back` / `apply_rope_at` | RoPE |
"""


# Public API — kya bahar se use ho sakta hai
__all__ = [
    'apply_rope',
    'apply_rope_at',
    'apply_rope_back',
    'causal_mask',
    'gelu',
    'gelu_grad',
    'layernorm',
    'layernorm_back',
    'rmsnorm',
    'rmsnorm_back',
    'rope_tables',
    'softmax',
    'swish',
    'swish_grad',
]

import numpy as np


# ── ACTIVATIONS ──────────────────────────────────────────────────
def gelu(x):
    """GELU — Hendrycks & Gimpel 2016."""
    return 0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))


def gelu_grad(x):
    t = np.tanh(0.7978845608 * (x + 0.044715 * x ** 3))
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t ** 2) * 0.7978845608 * (1.0 + 3 * 0.044715 * x ** 2)


def swish(x):
    """SiLU / Swish — SwiGLU ka gate."""
    return x / (1.0 + np.exp(-np.clip(x, -30, 30)))


def swish_grad(x):
    s = 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))
    return s * (1.0 + x * (1.0 - s))


# ── NORMALIZATION ────────────────────────────────────────────────
def layernorm(x, g, b, eps=1e-5):
    """LayerNorm — per-token, mean + variance."""
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xhat = (x - mu) * inv
    return xhat * g + b, (xhat, inv, g)


def layernorm_back(dy, cache):
    xhat, inv, g = cache
    axes = tuple(range(dy.ndim - 1))
    dg = (dy * xhat).sum(axes)
    db = dy.sum(axes)
    dxhat = dy * g
    N = xhat.shape[-1]
    dx = (inv / N) * (
        N * dxhat
        - dxhat.sum(-1, keepdims=True)
        - xhat * (dxhat * xhat).sum(-1, keepdims=True)
    )
    return dx, dg, db


def rmsnorm(x, g, eps=1e-6):
    """RMSNorm — Zhang & Sennrich 2019."""
    rms = np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    xhat = x / rms
    return xhat * g, (xhat, rms, g)


def rmsnorm_back(dy, cache):
    xhat, rms, g = cache
    axes = tuple(range(dy.ndim - 1))
    dg = (dy * xhat).sum(axes)
    dxhat = dy * g
    dx = (dxhat - xhat * (dxhat * xhat).mean(-1, keepdims=True)) / rms
    return dx, dg


# ── ATTENTION HELPERS ────────────────────────────────────────────
def softmax(x, axis=-1):
    """Numerically stable softmax."""
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def causal_mask(T):
    """(T, T) bool — True = block karo (future)."""
    return np.triu(np.ones((T, T), dtype=bool), k=1)


# ── ROPE ─────────────────────────────────────────────────────────
def rope_tables(T, d_head, base=10000.0):
    """cos/sin tables — (T, d_head/2)."""
    half = d_head // 2
    theta = base ** (-np.arange(half, dtype=np.float32) / half)
    pos = np.arange(T, dtype=np.float32)[:, None]
    ang = pos * theta[None, :]
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def apply_rope(x, cos, sin):
    """Rotate pairs — position 0 se."""
    T = x.shape[2]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c, s = cos[:T][None, None, :, :], sin[:T][None, None, :, :]
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)


def apply_rope_back(dy, cos, sin):
    """RoPE ka backward — transpose rotation."""
    T = dy.shape[2]
    half = dy.shape[-1] // 2
    dy1, dy2 = dy[..., :half], dy[..., half:]
    c, s = cos[:T][None, None, :, :], sin[:T][None, None, :, :]
    return np.concatenate([dy1 * c + dy2 * s, -dy1 * s + dy2 * c], axis=-1)


def apply_rope_at(x, cos, sin, offset):
    """RoPE with position offset — KV cache ke liye."""
    T = x.shape[2]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos[offset:offset + T][None, None, :, :]
    s = sin[offset:offset + T][None, None, :, :]
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)
