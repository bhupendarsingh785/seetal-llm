"""model.py — Transformer, numpy me, scratch se.

## Research

- **Vaswani et al. 2017** — "Attention Is All You Need"
- **Radford et al. 2019** — GPT-2 (decoder-only, pre-LN)
- **Ba, Kiros, Hinton 2016** — Layer Normalization
- **GELU** — Hendrycks & Gimpel 2016
- **Kingma & Ba 2015** — Adam

## Architecture

Decoder-only (GPT style):
    token embedding + position embedding
    -> [LayerNorm -> Attention -> +residual] x N
    -> [LayerNorm -> FFN -> +residual] x N
    -> LayerNorm -> output projection (tied weights)

## Backward

Manual gradients — koi autograd nahi. Har layer ka backward likha hai.

## Kyun numpy

torch/tf/jax nahi hain. Aur scratch se likhne se **samajh** aati hai —
gradient kahan se aata hai, kyun blow up hota hai.
"""
import numpy as np


# ── INIT ─────────────────────────────────────────────────────────
def he_init(shape, fan_in, rng):
    """He init — ReLU/GELU ke liye sahi variance."""
    return rng.standard_normal(shape).astype(np.float32) * np.sqrt(2.0 / fan_in)


def xavier_init(shape, fan_in, fan_out, rng):
    """Xavier init — linear ke liye."""
    return rng.standard_normal(shape).astype(np.float32) * np.sqrt(2.0 / (fan_in + fan_out))


# ── LAYERS ───────────────────────────────────────────────────────
def gelu(x):
    """GELU — transformer ka default."""
    return 0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))


def gelu_grad(x):
    t = np.tanh(0.7978845608 * (x + 0.044715 * x ** 3))
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t ** 2) * 0.7978845608 * (1.0 + 3 * 0.044715 * x ** 2)


def layernorm(x, g, b, eps=1e-5):
    """LayerNorm — per-token normalize."""
    mu = x.mean(-1, keepdims=True)
    var = x.var(-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xhat = (x - mu) * inv
    return xhat * g + b, (xhat, inv, g)


def layernorm_back(dy, cache):
    xhat, inv, g = cache
    # dg, db
    axes = tuple(range(dy.ndim - 1))
    dg = (dy * xhat).sum(axes)
    db = dy.sum(axes)
    # dx
    dxhat = dy * g
    N = xhat.shape[-1]
    dx = (inv / N) * (
        N * dxhat
        - dxhat.sum(-1, keepdims=True)
        - xhat * (dxhat * xhat).sum(-1, keepdims=True)
    )
    return dx, dg, db


def softmax(x, axis=-1):
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def causal_mask(T):
    """(T, T) mask — future dekha nahi ja sakta."""
    return np.triu(np.ones((T, T), dtype=bool), k=1)


# ── MODEL ────────────────────────────────────────────────────────
class Transformer:
    """Decoder-only transformer.

    Args:
        vocab_size: tokenizer ka vocab
        d_model: hidden size
        n_heads: attention heads
        n_layers: transformer blocks
        max_len: max sequence length
        seed: RNG seed
    """

    def __init__(self, vocab_size, d_model=64, n_heads=4, n_layers=2,
                 max_len=128, seed=42):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.max_len = max_len
        self.d_head = d_model // n_heads
        assert d_model % n_heads == 0, 'd_model n_heads se divide hona chahiye'

        rng = np.random.default_rng(seed)
        self.p = {}

        # embeddings
        self.p['tok_emb'] = xavier_init((vocab_size, d_model), vocab_size, d_model, rng)
        self.p['pos_emb'] = xavier_init((max_len, d_model), max_len, d_model, rng)

        # per layer
        for L in range(n_layers):
            p = f'L{L}.'
            self.p[p + 'ln1_g'] = np.ones(d_model, np.float32)
            self.p[p + 'ln1_b'] = np.zeros(d_model, np.float32)
            self.p[p + 'wq'] = xavier_init((d_model, d_model), d_model, d_model, rng)
            self.p[p + 'wk'] = xavier_init((d_model, d_model), d_model, d_model, rng)
            self.p[p + 'wv'] = xavier_init((d_model, d_model), d_model, d_model, rng)
            self.p[p + 'wo'] = xavier_init((d_model, d_model), d_model, d_model, rng)
            self.p[p + 'ln2_g'] = np.ones(d_model, np.float32)
            self.p[p + 'ln2_b'] = np.zeros(d_model, np.float32)
            self.p[p + 'w1'] = xavier_init((d_model, 4 * d_model), d_model, 4 * d_model, rng)
            self.p[p + 'b1'] = np.zeros(4 * d_model, np.float32)
            self.p[p + 'w2'] = xavier_init((4 * d_model, d_model), 4 * d_model, d_model, rng)
            self.p[p + 'b2'] = np.zeros(d_model, np.float32)

        self.p['lnf_g'] = np.ones(d_model, np.float32)
        self.p['lnf_b'] = np.zeros(d_model, np.float32)
        # Output projection — ALAG parameter (untied).
        #
        # BUG THA: `self.p['wout'] = self.p['tok_emb'].copy()` — copy, view
        # nahi. Par backward me `g['tok_emb'] += dWout` (tying) likh diya.
        # Natija: tok_emb ka gradient GALAT. Numerical check ne pakda:
        #   num=+0.000000 (token 0 input me hi nahi) ana=-0.022896
        # Sahi rasta: untied rakho — dono ke apne gradient.
        self.p['wout'] = xavier_init((vocab_size, d_model), d_model, vocab_size, rng)

        # Adam state
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0

    def n_params(self):
        return int(sum(v.size for v in self.p.values()))

    # ── FORWARD ──────────────────────────────────────────────────
    def forward(self, idx):
        """idx: (B, T) token ids -> logits (B, T, vocab)."""
        B, T = idx.shape
        assert T <= self.max_len, f'T={T} > max_len={self.max_len}'

        p = self.p
        x = p['tok_emb'][idx] + p['pos_emb'][:T][None, :, :]
        caches = []
        mask = causal_mask(T)

        for L in range(self.n_layers):
            pre = f'L{L}.'
            # ── attention block ──
            h, ln1c = layernorm(x, p[pre + 'ln1_g'], p[pre + 'ln1_b'])
            q = h @ p[pre + 'wq']
            k = h @ p[pre + 'wk']
            v = h @ p[pre + 'wv']

            # (B, T, nh, dh) -> (B, nh, T, dh)
            def split(z):
                return z.reshape(B, T, self.n_heads, self.d_head).transpose(0, 2, 1, 3)
            qh, kh, vh = split(q), split(k), split(v)

            scale = 1.0 / np.sqrt(self.d_head)
            scores = (qh @ kh.transpose(0, 1, 3, 2)) * scale
            scores = np.where(mask[None, None, :, :], -1e9, scores)
            att = softmax(scores, axis=-1)
            ctx = att @ vh                                  # (B, nh, T, dh)
            ctx = ctx.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
            ao = ctx @ p[pre + 'wo']
            x = x + ao

            # ── ffn block ──
            h2, ln2c = layernorm(x, p[pre + 'ln2_g'], p[pre + 'ln2_b'])
            f1 = h2 @ p[pre + 'w1'] + p[pre + 'b1']
            a1 = gelu(f1)
            f2 = a1 @ p[pre + 'w2'] + p[pre + 'b2']
            x = x + f2

            caches.append({
                'ln1': ln1c, 'h': h, 'q': q, 'k': k, 'v': v,
                'qh': qh, 'kh': kh, 'vh': vh, 'att': att, 'ctx': ctx,
                'ln2': ln2c, 'h2': h2, 'f1': f1, 'a1': a1
            })

        xf, lnfc = layernorm(x, p['lnf_g'], p['lnf_b'])
        logits = xf @ p['wout'].T

        self._cache = {'idx': idx, 'layers': caches, 'lnf': lnfc, 'xf': xf, 'T': T, 'B': B}
        return logits

    # ── BACKWARD ─────────────────────────────────────────────────
    def backward(self, dlogits):
        """dlogits: (B, T, vocab). Gradients self.g me."""
        p = self.p
        c = self._cache
        B, T = c['B'], c['T']
        g = {k: np.zeros_like(v) for k, v in p.items()}

        xf = c['xf']
        # output projection (tied)
        dWout = dlogits.reshape(-1, self.vocab_size).T @ xf.reshape(-1, self.d_model)
        dxf = dlogits @ p['wout']
        g['wout'] += dWout
        # NOTE: tok_emb ko dWout NAHI milta — untied weights hain.

        dx, dg, db = layernorm_back(dxf, c['lnf'])
        g['lnf_g'] += dg
        g['lnf_b'] += db

        for L in reversed(range(self.n_layers)):
            pre = f'L{L}.'
            cc = c['layers'][L]

            # ── ffn backward ──
            df2 = dx
            g[pre + 'w2'] += cc['a1'].reshape(-1, 4 * self.d_model).T @ df2.reshape(-1, self.d_model)
            g[pre + 'b2'] += df2.reshape(-1, self.d_model).sum(0)
            da1 = df2 @ p[pre + 'w2'].T
            df1 = da1 * gelu_grad(cc['f1'])
            g[pre + 'w1'] += cc['h2'].reshape(-1, self.d_model).T @ df1.reshape(-1, 4 * self.d_model)
            g[pre + 'b1'] += df1.reshape(-1, 4 * self.d_model).sum(0)
            dh2 = df1 @ p[pre + 'w1'].T
            dln2, dg2, db2 = layernorm_back(dh2, cc['ln2'])
            g[pre + 'ln2_g'] += dg2
            g[pre + 'ln2_b'] += db2
            dx = dx + dln2          # residual

            # ── attention backward ──
            dao = dx
            g[pre + 'wo'] += cc['ctx'].reshape(-1, self.d_model).T @ dao.reshape(-1, self.d_model)
            dctx = dao @ p[pre + 'wo'].T
            dctx = dctx.reshape(B, T, self.n_heads, self.d_head).transpose(0, 2, 1, 3)

            datt = dctx @ cc['vh'].transpose(0, 1, 3, 2)
            dvh = cc['att'].transpose(0, 1, 3, 2) @ dctx

            # softmax backward
            dscores = cc['att'] * (datt - (datt * cc['att']).sum(-1, keepdims=True))
            dscores *= (1.0 / np.sqrt(self.d_head))

            dqh = dscores @ cc['kh']
            dkh = dscores.transpose(0, 1, 3, 2) @ cc['qh']

            def merge(z):
                return z.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
            dq, dk, dv = merge(dqh), merge(dkh), merge(dvh)

            h = cc['h']
            g[pre + 'wq'] += h.reshape(-1, self.d_model).T @ dq.reshape(-1, self.d_model)
            g[pre + 'wk'] += h.reshape(-1, self.d_model).T @ dk.reshape(-1, self.d_model)
            g[pre + 'wv'] += h.reshape(-1, self.d_model).T @ dv.reshape(-1, self.d_model)

            dh = dq @ p[pre + 'wq'].T + dk @ p[pre + 'wk'].T + dv @ p[pre + 'wv'].T
            dln1, dg1, db1 = layernorm_back(dh, cc['ln1'])
            g[pre + 'ln1_g'] += dg1
            g[pre + 'ln1_b'] += db1
            dx = dx + dln1

        # embeddings
        idx = c['idx']
        np.add.at(g['tok_emb'], idx.reshape(-1), dx.reshape(-1, self.d_model))
        g['pos_emb'][:T] += dx.sum(0)

        self.g = g
        return g

    # ── ADAM ─────────────────────────────────────────────────────
    def step(self, lr=1e-3, clip=1.0, beta1=0.9, beta2=0.999, eps=1e-8):
        """Adam update + gradient clipping."""
        self.t += 1
        # clip
        total = np.sqrt(sum((v ** 2).sum() for v in self.g.values()))
        scale = min(1.0, clip / (total + 1e-9))

        for k in self.p:
            gk = self.g[k] * scale
            self.m[k] = beta1 * self.m[k] + (1 - beta1) * gk
            self.v[k] = beta2 * self.v[k] + (1 - beta2) * (gk ** 2)
            mh = self.m[k] / (1 - beta1 ** self.t)
            vh = self.v[k] / (1 - beta2 ** self.t)
            self.p[k] -= lr * mh / (np.sqrt(vh) + eps)

    # ── SAVE / LOAD ──────────────────────────────────────────────
    def save(self, path):
        np.savez_compressed(path, **self.p,
                            _meta=np.array([self.vocab_size, self.d_model,
                                            self.n_heads, self.n_layers,
                                            self.max_len], dtype=np.int64))

    @classmethod
    def load(cls, path):
        d = np.load(path)
        meta = d['_meta']
        m = cls(int(meta[0]), int(meta[1]), int(meta[2]), int(meta[3]), int(meta[4]))
        for k in m.p:
            if k in d:
                m.p[k] = d[k]
        return m
