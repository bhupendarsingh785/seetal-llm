"""modern.py — modern transformer: RMSNorm + RoPE + SwiGLU + GQA.

## Kyun — v0.1 kamzor tha

v0.1 me basic transformer tha: LayerNorm, learned position, GELU,
full MHA. Woh **2017 ka** design hai.

Aaj ke LLM (LLaMA 2/3, Mistral, Qwen, Gemma) **char cheezein** alag
karte hain:

| # | kya | kyun | paper |
|---|---|---|---|
| 1 | **RMSNorm** | LayerNorm se tez, mean-centering nahi | Zhang & Sennrich 2019 |
| 2 | **RoPE** | position ko rotation se — relative position free | Su et al. 2021 |
| 3 | **SwiGLU** | GELU se behtar perplexity | Shazeer 2020 |
| 4 | **GQA** | KV heads kam — memory bachta, speed | Ainslie et al. 2023 |

Yeh **asli** upgrade hai — architecture level, params level nahi.

## RoPE kya hai

Position embedding seekhne ki jagah, q aur k ko **rotate** karte hain
position ke hisaab se. Do token ka dot product sirf unke **farak** par
depend karta hai — relative position free mil jaati hai.

theta_i = 10000^(-2i/d)

## SwiGLU kya hai

    SwiGLU(x) = (x·W1) * swish(x·W3) · W2

Do parallel projection, ek sigmoid-gate. GELU MLP se ~1-2% behtar.
"""
import numpy as np


# ── RMSNorm ──────────────────────────────────────────────────────
def rmsnorm(x, g, eps=1e-6):
    """RMSNorm — mean nahi nikalte, sirf RMS se divide."""
    rms = np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    xhat = x / rms
    return xhat * g, (xhat, rms, g)


def rmsnorm_back(dy, cache):
    xhat, rms, g = cache
    axes = tuple(range(dy.ndim - 1))
    dg = (dy * xhat).sum(axes)
    dxhat = dy * g
    N = xhat.shape[-1]
    # dx = (1/rms) * (dxhat - xhat * mean(dxhat*xhat))
    dx = (dxhat - xhat * (dxhat * xhat).mean(-1, keepdims=True)) / rms
    return dx, dg


# ── SwiGLU ───────────────────────────────────────────────────────
def swish(x):
    return x / (1.0 + np.exp(-np.clip(x, -30, 30)))


def swish_grad(x):
    s = 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))
    return s * (1.0 + x * (1.0 - s))


# ── RoPE ─────────────────────────────────────────────────────────
def rope_tables(T, d_head, base=10000.0):
    """cos/sin tables — (T, d_head/2)."""
    half = d_head // 2
    theta = base ** (-np.arange(half, dtype=np.float32) / half)
    pos = np.arange(T, dtype=np.float32)[:, None]
    ang = pos * theta[None, :]
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


def apply_rope(x, cos, sin):
    """x: (B, nh, T, dh) — rotate pairs."""
    T = x.shape[2]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c, s = cos[:T][None, None, :, :], sin[:T][None, None, :, :]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return np.concatenate([out1, out2], axis=-1)


def apply_rope_back(dy, cos, sin):
    """RoPE ka backward — transpose rotation."""
    T = dy.shape[2]
    half = dy.shape[-1] // 2
    dy1, dy2 = dy[..., :half], dy[..., half:]
    c, s = cos[:T][None, None, :, :], sin[:T][None, None, :, :]
    out1 = dy1 * c + dy2 * s
    out2 = -dy1 * s + dy2 * c
    return np.concatenate([out1, out2], axis=-1)


def softmax(x, axis=-1):
    m = x.max(axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def causal_mask(T):
    return np.triu(np.ones((T, T), dtype=bool), k=1)


def xavier(shape, fi, fo, rng):
    return (rng.standard_normal(shape) * np.sqrt(2.0 / (fi + fo))).astype(np.float32)


class ModernTransformer:
    """LLaMA-style decoder-only transformer.

    Args:
        vocab_size: tokenizer vocab
        d_model: hidden size
        n_heads: query heads
        n_kv_heads: KV heads (GQA). None = n_heads (MHA)
        n_layers: blocks
        max_len: context
        ffn_mult: SwiGLU hidden multiplier (usually 8/3)
        seed: RNG
    """

    def __init__(self, vocab_size, d_model=128, n_heads=8, n_kv_heads=2,
                 n_layers=4, max_len=128, ffn_mult=8 / 3, seed=42):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads or n_heads
        self.n_layers = n_layers
        self.max_len = max_len
        self.d_head = d_model // n_heads
        self.gqa = self.n_heads // self.n_kv_heads
        assert d_model % n_heads == 0, f'd_model={d_model} n_heads={n_heads} se divide hona chahiye'
        assert n_heads % self.n_kv_heads == 0, f'n_heads={n_heads} n_kv_heads={self.n_kv_heads} se divide hona chahiye'
        # BUG THA: odd d_head (jaise d_model=24, n_heads=8 -> 3) par model
        # BAN jaata tha par FORWARD par crash — silent failure.
        # RoPE do-do element ko rotate karta hai, isliye d_head EVEN hona chahiye.
        # Naapa: ModernTransformer(20, d_model=24, n_heads=8) -> forward crash.
        assert self.d_head % 2 == 0, (
            f'd_head={self.d_head} odd hai (d_model={d_model} / n_heads={n_heads}). '
            f'RoPE ko even d_head chahiye — d_model ya n_heads badlo.')

        # SwiGLU hidden — multiple of 8 for speed
        hidden = int(d_model * ffn_mult)
        hidden = ((hidden + 7) // 8) * 8
        self.hidden = hidden

        rng = np.random.default_rng(seed)
        p = {}
        p['tok_emb'] = xavier((vocab_size, d_model), vocab_size, d_model, rng)
        p['wout'] = xavier((vocab_size, d_model), d_model, vocab_size, rng)

        for L in range(n_layers):
            k = f'L{L}.'
            p[k + 'n1_g'] = np.ones(d_model, np.float32)
            p[k + 'wq'] = xavier((d_model, n_heads * self.d_head), d_model, d_model, rng)
            p[k + 'wk'] = xavier((d_model, self.n_kv_heads * self.d_head), d_model, d_model // 4, rng)
            p[k + 'wv'] = xavier((d_model, self.n_kv_heads * self.d_head), d_model, d_model // 4, rng)
            p[k + 'wo'] = xavier((n_heads * self.d_head, d_model), d_model, d_model, rng)
            p[k + 'n2_g'] = np.ones(d_model, np.float32)
            # SwiGLU — 3 matrices
            p[k + 'w1'] = xavier((d_model, hidden), d_model, hidden, rng)
            p[k + 'w3'] = xavier((d_model, hidden), d_model, hidden, rng)
            p[k + 'w2'] = xavier((hidden, d_model), hidden, d_model, rng)

        p['nf_g'] = np.ones(d_model, np.float32)
        self.p = p
        self.m = {k: np.zeros_like(v) for k, v in p.items()}
        self.v = {k: np.zeros_like(v) for k, v in p.items()}
        self.t = 0
        self._rope = rope_tables(max_len, self.d_head)

    def n_params(self):
        return int(sum(v.size for v in self.p.values()))

    def forward(self, idx):
        B, T = idx.shape
        p = self.p
        cos, sin = self._rope
        mask = causal_mask(T)
        nh, nkv, dh, g = self.n_heads, self.n_kv_heads, self.d_head, self.gqa

        x = p['tok_emb'][idx]
        caches = []

        for L in range(self.n_layers):
            k = f'L{L}.'
            # ── attention ──
            h, n1c = rmsnorm(x, p[k + 'n1_g'])
            q = (h @ p[k + 'wq']).reshape(B, T, nh, dh).transpose(0, 2, 1, 3)
            kk = (h @ p[k + 'wk']).reshape(B, T, nkv, dh).transpose(0, 2, 1, 3)
            vv = (h @ p[k + 'wv']).reshape(B, T, nkv, dh).transpose(0, 2, 1, 3)

            q = apply_rope(q, cos, sin)
            kk = apply_rope(kk, cos, sin)

            # GQA — KV heads ko repeat karo
            if g > 1:
                kk = np.repeat(kk, g, axis=1)
                vv = np.repeat(vv, g, axis=1)

            scale = 1.0 / np.sqrt(dh)
            scores = (q @ kk.transpose(0, 1, 3, 2)) * scale
            scores = np.where(mask[None, None], -1e9, scores)
            att = softmax(scores, -1)
            ctx = (att @ vv).transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
            x = x + ctx @ p[k + 'wo']

            # ── SwiGLU FFN ──
            h2, n2c = rmsnorm(x, p[k + 'n2_g'])
            a = h2 @ p[k + 'w1']
            b = h2 @ p[k + 'w3']
            sw = swish(b)
            gate = a * sw
            x = x + gate @ p[k + 'w2']

            caches.append({'n1': n1c, 'h': h, 'q': q, 'k': kk, 'v': vv,
                           'att': att, 'ctx': ctx, 'n2': n2c, 'h2': h2,
                           'a': a, 'b': b, 'sw': sw, 'gate': gate})

        xf, nfc = rmsnorm(x, p['nf_g'])
        logits = xf @ p['wout'].T
        self._cache = {'idx': idx, 'layers': caches, 'nf': nfc, 'xf': xf, 'T': T, 'B': B}
        return logits

    def backward(self, dlogits):
        p = self.p
        c = self._cache
        B, T = c['B'], c['T']
        cos, sin = self._rope
        nh, nkv, hd, g = self.n_heads, self.n_kv_heads, self.d_head, self.gqa  # hd = head dim
        gd = {kk: np.zeros_like(v) for kk, v in p.items()}

        gd['wout'] += dlogits.reshape(-1, self.vocab_size).T @ c['xf'].reshape(-1, self.d_model)
        dxf = dlogits @ p['wout']
        dx, dg = rmsnorm_back(dxf, c['nf'])
        gd['nf_g'] += dg

        for L in reversed(range(self.n_layers)):
            k = f'L{L}.'
            cc = c['layers'][L]

            # ── SwiGLU backward ──
            dgate = dx
            gd[k + 'w2'] += cc['gate'].reshape(-1, self.hidden).T @ dgate.reshape(-1, self.d_model)
            dpre = dgate @ p[k + 'w2'].T
            da = dpre * cc['sw']
            dsw = dpre * cc['a']
            db = dsw * swish_grad(cc['b'])
            gd[k + 'w1'] += cc['h2'].reshape(-1, self.d_model).T @ da.reshape(-1, self.hidden)
            gd[k + 'w3'] += cc['h2'].reshape(-1, self.d_model).T @ db.reshape(-1, self.hidden)
            dh2 = da @ p[k + 'w1'].T + db @ p[k + 'w3'].T
            dln2, dg2 = rmsnorm_back(dh2, cc['n2'])
            gd[k + 'n2_g'] += dg2
            dx = dx + dln2

            # ── attention backward ──
            dctx = (dx @ p[k + 'wo'].T).reshape(B, T, nh, hd).transpose(0, 2, 1, 3)
            gd[k + 'wo'] += cc['ctx'].reshape(-1, self.d_model).T @ dx.reshape(-1, self.d_model)

            datt = dctx @ cc['v'].transpose(0, 1, 3, 2)
            dvv = cc['att'].transpose(0, 1, 3, 2) @ dctx
            ds = cc['att'] * (datt - (datt * cc['att']).sum(-1, keepdims=True))
            ds *= (1.0 / np.sqrt(hd))

            dq = ds @ cc['k']
            dkk = ds.transpose(0, 1, 3, 2) @ cc['q']

            # RoPE backward
            dq = apply_rope_back(dq, cos, sin)
            dkk = apply_rope_back(dkk, cos, sin)

            # GQA — KV gradient ko sum karo
            if g > 1:
                dkk = dkk.reshape(B, nkv, g, T, hd).sum(2)
                dvv = dvv.reshape(B, nkv, g, T, hd).sum(2)

            dq = dq.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
            dkk = dkk.transpose(0, 2, 1, 3).reshape(B, T, nkv * hd)
            dvv = dvv.transpose(0, 2, 1, 3).reshape(B, T, nkv * hd)

            h = cc['h']
            gd[k + 'wq'] += h.reshape(-1, self.d_model).T @ dq.reshape(-1, self.d_model)
            gd[k + 'wk'] += h.reshape(-1, self.d_model).T @ dkk.reshape(-1, nkv * hd)
            gd[k + 'wv'] += h.reshape(-1, self.d_model).T @ dvv.reshape(-1, nkv * hd)

            dh = (dq @ p[k + 'wq'].T + dkk @ p[k + 'wk'].T + dvv @ p[k + 'wv'].T)
            dln1, dg1 = rmsnorm_back(dh, cc['n1'])
            gd[k + 'n1_g'] += dg1
            dx = dx + dln1

        np.add.at(gd['tok_emb'], c['idx'].reshape(-1), dx.reshape(-1, self.d_model))
        self.g = gd
        return gd

    def step(self, lr=1e-3, clip=1.0, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        total = np.sqrt(sum((v ** 2).sum() for v in self.g.values()))
        sc = min(1.0, clip / (total + 1e-9))
        for k in self.p:
            gk = self.g[k] * sc
            self.m[k] = beta1 * self.m[k] + (1 - beta1) * gk
            self.v[k] = beta2 * self.v[k] + (1 - beta2) * (gk ** 2)
            mh = self.m[k] / (1 - beta1 ** self.t)
            vh = self.v[k] / (1 - beta2 ** self.t)
            self.p[k] -= lr * mh / (np.sqrt(vh) + eps)

    def save(self, path):
        np.savez_compressed(path, **self.p,
                            _meta=np.array([self.vocab_size, self.d_model, self.n_heads,
                                            self.n_kv_heads, self.n_layers, self.max_len],
                                           dtype=np.int64))

    @classmethod
    def load(cls, path):
        d = np.load(path)
        mt = d['_meta']
        m = cls(int(mt[0]), int(mt[1]), int(mt[2]), int(mt[3]), int(mt[4]), int(mt[5]))
        for k in m.p:
            if k in d:
                m.p[k] = d[k]
        return m
