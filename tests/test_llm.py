"""test_llm.py — seetal-llm ke core test."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from seetal_llm.tokenizer import train_tokenizer, ScratchBPE
from seetal_llm.model import Transformer, layernorm, gelu, softmax, causal_mask
from seetal_llm.train import cross_entropy, get_batch, lr_at
from seetal_llm.generate import generate

TEXT = 'नमस्ते दोस्त। यह एक टेस्ट है। Hello world. ' * 10


class TestTokenizer(unittest.TestCase):
    def test_roundtrip_devanagari(self):
        t = train_tokenizer(TEXT, vocab_size=300)
        s = 'नमस्ते दोस्त'
        self.assertEqual(t.decode(t.encode(s)), s)

    def test_roundtrip_ascii(self):
        t = train_tokenizer(TEXT, vocab_size=300)
        s = 'Hello world'
        self.assertEqual(t.decode(t.encode(s)), s)

    def test_empty(self):
        t = train_tokenizer(TEXT, vocab_size=300)
        self.assertEqual(t.encode(''), [])

    def test_scratch_bpe(self):
        t = ScratchBPE(300)
        t.train(TEXT)
        s = 'नमस्ते'
        self.assertEqual(t.decode(t.encode(s)), s)


class TestModel(unittest.TestCase):
    def setUp(self):
        self.m = Transformer(30, d_model=16, n_heads=2, n_layers=2, max_len=16, seed=1)

    def test_forward_shape(self):
        idx = np.random.randint(0, 30, (2, 8))
        out = self.m.forward(idx)
        self.assertEqual(out.shape, (2, 8, 30))

    def test_params_positive(self):
        self.assertGreater(self.m.n_params(), 0)

    def test_forward_finite(self):
        idx = np.random.randint(0, 30, (2, 8))
        self.assertTrue(np.isfinite(self.m.forward(idx)).all())

    def test_causal(self):
        """Pehla token future se affect nahi hona chahiye."""
        idx = np.array([[1, 2, 3, 4]])
        a = self.m.forward(idx)[0, 0, :]
        idx2 = np.array([[1, 9, 9, 9]])
        b = self.m.forward(idx2)[0, 0, :]
        np.testing.assert_allclose(a, b, rtol=1e-5)

    def test_grad_shapes(self):
        idx = np.random.randint(0, 30, (1, 6))
        logits = self.m.forward(idx)
        _, dl = cross_entropy(logits, np.random.randint(0, 30, (1, 6)))
        g = self.m.backward(dl)
        for k, v in g.items():
            self.assertEqual(v.shape, self.m.p[k].shape, k)

    def test_grad_finite(self):
        idx = np.random.randint(0, 30, (1, 6))
        logits = self.m.forward(idx)
        _, dl = cross_entropy(logits, np.random.randint(0, 30, (1, 6)))
        g = self.m.backward(dl)
        self.assertTrue(all(np.isfinite(v).all() for v in g.values()))

    def test_numerical_gradient(self):
        """Asli check — analytic vs numerical gradient."""
        m = Transformer(12, d_model=8, n_heads=2, n_layers=1, max_len=8, seed=3)
        idx = np.array([[1, 2, 3]])
        tgt = np.array([[2, 3, 4]])

        def loss():
            lg = m.forward(idx)
            _, _ = cross_entropy(lg, tgt)
            z = lg.reshape(-1, 12)
            z = z - z.max(1, keepdims=True)
            lp = z - np.log(np.exp(z).sum(1, keepdims=True))
            return -lp[np.arange(3), tgt.reshape(-1)].mean()

        lg = m.forward(idx)
        _, dl = cross_entropy(lg, tgt)
        m.backward(dl)

        for name in ['L0.wq', 'L0.w1', 'tok_emb', 'wout']:
            flat = m.p[name].reshape(-1)
            orig = flat[0]
            eps = 1e-4
            flat[0] = orig + eps
            lp = loss()
            flat[0] = orig - eps
            lm = loss()
            flat[0] = orig
            num = (lp - lm) / (2 * eps)
            ana = m.g[name].reshape(-1)[0]
            self.assertAlmostEqual(num, ana, places=3,
                                   msg=f'{name}: num={num} ana={ana}')

    def test_save_load(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'm.npz')
            self.m.save(path)
            m2 = Transformer.load(path)
            idx = np.random.randint(0, 30, (1, 5))
            np.testing.assert_allclose(self.m.forward(idx), m2.forward(idx), rtol=1e-5)


class TestLayers(unittest.TestCase):
    def test_layernorm_mean_var(self):
        x = np.random.randn(2, 4, 8).astype(np.float32)
        g, b = np.ones(8, np.float32), np.zeros(8, np.float32)
        out, _ = layernorm(x, g, b)
        np.testing.assert_allclose(out.mean(-1), 0, atol=1e-5)
        np.testing.assert_allclose(out.std(-1), 1, atol=1e-2)

    def test_gelu_zero(self):
        self.assertAlmostEqual(float(gelu(np.array([0.0]))[0]), 0.0, places=5)

    def test_softmax_sums_one(self):
        x = np.random.randn(3, 5)
        np.testing.assert_allclose(softmax(x).sum(-1), 1, atol=1e-6)

    def test_causal_mask(self):
        m = causal_mask(4)
        self.assertTrue(m[0, 1])       # pehla doosre ko nahi dekhta
        self.assertFalse(m[3, 0])      # aakhri pehle ko dekhta


class TestTrain(unittest.TestCase):
    def test_cross_entropy_uniform(self):
        """Uniform logits -> loss = log(V)."""
        logits = np.zeros((1, 2, 10), np.float32)
        tgt = np.array([[1, 2]])
        loss, _ = cross_entropy(logits, tgt)
        self.assertAlmostEqual(loss, np.log(10), places=4)

    def test_cross_entropy_perfect(self):
        """Perfect prediction -> loss ~ 0."""
        logits = np.full((1, 1, 5), -100.0, np.float32)
        logits[0, 0, 2] = 100.0
        loss, _ = cross_entropy(logits, np.array([[2]]))
        self.assertLess(loss, 1e-4)

    def test_get_batch_shapes(self):
        data = np.arange(100)
        x, y = get_batch(data, 8, 3, np.random.default_rng(0))
        self.assertEqual(x.shape, (3, 8))
        self.assertEqual(y.shape, (3, 8))
        np.testing.assert_array_equal(x[:, 1:], y[:, :-1])

    def test_lr_warmup(self):
        self.assertLess(lr_at(0, 100, 1e-3, 10), 1e-3)
        self.assertAlmostEqual(lr_at(10, 100, 1e-3, 10), 1e-3, places=6)
        self.assertLess(lr_at(99, 100, 1e-3, 10), 1e-3)

    def test_training_reduces_loss(self):
        """Asli test — training ke baad loss girna chahiye."""
        t = train_tokenizer(TEXT, vocab_size=200)
        ids = np.array(t.encode(TEXT))
        m = Transformer(int(ids.max()) + 1, d_model=32, n_heads=2,
                        n_layers=2, max_len=16, seed=5)
        from seetal_llm.train import train
        h = train(m, ids, steps=60, block=16, batch_size=2, lr=3e-3,
                  warmup=10, verbose=False)
        self.assertLess(h['final'], h['loss'][0],
                        f"loss nahi gira: {h['loss'][0]:.3f} -> {h['final']:.3f}")


class TestGenerate(unittest.TestCase):
    def test_generate_returns_str(self):
        t = train_tokenizer(TEXT, vocab_size=200)
        ids = np.array(t.encode(TEXT))
        m = Transformer(int(ids.max()) + 1, d_model=32, n_heads=2,
                        n_layers=2, max_len=16, seed=5)
        out = generate(m, t, 'नमस्ते', max_new=5, seed=1)
        self.assertIsInstance(out, str)
        self.assertGreater(len(out), 0)

    def test_greedy_deterministic(self):
        t = train_tokenizer(TEXT, vocab_size=200)
        ids = np.array(t.encode(TEXT))
        m = Transformer(int(ids.max()) + 1, d_model=32, n_heads=2,
                        n_layers=2, max_len=16, seed=5)
        a = generate(m, t, 'नमस्ते', max_new=5, temperature=0, seed=1)
        b = generate(m, t, 'नमस्ते', max_new=5, temperature=0, seed=1)
        self.assertEqual(a, b)


if __name__ == '__main__':
    unittest.main()


# ── MODERN ARCHITECTURE ──────────────────────────────────────────
from seetal_llm.modern import (ModernTransformer, rmsnorm, rmsnorm_back,
                               swish, swish_grad, rope_tables, apply_rope,
                               apply_rope_back)


class TestRMSNorm(unittest.TestCase):
    def test_unit_rms(self):
        x = np.random.randn(2, 4, 8).astype(np.float32)
        out, _ = rmsnorm(x, np.ones(8, np.float32))
        np.testing.assert_allclose(np.sqrt((out ** 2).mean(-1)), 1, atol=1e-4)

    def test_back_shape(self):
        x = np.random.randn(2, 4, 8).astype(np.float32)
        _, c = rmsnorm(x, np.ones(8, np.float32))
        dx, dg = rmsnorm_back(np.random.randn(2, 4, 8).astype(np.float32), c)
        self.assertEqual(dx.shape, x.shape)
        self.assertEqual(dg.shape, (8,))


class TestSwiGLU(unittest.TestCase):
    def test_swish_zero(self):
        self.assertAlmostEqual(float(swish(np.array([0.0]))[0]), 0.0, places=6)

    def test_swish_grad_numerical(self):
        x = np.array([0.5, -1.2, 2.0])
        eps = 1e-5
        num = (swish(x + eps) - swish(x - eps)) / (2 * eps)
        np.testing.assert_allclose(swish_grad(x), num, rtol=1e-4)


class TestRoPE(unittest.TestCase):
    def test_tables_shape(self):
        c, s = rope_tables(16, 8)
        self.assertEqual(c.shape, (16, 4))
        self.assertEqual(s.shape, (16, 4))

    def test_pos_zero_identity(self):
        c, s = rope_tables(4, 8)
        x = np.random.randn(1, 1, 1, 8).astype(np.float32)
        out = apply_rope(x, c, s)
        # position 0 par rotation 0 — same rehna chahiye
        np.testing.assert_allclose(out[:, :, 0, :], x[:, :, 0, :], atol=1e-6)

    def test_roundtrip(self):
        c, s = rope_tables(8, 8)
        x = np.random.randn(1, 2, 8, 8).astype(np.float32)
        back = apply_rope_back(apply_rope(x, c, s), c, s)
        np.testing.assert_allclose(back, x, atol=1e-5)

    def test_norm_preserved(self):
        c, s = rope_tables(8, 8)
        x = np.random.randn(1, 2, 8, 8).astype(np.float32)
        out = apply_rope(x, c, s)
        np.testing.assert_allclose(np.linalg.norm(out, axis=-1),
                                   np.linalg.norm(x, axis=-1), rtol=1e-5)


class TestModernModel(unittest.TestCase):
    def setUp(self):
        self.m = ModernTransformer(20, d_model=16, n_heads=4, n_kv_heads=2,
                                   n_layers=2, max_len=16, seed=1)

    def test_forward_shape(self):
        idx = np.random.randint(0, 20, (2, 8))
        self.assertEqual(self.m.forward(idx).shape, (2, 8, 20))

    def test_gqa_ratio(self):
        self.assertEqual(self.m.gqa, 2)

    def test_causal(self):
        idx = np.array([[1, 2, 3, 4]])
        a = self.m.forward(idx)[0, 0, :]
        idx2 = np.array([[1, 9, 9, 9]])
        b = self.m.forward(idx2)[0, 0, :]
        np.testing.assert_allclose(a, b, rtol=1e-5)

    def test_grad_finite(self):
        idx = np.random.randint(0, 20, (1, 6))
        lg = self.m.forward(idx)
        _, dl = cross_entropy(lg, np.random.randint(0, 20, (1, 6)))
        g = self.m.backward(dl)
        self.assertTrue(all(np.isfinite(v).all() for v in g.values()))

    def test_grad_shapes(self):
        idx = np.random.randint(0, 20, (1, 6))
        lg = self.m.forward(idx)
        _, dl = cross_entropy(lg, np.random.randint(0, 20, (1, 6)))
        g = self.m.backward(dl)
        for k, v in g.items():
            self.assertEqual(v.shape, self.m.p[k].shape, k)

    def test_numerical_gradient_multilayer(self):
        """2-layer gradient check — dh/hd clash yahin pakda tha."""
        m = ModernTransformer(12, d_model=8, n_heads=2, n_kv_heads=1,
                              n_layers=2, max_len=8, seed=3)
        idx = np.array([[1, 2, 3]])
        tgt = np.array([[2, 3, 4]])

        def loss():
            lg = m.forward(idx)
            z = lg.reshape(-1, 12)
            z = z - z.max(1, keepdims=True)
            lp = z - np.log(np.exp(z).sum(1, keepdims=True))
            return -lp[np.arange(3), tgt.reshape(-1)].mean()

        lg = m.forward(idx)
        _, dl = cross_entropy(lg, tgt)
        m.backward(dl)

        for name in ['L0.wq', 'L1.w2', 'L1.wk', 'nf_g', 'wout']:
            flat = m.p[name].reshape(-1)
            orig = flat[0]
            eps = 1e-4
            flat[0] = orig + eps
            lp = loss()
            flat[0] = orig - eps
            lm = loss()
            flat[0] = orig
            num = (lp - lm) / (2 * eps)
            ana = m.g[name].reshape(-1)[0]
            self.assertAlmostEqual(num, ana, places=3, msg=f'{name}')

    def test_save_load(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'm.npz')
            self.m.save(path)
            m2 = ModernTransformer.load(path)
            idx = np.random.randint(0, 20, (1, 5))
            np.testing.assert_allclose(self.m.forward(idx), m2.forward(idx), rtol=1e-5)

    def test_training_reduces_loss(self):
        from seetal_llm.train import train
        t = train_tokenizer(TEXT, vocab_size=200)
        ids = np.array(t.encode(TEXT))
        m = ModernTransformer(int(ids.max()) + 1, d_model=32, n_heads=4, n_kv_heads=2,
                              n_layers=2, max_len=16, seed=5)
        h = train(m, ids, steps=60, block=16, batch_size=2, lr=3e-3,
                  warmup=10, verbose=False)
        self.assertLess(h['final'], h['loss'][0])
