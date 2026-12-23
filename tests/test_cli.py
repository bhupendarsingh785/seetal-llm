"""test_cli.py — CLI aur shared nn primitives."""
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from seetal_llm.nn import (softmax, causal_mask, gelu, gelu_grad, swish,
                           swish_grad, layernorm, layernorm_back, rmsnorm,
                           rmsnorm_back, rope_tables, apply_rope,
                           apply_rope_back, apply_rope_at)


class TestNNPrimitives(unittest.TestCase):
    """Shared primitives — dono model inhe use karte hain."""

    def test_softmax_sums_one(self):
        x = np.random.randn(4, 7)
        np.testing.assert_allclose(softmax(x).sum(-1), 1, atol=1e-6)

    def test_softmax_stable_large(self):
        x = np.full((2, 3), 1e4, np.float32)
        out = softmax(x)
        self.assertTrue(np.isfinite(out).all())

    def test_causal_mask_blocks_future(self):
        m = causal_mask(4)
        self.assertTrue(m[0, 1])
        self.assertFalse(m[3, 0])
        self.assertFalse(np.diag(m).any())

    def test_gelu_zero(self):
        self.assertAlmostEqual(float(gelu(np.array([0.0]))[0]), 0.0, places=6)

    def test_gelu_grad_numerical(self):
        x = np.array([0.3, -0.7, 1.5])
        eps = 1e-5
        num = (gelu(x + eps) - gelu(x - eps)) / (2 * eps)
        np.testing.assert_allclose(gelu_grad(x), num, rtol=1e-4)

    def test_swish_zero(self):
        self.assertAlmostEqual(float(swish(np.array([0.0]))[0]), 0.0, places=6)

    def test_swish_grad_numerical(self):
        x = np.array([0.4, -1.1])
        eps = 1e-5
        num = (swish(x + eps) - swish(x - eps)) / (2 * eps)
        np.testing.assert_allclose(swish_grad(x), num, rtol=1e-4)

    def test_layernorm_normalizes(self):
        x = np.random.randn(2, 5, 8).astype(np.float32)
        out, _ = layernorm(x, np.ones(8, np.float32), np.zeros(8, np.float32))
        np.testing.assert_allclose(out.mean(-1), 0, atol=1e-5)
        np.testing.assert_allclose(out.std(-1), 1, atol=1e-2)

    def test_layernorm_back_shapes(self):
        x = np.random.randn(2, 5, 8).astype(np.float32)
        _, c = layernorm(x, np.ones(8, np.float32), np.zeros(8, np.float32))
        dx, dg, db = layernorm_back(np.random.randn(2, 5, 8).astype(np.float32), c)
        self.assertEqual(dx.shape, x.shape)
        self.assertEqual(dg.shape, (8,))
        self.assertEqual(db.shape, (8,))

    def test_rmsnorm_unit_rms(self):
        x = np.random.randn(2, 5, 8).astype(np.float32)
        out, _ = rmsnorm(x, np.ones(8, np.float32))
        np.testing.assert_allclose(np.sqrt((out ** 2).mean(-1)), 1, atol=1e-4)

    def test_rmsnorm_zeros(self):
        out, _ = rmsnorm(np.zeros((1, 3, 8), np.float32), np.ones(8, np.float32))
        self.assertTrue(np.isfinite(out).all())

    def test_rmsnorm_back_shapes(self):
        x = np.random.randn(2, 5, 8).astype(np.float32)
        _, c = rmsnorm(x, np.ones(8, np.float32))
        dx, dg = rmsnorm_back(np.random.randn(2, 5, 8).astype(np.float32), c)
        self.assertEqual(dx.shape, x.shape)
        self.assertEqual(dg.shape, (8,))

    def test_rope_roundtrip(self):
        c, s = rope_tables(8, 8)
        x = np.random.randn(1, 2, 8, 8).astype(np.float32)
        back = apply_rope_back(apply_rope(x, c, s), c, s)
        np.testing.assert_allclose(back, x, atol=1e-5)

    def test_rope_at_offset_zero_equals_plain(self):
        c, s = rope_tables(8, 8)
        x = np.random.randn(1, 1, 4, 8).astype(np.float32)
        np.testing.assert_allclose(apply_rope(x, c, s),
                                   apply_rope_at(x, c, s, 0), atol=1e-6)

    def test_rope_offset_differs(self):
        c, s = rope_tables(16, 8)
        x = np.random.randn(1, 1, 4, 8).astype(np.float32)
        a = apply_rope_at(x, c, s, 0)
        b = apply_rope_at(x, c, s, 4)
        self.assertFalse(np.allclose(a, b))

    def test_rope_norm_preserved(self):
        c, s = rope_tables(8, 8)
        x = np.random.randn(1, 2, 8, 8).astype(np.float32)
        out = apply_rope(x, c, s)
        np.testing.assert_allclose(np.linalg.norm(out, axis=-1),
                                   np.linalg.norm(x, axis=-1), rtol=1e-5)


class TestCLI(unittest.TestCase):
    """CLI — subprocess se asli invocation."""

    def _run(self, args, timeout=200, ckpt=None):
        # SEETAL_LLM_CKPT — tests ASLI checkpoint ko chhuein hi nahi.
        # (Pehle test ne production model.npz overwrite kar diya tha.)
        env = dict(os.environ)
        if ckpt:
            env['SEETAL_LLM_CKPT'] = ckpt
        return subprocess.run([sys.executable, '-m', 'seetal_llm.cli'] + args,
                              cwd=ROOT, capture_output=True, text=True,
                              timeout=timeout, env=env)

    def test_help(self):
        r = self._run(['--help'])
        self.assertEqual(r.returncode, 0)
        self.assertIn('train', r.stdout)
        self.assertIn('gen', r.stdout)
        self.assertIn('info', r.stdout)

    def test_no_args_fails_cleanly(self):
        r = self._run([])
        self.assertNotEqual(r.returncode, 0)

    def test_train_and_gen_roundtrip(self):
        """Asli train -> gen -> info. TEMP checkpoint — production safe."""
        with tempfile.TemporaryDirectory() as d:
            ckpt = os.path.join(d, 'ck')
            data = os.path.join(d, 'c.txt')
            with open(data, 'w', encoding='utf-8') as f:
                f.write('नमस्ते दोस्त। यह टेस्ट है। Hello. ' * 15)

            r = self._run(['train', '--data', data, '--steps', '15',
                           '--d-model', '16', '--heads', '2', '--layers', '1',
                           '--vocab', '120', '--block', '12'], ckpt=ckpt)
            self.assertEqual(r.returncode, 0, r.stderr[-400:])
            self.assertIn('params:', r.stdout)

            r2 = self._run(['info'], ckpt=ckpt)
            self.assertEqual(r2.returncode, 0, r2.stderr[-300:])
            self.assertIn('params:', r2.stdout)

            r3 = self._run(['gen', 'नमस्ते', '--tokens', '5', '--seed', '1'], ckpt=ckpt)
            self.assertEqual(r3.returncode, 0, r3.stderr[-300:])
            self.assertGreater(len(r3.stdout.strip()), 0)

    def test_gen_without_model_fails_cleanly(self):
        """Model na ho to saaf error, crash nahi."""
        with tempfile.TemporaryDirectory() as d:
            ckpt = os.path.join(d, 'empty')
            r = self._run(['gen', 'test'], ckpt=ckpt)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn('nahi mila', (r.stdout + r.stderr).lower())


if __name__ == '__main__':
    unittest.main()
