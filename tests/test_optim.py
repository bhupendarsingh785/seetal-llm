"""test_optim.py — KV cache, repetition penalty, accumulation, validation."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from seetal_llm.modern import ModernTransformer
from seetal_llm.kvcache import (KVCache, forward_cached, generate_cached,
                                apply_rope_at)
from seetal_llm.generate import generate
from seetal_llm.optim import split_data, train_with_val
from seetal_llm.tokenizer import train_tokenizer
from seetal_llm.train import train

TEXT = 'नमस्ते दोस्त। यह एक टेस्ट है। Hello world. ' * 25


def _model(vocab=200, seed=1):
    return ModernTransformer(vocab, d_model=32, n_heads=4, n_kv_heads=2,
                             n_layers=2, max_len=24, seed=seed)


class TestKVCache(unittest.TestCase):
    def setUp(self):
        self.tok = train_tokenizer(TEXT, vocab_size=200)
        # vocab tokenizer ke ASLI max se — warna OOV index error
        ids = self.tok.encode(TEXT)
        self.m = _model(max(ids) + 1)

    def test_cache_init(self):
        c = KVCache(2, 24, 2, 8)
        self.assertEqual(c.pos, 0)
        self.assertTrue(c.has_room())

    def test_cache_reset(self):
        c = KVCache(2, 24, 2, 8)
        c.pos = 5
        c.reset()
        self.assertEqual(c.pos, 0)

    def test_has_room_limit(self):
        c = KVCache(2, 8, 2, 4)
        c.pos = 8
        self.assertFalse(c.has_room())

    def test_cached_matches_uncached(self):
        """SABSE ZAROORI — cache se output badalna nahi chahiye.

        NOTE: sirf tab jab poora sequence max_len ke ANDAR ho.
        Cache max_len par ruk jaata hai (RoPE ki wajah se sliding exact
        nahi ho sakta) — woh documented limitation hai, bug nahi.
        """
        prompt = 'नमस्ते'
        n_prompt = len(self.tok.encode(prompt))
        budget = self.m.max_len - n_prompt - 1
        self.assertGreater(budget, 0, 'prompt hi max_len se bada hai')
        n = min(8, budget)
        a = generate(self.m, self.tok, prompt, max_new=n, temperature=0, seed=1)
        b = generate_cached(self.m, self.tok, prompt, max_new=n, temperature=0, seed=1)
        self.assertEqual(a, b)

    def test_cache_pos_advances(self):
        c = KVCache(self.m.n_layers, self.m.max_len, self.m.n_kv_heads, self.m.d_head)
        idx = np.array([[1, 2, 3]])
        forward_cached(self.m, idx, c)
        self.assertEqual(c.pos, 3)
        forward_cached(self.m, np.array([[4]]), c)
        self.assertEqual(c.pos, 4)

    def test_rope_offset(self):
        """apply_rope_at offset 0 par apply_rope jaisa hona chahiye."""
        from seetal_llm.modern import rope_tables, apply_rope
        cos, sin = rope_tables(8, 8)
        x = np.random.randn(1, 1, 4, 8).astype(np.float32)
        a = apply_rope(x, cos, sin)
        b = apply_rope_at(x, cos, sin, 0)
        np.testing.assert_allclose(a, b, atol=1e-6)

    def test_repetition_penalty_runs(self):
        out = generate_cached(self.m, self.tok, 'नमस्ते', max_new=8,
                              repetition_penalty=1.5, seed=1)
        self.assertIsInstance(out, str)
        self.assertGreater(len(out), 0)

    def test_cache_full_stops(self):
        """Cache bhar jaaye to crash nahi — ruk jaaye."""
        ids = self.tok.encode(TEXT)
        m = ModernTransformer(max(ids) + 1, d_model=16, n_heads=2, n_kv_heads=1,
                              n_layers=1, max_len=8, seed=1)
        out = generate_cached(m, self.tok, 'नमस्ते', max_new=50, seed=1)
        self.assertIsInstance(out, str)


class TestOptim(unittest.TestCase):
    def test_split_data(self):
        ids = np.arange(100)
        tr, va = split_data(ids, 0.1)
        self.assertEqual(len(tr), 90)
        self.assertEqual(len(va), 10)
        self.assertEqual(tr[-1], 89)
        self.assertEqual(va[0], 90)

    def test_split_no_overlap(self):
        ids = np.arange(100)
        tr, va = split_data(ids, 0.2)
        self.assertEqual(len(set(tr) & set(va)), 0)

    def test_train_with_val_runs(self):
        tok = train_tokenizer(TEXT, vocab_size=200)
        ids = np.array(tok.encode(TEXT))
        tr, va = split_data(ids, 0.1)
        m = _model(int(ids.max()) + 1)
        h = train_with_val(m, tr, va, steps=30, block=12, batch_size=1,
                           accum=2, lr=3e-3, warmup=5, eval_every=15,
                           verbose=False)
        self.assertIn('train', h)
        self.assertGreater(len(h['train']), 0)
        self.assertIsNotNone(h['final_train'])
        self.assertTrue(np.isfinite(h['final_train']))

    def test_accumulation_reduces_loss(self):
        """Gradient accumulation ke saath loss girna chahiye."""
        tok = train_tokenizer(TEXT, vocab_size=200)
        ids = np.array(tok.encode(TEXT))
        tr, va = split_data(ids, 0.1)
        m = _model(int(ids.max()) + 1)
        h = train_with_val(m, tr, va, steps=40, block=12, batch_size=1,
                           accum=3, lr=3e-3, warmup=5, eval_every=0,
                           verbose=False)
        self.assertLess(h['final_train'], h['train'][0])

    def test_val_tracked(self):
        tok = train_tokenizer(TEXT, vocab_size=200)
        ids = np.array(tok.encode(TEXT))
        tr, va = split_data(ids, 0.15)
        m = _model(int(ids.max()) + 1)
        h = train_with_val(m, tr, va, steps=40, block=12, batch_size=1,
                           accum=2, lr=3e-3, warmup=5, eval_every=20,
                           verbose=False)
        self.assertGreater(len(h['val']), 0)
        self.assertIsNotNone(h['best_val'])


if __name__ == '__main__':
    unittest.main()
