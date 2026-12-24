"""tokenizer.py — BPE tokenizer, scratch se.

## Kyun BPE

Byte-Pair Encoding (Sennrich et al. 2016) — LLM ka standard. Har common
shabd ek token, durlabh shabd sub-word me toot jaata hai.

## Do mode

1. **HF tokenizers** (agar available) — tez, production-grade
2. **Scratch BPE** — agar HF na ho to bhi chale

Dono ka **same interface** — baaki code ko farak nahi padta.
"""


# Public API — kya bahar se use ho sakta hai
__all__ = [
    'HFTokenizer',
    'ScratchBPE',
    'train_tokenizer',
]

import json
import os
import re
from collections import Counter

try:
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    HAS_HF = True
except ImportError:
    HAS_HF = False


class ScratchBPE:
    """BPE from scratch — koi dependency nahi.

    Args:
        vocab_size: target vocabulary size
    """

    def __init__(self, vocab_size=512):
        self.vocab_size = vocab_size
        self.merges = {}          # (a, b) -> new_id
        self.vocab = {}           # id -> bytes
        self._next_id = 0

    def _init_vocab(self):
        """256 bytes se shuru."""
        self.vocab = {i: bytes([i]) for i in range(256)}
        self._next_id = 256

    @staticmethod
    def _get_pairs(ids):
        """Consecutive pairs ki count."""
        return Counter(zip(ids, ids[1:]))

    def train(self, text, verbose=False):
        """BPE merges seekho.

        Args:
            text: training text
            verbose: progress dikhao
        """
        self._init_vocab()
        ids = list(text.encode('utf-8'))
        if not ids:
            return

        while self._next_id < self.vocab_size:
            pairs = self._get_pairs(ids)
            if not pairs:
                break
            best = max(pairs, key=pairs.get)
            if pairs[best] < 2:
                break

            a, b = best
            new_id = self._next_id
            self.merges[(a, b)] = new_id
            self.vocab[new_id] = self.vocab[a] + self.vocab[b]
            self._next_id += 1

            # merge karo
            out = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and ids[i] == a and ids[i + 1] == b:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out

            if verbose and new_id % 64 == 0:
                print(f'  merge {new_id}: {self.vocab[new_id][:20]!r}')

    def encode(self, text):
        """Text -> token ids."""
        ids = list(text.encode('utf-8'))
        while len(ids) > 1:
            pairs = self._get_pairs(ids)
            # sabse purana merge jo milta hai
            candidate = min(
                (p for p in pairs if p in self.merges),
                key=lambda p: self.merges[p],
                default=None
            )
            if candidate is None:
                break
            a, b = candidate
            new_id = self.merges[(a, b)]
            out = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1 and ids[i] == a and ids[i + 1] == b:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids

    def decode(self, ids):
        """Token ids -> text."""
        raw = b''.join(self.vocab.get(i, b'') for i in ids)
        return raw.decode('utf-8', errors='replace')

    def save(self, path):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({
                'vocab_size': self.vocab_size,
                'merges': [[a, b, i] for (a, b), i in self.merges.items()],
                'next_id': self._next_id,
                'kind': 'scratch'
            }, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
        t = cls(d['vocab_size'])
        t.merges = {(a, b): i for a, b, i in d['merges']}
        t._next_id = d['next_id']
        t.vocab = {i: bytes([i]) for i in range(256)}
        for (a, b), i in t.merges.items():
            t.vocab[i] = t.vocab.get(a, b'') + t.vocab.get(b, b'')
        return t


class HFTokenizer:
    """HuggingFace tokenizers — tez BPE."""

    def __init__(self, tok):
        self.tok = tok

    @classmethod
    def train(cls, text, vocab_size=512):
        tok = Tokenizer(models.BPE(unk_token=None))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=[],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
        )
        tok.train_from_iterator([text], trainer)
        return cls(tok)

    def encode(self, text):
        return self.tok.encode(text).ids

    def decode(self, ids):
        return self.tok.decode(ids)

    def save(self, path):
        self.tok.save(path)

    @classmethod
    def load(cls, path):
        return cls(Tokenizer.from_file(path))


def train_tokenizer(text, vocab_size=512, prefer_hf=True):
    """Best available tokenizer train karo.

    Args:
        text: training text
        vocab_size: vocabulary size
        prefer_hf: HF available ho to use karo

    Returns:
        tokenizer object (encode/decode/save/load)
    """
    if prefer_hf and HAS_HF:
        try:
            return HFTokenizer.train(text, vocab_size)
        except Exception:
            pass
    t = ScratchBPE(vocab_size)
    t.train(text)
    return t
