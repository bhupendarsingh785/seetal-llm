"""Evaluation helpers for the small NumPy research model.

These helpers are intentionally simple and deterministic. They are not a
replacement for held-out document-level benchmark suites.
"""
from __future__ import annotations


# Public API — kya bahar se use ho sakta hai
__all__ = [
    'evaluate_loss',
]


import math
import numpy as np

from .train import cross_entropy, get_batch


def evaluate_loss(model, data, block=64, batch_size=4, batches=20, seed=1234):
    """Return mean held-out next-token loss over deterministic random windows.

    `data` must already be a validation-only token stream. Split documents
    before tokenization to avoid train/validation leakage.
    """
    data = np.asarray(data)
    if data.ndim != 1:
        raise ValueError("data must be a one-dimensional token array")
    if len(data) <= block + 1:
        raise ValueError("validation data must contain more than block + 1 tokens")
    if batch_size < 1 or batches < 1:
        raise ValueError("batch_size and batches must be positive")
    if block > int(model.max_len):
        raise ValueError("block cannot exceed model.max_len")

    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(batches):
        x, y = get_batch(data, block, batch_size, rng)
        logits = model.forward(x)
        loss, _ = cross_entropy(logits, y)
        if not np.isfinite(loss):
            raise FloatingPointError("non-finite validation loss")
        losses.append(loss)
    mean_loss = float(np.mean(losses))
    return {
        "loss": mean_loss,
        "perplexity": float(math.exp(min(mean_loss, 80.0))),
        "batches": int(batches),
        "tokens": int(batches * batch_size * block),
    }
