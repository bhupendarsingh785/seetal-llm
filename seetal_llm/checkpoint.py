"""Safe NumPy checkpointing, including Adam state.

The format uses NPZ arrays plus JSON metadata; it never unpickles objects.
Tokenizer files remain separate and must be versioned with the checkpoint.
"""
from __future__ import annotations


# Public API — kya bahar se use ho sakta hai
__all__ = [
    'load_checkpoint',
    'save_checkpoint',
]


import json
from pathlib import Path
import numpy as np

from .model import Transformer
from .modern import ModernTransformer

_FORMAT_VERSION = 1


def _model_config(model):
    cfg = {
        "vocab_size": int(model.vocab_size),
        "d_model": int(model.d_model),
        "n_heads": int(model.n_heads),
        "n_layers": int(model.n_layers),
        "max_len": int(model.max_len),
    }
    if isinstance(model, ModernTransformer):
        cfg["n_kv_heads"] = int(model.n_kv_heads)
        cfg["ffn_mult"] = float(model.hidden / model.d_model)
        kind = "modern"
    elif isinstance(model, Transformer):
        kind = "basic"
    else:
        raise TypeError(f"unsupported model class: {type(model).__name__}")
    return kind, cfg


def save_checkpoint(path, model, *, step=None, extra=None):
    """Save weights, Adam moments and step counter atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    kind, cfg = _model_config(model)
    meta = {
        "format_version": _FORMAT_VERSION,
        "model_type": kind,
        "model_config": cfg,
        "optimizer_step": int(getattr(model, "t", 0)),
        "training_step": int(step if step is not None else getattr(model, "t", 0)),
        "extra": extra or {},
    }
    arrays = {"__metadata_json__": np.asarray(json.dumps(meta, ensure_ascii=False))}
    for name, value in model.p.items():
        arrays["param::" + name] = value
    for name, value in model.m.items():
        arrays["adam_m::" + name] = value
    for name, value in model.v.items():
        arrays["adam_v::" + name] = value

    tmp = path.with_suffix(path.suffix + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)
    return meta


def load_checkpoint(path):
    """Load model + optimizer state and return (model, metadata)."""
    with np.load(path, allow_pickle=False) as archive:
        if "__metadata_json__" not in archive:
            raise ValueError("checkpoint metadata missing")
        meta = json.loads(str(archive["__metadata_json__"].item()))
        if meta.get("format_version") != _FORMAT_VERSION:
            raise ValueError("unsupported checkpoint format version")
        cfg = meta["model_config"]
        if meta["model_type"] == "modern":
            model = ModernTransformer(**cfg)
        elif meta["model_type"] == "basic":
            model = Transformer(**cfg)
        else:
            raise ValueError("unknown model type")

        for name in model.p:
            for prefix, target in (("param::", model.p), ("adam_m::", model.m),
                                   ("adam_v::", model.v)):
                key = prefix + name
                if key not in archive:
                    raise ValueError(f"checkpoint array missing: {key}")
                value = archive[key]
                if value.shape != target[name].shape:
                    raise ValueError(f"shape mismatch for {key}")
                target[name] = value.copy()
        model.t = int(meta["optimizer_step"])
        model.g = {name: np.zeros_like(value) for name, value in model.p.items()}
        return model, meta
