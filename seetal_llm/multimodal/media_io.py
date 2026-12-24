"""media_io.py — audio/video decode (TorchCodec chahiye)."""
from __future__ import annotations


def decode_audio(path):
    """Audio file decode karo. TorchCodec na ho to saaf error."""
    try:
        import torchcodec  # noqa: F401
    except Exception:
        raise RuntimeError(
            "Install TorchCodec to decode audio: pip install torchcodec")
    raise RuntimeError("TorchCodec available but decode_audio stub hai")

__all__ = ["decode_audio"]
