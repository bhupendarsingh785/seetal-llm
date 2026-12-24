"""encoders.py — image / audio / video token encoders.

v0.4 ZIP truncation me kho gaya tha. Tests se rebuild (24 Dec 2026).

Shapes (tests me likhe hue):
  ImagePatchEncoder(32,8)(randn(2,3,32,32))   -> (2,16,32)
  AudioTokenEncoder(32,80)(mel (2,80,T))      -> (2,T,32)
  VideoFrameEncoder(32,8,1,4)(randn(2,3,3,32,32)) -> (2,48,32)
  MultimodalProjector(32,64)(a)               -> (2,16,64)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class ImagePatchEncoder(nn.Module):
    """(B,3,H,W) -> (B, n_patches, dim). Patch = square chunk."""

    def __init__(self, dim: int, patch: int = 8, in_ch: int = 3):
        super().__init__()
        self.patch = patch
        self.proj = nn.Linear(in_ch * patch * patch, dim)

    def forward(self, x):
        if x.dim() != 4:
            raise ValueError(f"image (B,C,H,W) chahiye, mila {tuple(x.shape)}")
        B, C, H, W = x.shape
        if H % self.patch or W % self.patch:
            raise ValueError(f"H,W ({H},{W}) patch {self.patch} se divide nahi")
        p = self.patch
        # (B, C, H//p, p, W//p, p) -> (B, n_patches, C*p*p)
        patches = x.reshape(B, C, H // p, p, W // p, p)
        patches = patches.permute(0, 2, 4, 1, 3, 5).reshape(B, -1, C * p * p)
        return self.proj(patches)


class AudioTokenEncoder(nn.Module):
    """(B, n_mels, T) -> (B, T, dim)."""

    def __init__(self, dim: int, n_mels: int = 80):
        super().__init__()
        self.proj = nn.Linear(n_mels, dim)

    def forward(self, mel):
        if mel.dim() != 3:
            raise ValueError(f"mel (B, n_mels, T) chahiye, mila {tuple(mel.shape)}")
        x = mel.transpose(1, 2)          # (B, T, n_mels)
        return self.proj(x)


class VideoFrameEncoder(nn.Module):
    """(B, C, T, H, W) -> (B, T*n_patches, dim)."""

    def __init__(self, dim: int, patch: int = 8, temporal_layers: int = 1,
                 heads: int = 4, in_ch: int = 3):
        super().__init__()
        self.patch = patch
        self.patch_enc = nn.Linear(in_ch * patch * patch, dim)
        self.temporal_layers = temporal_layers
        self.heads = heads

    def forward(self, x):
        if x.dim() != 5:
            raise ValueError(
                f"video (B,C,T,H,W) chahiye, mila {tuple(x.shape)}")
        B, C, T, H, W = x.shape
        p = self.patch
        if H % p or W % p:
            raise ValueError(f"H,W ({H},{W}) patch {p} se divide nahi")
        frames = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        patches = frames.reshape(B * T, C, H // p, p, W // p, p)
        patches = patches.permute(0, 2, 4, 1, 3, 5).reshape(B * T, -1, C * p * p)
        tok = self.patch_enc(patches)                     # (B*T, n_patches, dim)
        n_patches = tok.shape[1]
        tok = tok.reshape(B, T * n_patches, -1)
        return tok


class MultimodalProjector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        return self.proj(x)


class MultimodalInputAdapter(nn.Module):
    """text + image + audio + video tokens -> ek sequence."""

    def __init__(self, text_dim: int, image_dim: int, audio_dim: int, video_dim: int):
        super().__init__()
        self.dims = (text_dim, image_dim, audio_dim, video_dim)
        # sabko text_dim par project karo
        self.image_proj = nn.Linear(image_dim, text_dim)
        self.audio_proj = nn.Linear(audio_dim, text_dim)
        self.video_proj = nn.Linear(video_dim, text_dim)

    def forward(self, text_embeds=None, image_tokens=None,
                audio_tokens=None, video_tokens=None):
        parts = []
        if text_embeds is not None:
            parts.append(text_embeds)
        if image_tokens is not None:
            parts.append(self.image_proj(image_tokens))
        if audio_tokens is not None:
            parts.append(self.audio_proj(audio_tokens))
        if video_tokens is not None:
            parts.append(self.video_proj(video_tokens))
        if not parts:
            raise ValueError("kuch bhi nahi diya (text/image/audio/video)")
        return torch.cat(parts, dim=1)

__all__ = ["ImagePatchEncoder", "AudioTokenEncoder", "VideoFrameEncoder", "MultimodalProjector", "MultimodalInputAdapter"]
