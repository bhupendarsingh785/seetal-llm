"""audio_features.py — log-mel spectrogram (pure torch, no torchaudio)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def _hz_to_mel(f):
    return 2595.0 * torch.log10(1.0 + f / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


class LogMelFeatureExtractor(nn.Module):
    """(B, samples) -> (B, n_mels, T) log-mel."""

    def __init__(self, n_mels: int = 80, sample_rate: int = 16000,
                 n_fft: int = 400, hop: int = 160):
        super().__init__()
        self.n_mels = n_mels
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop = hop
        # mel filterbank (n_mels, n_fft//2+1)
        n_freqs = n_fft // 2 + 1
        mel_max = _hz_to_mel(torch.tensor(float(sample_rate) / 2))
        mels = torch.linspace(0, float(mel_max), n_mels + 2)
        hz = _mel_to_hz(mels)
        bins = torch.floor((n_fft + 1) * hz / sample_rate).long().clamp(0, n_freqs - 1)
        fb = torch.zeros(n_mels, n_freqs)
        for i in range(n_mels):
            l, c, r = int(bins[i]), int(bins[i + 1]), int(bins[i + 2])
            if c > l:
                fb[i, l:c] = (torch.arange(l, c) - l) / max(1, c - l)
            if r > c:
                fb[i, c:r] = (r - torch.arange(c, r)) / max(1, r - c)
        self.register_buffer("fb", fb)
        self.register_buffer("window", torch.hann_window(n_fft))

    def forward(self, wave):
        # wave: (B, samples)
        if wave.dim() == 1:
            wave = wave.unsqueeze(0)
        B, N = wave.shape
        n_frames = max(1, 1 + (N - self.n_fft) // self.hop)
        frames = wave.unfold(1, self.n_fft, self.hop)[:, :n_frames]   # (B, T, n_fft)
        # stft(center=True) 2 frame de raha tha -> direct rfft
        spec = torch.fft.rfft(frames * self.window, dim=-1)       # (B,T,F)
        power = spec.abs() ** 2
        mel = power @ self.fb.T                                   # (B,T,n_mels)
        mel = mel.transpose(1, 2)
        return torch.log(mel + 1e-8)

__all__ = ["LogMelFeatureExtractor"]
