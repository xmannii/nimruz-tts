"""Standalone PyTorch wrapper for OpenBMB VoxCPM2 AudioVAE V2 encoder.

Encodes 16 kHz mono audio into 25 Hz 64-dim continuous latents (and patches of
shape (T, 4, 64) at 6.25 Hz) matching Caramel-2's frozen 48 kHz vocoder.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm


class CausalConv1d(nn.Conv1d):
    def __init__(self, *args, padding: int = 0, output_padding: int = 0, **kwargs):
        super().__init__(*args, **kwargs)
        self._left_pad = padding * 2 - output_padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._left_pad > 0:
            x = F.pad(x, (self._left_pad, 0))
        return super().forward(x)


def _wn_causal_conv1d(*args, **kwargs):
    return weight_norm(CausalConv1d(*args, **kwargs))


class Snake1d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.alpha
        return x + (a + 1e-9).reciprocal() * torch.sin(a * x).pow(2)


class CausalResidualUnit(nn.Module):
    def __init__(self, dim: int, dilation: int = 1, kernel: int = 7, groups: int = 1):
        super().__init__()
        pad = ((kernel - 1) * dilation) // 2
        self.block = nn.Sequential(
            Snake1d(dim),
            _wn_causal_conv1d(dim, dim, kernel_size=kernel, dilation=dilation, padding=pad, groups=groups),
            Snake1d(dim),
            _wn_causal_conv1d(dim, dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class CausalEncoderBlock(nn.Module):
    def __init__(self, output_dim: int, input_dim: int | None = None, stride: int = 1, groups: int = 1):
        super().__init__()
        input_dim = input_dim or output_dim // 2
        self.block = nn.Sequential(
            CausalResidualUnit(input_dim, dilation=1, groups=groups),
            CausalResidualUnit(input_dim, dilation=3, groups=groups),
            CausalResidualUnit(input_dim, dilation=9, groups=groups),
            Snake1d(input_dim),
            _wn_causal_conv1d(
                input_dim,
                output_dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
                output_padding=stride % 2,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AudioVAEV2Encoder(nn.Module):
    """Causal 16 kHz -> 25 Hz (64-dim) encoder matching VoxCPM2 / Caramel-2."""

    def __init__(
        self,
        encoder_dim: int = 128,
        latent_dim: int = 64,
        encoder_rates: Sequence[int] = (2, 5, 8, 8),
        depthwise: bool = True,
        sample_rate: int = 16000,
        patch_size: int = 4,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.latent_dim = latent_dim
        self.patch_size = patch_size
        self.hop_length = math.prod(encoder_rates)  # 640 samples = 40 ms (25 Hz)
        self.patch_samples = self.hop_length * patch_size  # 2560 samples = 160 ms

        d_model = encoder_dim
        layers: list[nn.Module] = [_wn_causal_conv1d(1, d_model, kernel_size=7, padding=3)]
        for stride in encoder_rates:
            d_model *= 2
            groups = d_model // 2 if depthwise else 1
            layers.append(CausalEncoderBlock(output_dim=d_model, stride=stride, groups=groups))

        self.block = nn.Sequential(*layers)
        self.fc_mu = _wn_causal_conv1d(d_model, latent_dim, kernel_size=3, padding=1)
        self.fc_logvar = _wn_causal_conv1d(d_model, latent_dim, kernel_size=3, padding=1)

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | torch.device = "cpu") -> "AudioVAEV2Encoder":
        ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
        sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        enc_sd = {}
        for k, v in sd.items():
            if k.startswith("encoder."):
                enc_sd[k[len("encoder."):]] = v
            elif k.startswith("audio_vae.encoder."):
                enc_sd[k[len("audio_vae.encoder."):]] = v
        if not enc_sd:
            raise ValueError(f"No encoder.* keys found in {path} (sample keys: {list(sd.keys())[:10]})")

        if str(device) == "cpu":
            # Avoid PyTorch ARM64 oneDNN/Xbyak JIT bug on depthwise dilated conv1d
            torch.backends.mkldnn.enabled = False
        model = cls()
        missing, unexpected = model.load_state_dict(enc_sd, strict=True)
        assert not missing and not unexpected
        model.eval().to(device)
        for p in model.parameters():
            p.requires_grad_(False)
        return model

    @torch.inference_mode()
    def encode_frames(self, wav_16k: torch.Tensor | np.ndarray, pad_to_patch: bool = True) -> torch.Tensor:
        """Encode 16 kHz mono audio -> latents of shape (B, T_frames, 64)."""
        if isinstance(wav_16k, np.ndarray):
            wav_16k = torch.from_numpy(np.asarray(wav_16k, dtype=np.float32))
        if wav_16k.ndim == 1:
            wav_16k = wav_16k.unsqueeze(0).unsqueeze(0)
        elif wav_16k.ndim == 2:
            wav_16k = wav_16k.unsqueeze(1)
        device = next(self.parameters()).device
        x = wav_16k.to(device=device, dtype=torch.float32)

        pad_unit = self.patch_samples if pad_to_patch else self.hop_length
        rem = x.shape[-1] % pad_unit
        if rem != 0:
            x = F.pad(x, (0, pad_unit - rem))

        h = self.block(x)
        mu = self.fc_mu(h)  # (B, 64, T_frames)
        return mu.transpose(1, 2).contiguous()

    @torch.inference_mode()
    def encode_patches(self, wav_16k: torch.Tensor | np.ndarray) -> torch.Tensor:
        """Encode 16 kHz mono audio -> patches of shape (T_patches, patch_size, 64)."""
        frames = self.encode_frames(wav_16k, pad_to_patch=True)  # (1, T_frames, 64)
        assert frames.shape[0] == 1
        n_patches = frames.shape[1] // self.patch_size
        return frames[0, : n_patches * self.patch_size].reshape(n_patches, self.patch_size, self.latent_dim)
