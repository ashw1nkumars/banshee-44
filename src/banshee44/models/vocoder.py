"""Mel to waveform: ConvNeXt blocks predict STFT magnitude and phase, then an inverse STFT."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from banshee44.config import AUDIO


@dataclass(frozen=True)
class VocoderConfig:
    n_mels: int = AUDIO.n_mels
    n_fft: int = AUDIO.n_fft
    hop_length: int = AUDIO.hop_length
    dim: int = 256
    ff_mult: int = 2
    n_blocks: int = 8
    kernel: int = 7


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, ff_mult: int, kernel: int, n_blocks: int):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.up = nn.Linear(dim, dim * ff_mult)
        self.down = nn.Linear(dim * ff_mult, dim)
        self.scale = nn.Parameter(torch.full((dim,), 1.0 / n_blocks))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x is (B, T, C)."""
        y = self.dwconv(x.transpose(1, 2)).transpose(1, 2)
        y = self.down(F.gelu(self.up(self.norm(y))))
        return x + self.scale * y


def stft(wav: torch.Tensor, n_fft: int, hop: int) -> torch.Tensor:
    window = torch.hann_window(n_fft, device=wav.device)
    return torch.stft(wav, n_fft, hop, window=window, return_complex=True)


def istft(spec: torch.Tensor, n_fft: int, hop: int) -> torch.Tensor:
    window = torch.hann_window(n_fft, device=spec.device)
    return torch.istft(spec, n_fft, hop, window=window)


class Vocoder(nn.Module):
    def __init__(self, cfg: VocoderConfig | None = None):
        super().__init__()
        self.cfg = cfg or VocoderConfig()
        c = self.cfg
        self.embed = nn.Conv1d(c.n_mels, c.dim, c.kernel, padding=c.kernel // 2)
        self.norm_in = nn.LayerNorm(c.dim)
        self.blocks = nn.ModuleList(
            ConvNeXtBlock(c.dim, c.ff_mult, c.kernel, c.n_blocks) for _ in range(c.n_blocks)
        )
        self.norm_out = nn.LayerNorm(c.dim)
        self.head = nn.Linear(c.dim, c.n_fft + 2)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """(B, n_mels, T) normalised log-mel -> (B, (T - 1) * hop) waveform."""
        c = self.cfg
        x = self.norm_in(self.embed(mel).transpose(1, 2))
        for block in self.blocks:
            x = block(x)
        out = self.head(self.norm_out(x)).transpose(1, 2)
        log_mag, phase = out.chunk(2, dim=1)
        mag = log_mag.clamp(max=8.0).exp()
        spec = torch.polar(mag, phase)
        return istft(spec, c.n_fft, c.hop_length)
