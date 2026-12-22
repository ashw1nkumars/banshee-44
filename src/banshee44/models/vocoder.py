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


def istft_matrix(real: torch.Tensor, imag: torch.Tensor, n_fft: int, hop: int) -> torch.Tensor:
    """Centered inverse STFT with a Hann window from (B, bins, T) parts, using only matmul and pad.

    Frames come from a windowed inverse real DFT, overlap-add is a sum of shifted blocks (it
    needs n_fft to be a multiple of hop), and the window envelope is divided out like torch.istft.
    """
    bins, frames = real.shape[1], real.shape[2]
    if n_fft % hop:
        raise ValueError("n_fft must be a multiple of hop")
    ratio = n_fft // hop
    device = real.device
    k = torch.arange(bins, device=device, dtype=torch.float32)[:, None]
    n = torch.arange(n_fft, device=device, dtype=torch.float32)[None, :]
    angle = 2 * torch.pi * k * n / n_fft
    weight = torch.full((bins, 1), 2.0 / n_fft, device=device)
    weight[0] = weight[-1] = 1.0 / n_fft  # DC and Nyquist appear once in the inverse DFT
    window = torch.hann_window(n_fft, device=device)
    cos_basis = weight * angle.cos() * window
    sin_basis = weight * angle.sin() * window
    blocks = real.transpose(1, 2) @ cos_basis - imag.transpose(1, 2) @ sin_basis

    def overlap_add(x: torch.Tensor) -> torch.Tensor:
        # x is (B, T, n_fft); block j of frame t lands at hop-block t + j.
        x = x.reshape(x.shape[0], frames, ratio, hop)
        total = x.new_zeros(x.shape[0], frames + ratio - 1, hop)
        for j in range(ratio):
            total = total + F.pad(x[:, :, j, :], (0, 0, j, ratio - 1 - j))
        return total.reshape(x.shape[0], -1)

    envelope = overlap_add((window**2).expand(1, frames, n_fft))
    wav = overlap_add(blocks) / envelope.clamp_min(1e-11)
    return wav[:, n_fft // 2 : n_fft // 2 + (frames - 1) * hop]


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

    def spectrum(self, mel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, n_mels, T) normalised log-mel -> real and imaginary STFT parts, (B, bins, T)."""
        x = self.norm_in(self.embed(mel).transpose(1, 2))
        for block in self.blocks:
            x = block(x)
        out = self.head(self.norm_out(x)).transpose(1, 2)
        log_mag, phase = out.chunk(2, dim=1)
        mag = log_mag.clamp(max=8.0).exp()
        return mag * phase.cos(), mag * phase.sin()

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """(B, n_mels, T) normalised log-mel -> (B, (T - 1) * hop) waveform."""
        real, imag = self.spectrum(mel)
        return istft(torch.complex(real, imag), self.cfg.n_fft, self.cfg.hop_length)

    def forward_matrix(self, mel: torch.Tensor) -> torch.Tensor:
        """Same waveform as forward, with the inverse STFT written as plain matrix operations.

        ONNX has no inverse STFT operator, so the exported graph uses this path.
        """
        return istft_matrix(*self.spectrum(mel), self.cfg.n_fft, self.cfg.hop_length)
