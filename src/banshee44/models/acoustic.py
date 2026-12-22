"""Acoustic model: phonemes to mel spectrogram, aligned by monotonic alignment search.

The encoder predicts one mean mel vector per phoneme. Frames are aligned to phonemes by
maximising Gaussian likelihood, a duration predictor learns the alignment, and a
convolutional decoder refines the upsampled means into the final mel.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from banshee44.config import AUDIO
from banshee44.models.align import durations_to_path, maximum_path
from banshee44.text.symbols import SYMBOLS


@dataclass(frozen=True)
class AcousticConfig:
    n_symbols: int = len(SYMBOLS)
    n_mels: int = AUDIO.n_mels
    d_model: int = 192
    n_conv: int = 4
    n_attn: int = 2
    n_heads: int = 2
    d_ff: int = 768
    n_decoder: int = 6
    dropout: float = 0.1


def sinusoidal(length: int, dim: int, device: torch.device) -> torch.Tensor:
    pos = torch.arange(length, device=device)[:, None]
    freq = torch.exp(-torch.arange(0, dim, 2, device=device) * (9.21 / dim))
    angles = pos * freq[None, :]
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


def length_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """(B,) lengths -> (B, max_len) bool, True on valid positions."""
    return torch.arange(max_len, device=lengths.device)[None, :] < lengths[:, None]


class ConvBlock(nn.Module):
    """Residual conv + GELU + LayerNorm over (B, T, C), zeroing padded positions."""

    def __init__(self, dim: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        pad = dilation * (kernel - 1) // 2
        self.conv = nn.Conv1d(dim, dim, kernel, padding=pad, dilation=dilation)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        keep = mask[:, :, None].to(x.dtype)
        y = self.conv((x * keep).transpose(1, 2)).transpose(1, 2)
        return (x + self.drop(self.norm(F.gelu(y)))) * keep


class AttentionBlock(nn.Module):
    """Pre-norm self-attention and feed-forward block.

    Written with plain matmuls instead of nn.TransformerEncoder so the ONNX export keeps the
    sequence length dynamic.
    """

    def __init__(self, dim: int, heads: int, ff_dim: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ff = nn.Sequential(nn.Linear(dim, ff_dim), nn.GELU(), nn.Linear(ff_dim, dim))
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q, k, v = (
            t.reshape(batch, length, self.heads, dim // self.heads).transpose(1, 2)
            for t in (q, k, v)
        )
        scores = q @ k.transpose(-1, -2) * (dim // self.heads) ** -0.5
        scores = scores + (~mask)[:, None, None, :].to(x.dtype) * -1e9
        attended = (scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(batch, length, dim)
        x = x + self.drop(self.proj(attended))
        return x + self.drop(self.ff(self.norm2(x)))


class TextEncoder(nn.Module):
    def __init__(self, cfg: AcousticConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.n_symbols, cfg.d_model, padding_idx=0)
        self.convs = nn.ModuleList(
            ConvBlock(cfg.d_model, 5, 1, cfg.dropout) for _ in range(cfg.n_conv)
        )
        self.attn = nn.ModuleList(
            AttentionBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
            for _ in range(cfg.n_attn)
        )
        self.out_norm = nn.LayerNorm(cfg.d_model)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.embed(tokens) * self.cfg.d_model**0.5
        x = x + sinusoidal(tokens.shape[1], self.cfg.d_model, tokens.device)
        for conv in self.convs:
            x = conv(x, mask)
        for block in self.attn:
            x = block(x, mask)
        return self.out_norm(x) * mask[:, :, None]


class DurationPredictor(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.blocks = nn.ModuleList(ConvBlock(dim, 3, 1, dropout) for _ in range(2))
        self.proj = nn.Linear(dim, 1)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            h = block(h, mask)
        return self.proj(h).squeeze(-1)


class Decoder(nn.Module):
    """Predicts a residual on top of the upsampled phoneme means."""

    def __init__(self, cfg: AcousticConfig):
        super().__init__()
        self.inp = nn.Linear(cfg.n_mels + 1, cfg.d_model)
        dilations = [1, 2, 4, 1, 2, 4]
        self.blocks = nn.ModuleList(
            ConvBlock(cfg.d_model, 5, dilations[i % len(dilations)], cfg.dropout)
            for i in range(cfg.n_decoder)
        )
        self.out = nn.Linear(cfg.d_model, cfg.n_mels)

    def forward(self, means: torch.Tensor, phase: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.inp(torch.cat([means, phase[:, :, None]], dim=-1))
        for block in self.blocks:
            x = block(x, mask)
        return (means + self.out(x)) * mask[:, :, None]


@dataclass
class AcousticOutput:
    mel: torch.Tensor  # (B, T, n_mels)
    durations: torch.Tensor  # (B, N) frames per token
    losses: dict[str, torch.Tensor] | None = None


class AcousticModel(nn.Module):
    def __init__(self, cfg: AcousticConfig | None = None):
        super().__init__()
        self.cfg = cfg or AcousticConfig()
        self.encoder = TextEncoder(self.cfg)
        self.mean_proj = nn.Linear(self.cfg.d_model, self.cfg.n_mels)
        self.duration = DurationPredictor(self.cfg.d_model, self.cfg.dropout)
        self.decoder = Decoder(self.cfg)

    def _expand(
        self, means: torch.Tensor, path: torch.Tensor, mel_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Upsample per-token means to frames and compute each frame's position in its token."""
        expanded = path.transpose(1, 2) @ means
        starts = path.argmax(dim=2).float()  # first frame of each token
        lengths = path.sum(dim=2).clamp_min(1.0)
        frame_start = path.transpose(1, 2) @ starts[:, :, None]
        frame_len = (path.transpose(1, 2) @ lengths[:, :, None]).clamp_min(1.0)
        frames = torch.arange(path.shape[2], device=path.device)[None, :, None]
        phase = ((frames - frame_start) + 0.5) / frame_len
        return expanded, phase.squeeze(-1) * mel_mask

    def forward(
        self,
        tokens: torch.Tensor,
        token_lens: torch.Tensor,
        mel: torch.Tensor,
        mel_lens: torch.Tensor,
    ) -> AcousticOutput:
        """Training pass. mel is (B, T, n_mels), normalised. Returns prediction and losses."""
        token_mask = length_mask(token_lens, tokens.shape[1])
        mel_mask = length_mask(mel_lens, mel.shape[1])
        h = self.encoder(tokens, token_mask)
        means = self.mean_proj(h)

        with torch.no_grad():
            # Gaussian log-likelihood with unit variance, dropping terms constant in the path.
            logp = (
                means @ mel.transpose(1, 2)
                - 0.5 * (means**2).sum(-1, keepdim=True)
                - 0.5 * (mel**2).sum(-1)[:, None, :]
            )
            path = maximum_path(
                logp.float().cpu().numpy(), token_lens.cpu().numpy(), mel_lens.cpu().numpy()
            )
            path = torch.from_numpy(path).to(mel.device)
            durations = path.sum(dim=2)

        expanded, phase = self._expand(means, path, mel_mask)
        pred = self.decoder(expanded, phase, mel_mask)

        log_dur = self.duration(h.detach(), token_mask)
        frames = mel_mask[:, :, None].sum() * self.cfg.n_mels
        tokens_total = token_mask.sum()
        losses = {
            "mel": ((pred - mel).abs() * mel_mask[:, :, None]).sum() / frames,
            "mean": (0.5 * (expanded - mel) ** 2 * mel_mask[:, :, None]).sum() / frames,
            "duration": (((log_dur - torch.log1p(durations)) ** 2) * token_mask).sum()
            / tokens_total,
        }
        return AcousticOutput(pred, durations, losses)

    def plan(
        self, tokens: torch.Tensor, token_mask: torch.Tensor, speed: float | torch.Tensor = 1.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token mean mels and whole-frame durations: synthesis before upsampling."""
        h = self.encoder(tokens, token_mask)
        log_dur = self.duration(h, token_mask)
        durations = ((log_dur.exp() - 1) / speed).round().clamp_min(1) * token_mask
        return self.mean_proj(h), durations

    @torch.no_grad()
    def infer(
        self, tokens: torch.Tensor, token_lens: torch.Tensor, speed: float = 1.0
    ) -> AcousticOutput:
        """Synthesis pass: durations come from the predictor. Returns (B, T, n_mels)."""
        token_mask = length_mask(token_lens, tokens.shape[1])
        means, durations = self.plan(tokens, token_mask, speed)
        mel_lens = durations.sum(dim=1).long()
        n_frames = int(mel_lens.max())
        mel_mask = length_mask(mel_lens, n_frames)
        path = durations_to_path(durations.long(), n_frames)
        expanded, phase = self._expand(means, path, mel_mask)
        return AcousticOutput(self.decoder(expanded, phase, mel_mask), durations.long())
