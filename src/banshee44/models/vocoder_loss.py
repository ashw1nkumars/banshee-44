"""Training losses for the vocoder."""

import torch
import torch.nn.functional as F
from torch import nn

from banshee44.models.vocoder import stft


class MultiResolutionStftLoss(nn.Module):
    """Spectral convergence plus log magnitude L1, averaged over several window sizes."""

    def __init__(self, sizes: tuple[int, ...] = (512, 1024, 2048)):
        super().__init__()
        self.sizes = sizes

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        total = pred.new_zeros(())
        for n_fft in self.sizes:
            hop = n_fft // 4
            p = stft(pred, n_fft, hop).abs()
            t = stft(target, n_fft, hop).abs()
            convergence = torch.linalg.vector_norm(t - p) / torch.linalg.vector_norm(t).clamp_min(
                1e-7
            )
            log_mag = F.l1_loss(torch.log(p.clamp_min(1e-7)), torch.log(t.clamp_min(1e-7)))
            total = total + convergence + log_mag
        return total / len(self.sizes)


def mel_l1(pred_mel: torch.Tensor, target_mel: torch.Tensor) -> torch.Tensor:
    frames = min(pred_mel.shape[-1], target_mel.shape[-1])
    return F.l1_loss(pred_mel[..., :frames], target_mel[..., :frames])
