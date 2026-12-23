from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from banshee44.audio import MelExtractor
from banshee44.data.dataset import Features, VocoderData
from banshee44.models.vocoder import Vocoder, VocoderConfig
from banshee44.models.vocoder_loss import MultiResolutionStftLoss, mel_l1
from banshee44.train.trainer import TrainConfig, fit


def train_vocoder(
    features_dir: Path,
    cfg: TrainConfig,
    batch_size: int = 16,
    segment_frames: int = 48,
    model_cfg: VocoderConfig | None = None,
    workers: int = 2,
) -> list[float]:
    features = Features(features_dir)
    train = VocoderData(features, "train", segment_frames)
    val = VocoderData(features, "val", segment_frames)
    loader = DataLoader(
        train,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=workers,
        persistent_workers=workers > 0,
    )
    stft_loss = MultiResolutionStftLoss()
    mel = MelExtractor()
    stats = features.stats

    def losses(model: Vocoder, batch: tuple) -> dict[str, torch.Tensor]:
        mel_norm, wav = batch
        pred = model(mel_norm)
        target = wav[:, : pred.shape[-1]]
        return {"stft": stft_loss(pred, target), "mel": mel_l1(mel(pred), mel(target))}

    @torch.no_grad()
    def validate(model: Vocoder, device: torch.device) -> dict[str, float]:
        model.eval()
        torch.manual_seed(0)
        sums = {"val_stft": 0.0, "val_mel": 0.0}
        batches = DataLoader(val, batch_size=batch_size)
        for batch in batches:
            out = losses(model, tuple(t.to(device) for t in batch))
            sums["val_stft"] += out["stft"].item() * len(batch[0])
            sums["val_mel"] += out["mel"].item() * len(batch[0])
        return {k: v / len(val) for k, v in sums.items()}

    model = Vocoder(model_cfg)
    cfg.extra = {"kind": "vocoder", "config": asdict(model.cfg), "mel_stats": stats}
    return fit(model, loader, losses, cfg, validate)
