from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from banshee44.data.dataset import AcousticData, BucketSampler, Features, acoustic_collate
from banshee44.models.acoustic import AcousticConfig, AcousticModel
from banshee44.train.trainer import TrainConfig, fit


def _loss(model: AcousticModel, batch: tuple) -> dict[str, torch.Tensor]:
    return model(*batch).losses


def train_acoustic(
    features_dir: Path,
    cfg: TrainConfig,
    batch_size: int = 32,
    model_cfg: AcousticConfig | None = None,
    workers: int = 0,
) -> list[float]:
    features = Features(features_dir)
    train = AcousticData(features, "train")
    val = AcousticData(features, "val")
    loader = DataLoader(
        train,
        batch_sampler=BucketSampler(train.lengths(), batch_size, cfg.seed),
        collate_fn=acoustic_collate,
        num_workers=workers,
    )
    val_loader = DataLoader(val, batch_size=batch_size, collate_fn=acoustic_collate)
    model = AcousticModel(model_cfg)
    cfg.extra = {"kind": "acoustic", "config": asdict(model.cfg), "mel_stats": features.stats}

    @torch.no_grad()
    def validate(model: AcousticModel, device: torch.device) -> dict[str, float]:
        model.eval()
        sums: dict[str, float] = {}
        for batch in val_loader:
            for key, value in model(*(t.to(device) for t in batch)).losses.items():
                sums[key] = sums.get(key, 0.0) + value.item() * len(batch[0])
        return {f"val_{k}": v / len(val) for k, v in sums.items()}

    return fit(model, loader, _loss, cfg, validate)
