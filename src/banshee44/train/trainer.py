"""A small training loop with a wall-clock budget, periodic checkpoints and resume."""

import logging
import math
import os
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import nn

LOG = logging.getLogger("banshee44.train")
CHECKPOINT = "last.pt"

LossFn = Callable[[nn.Module, tuple], dict[str, torch.Tensor]]


@dataclass
class TrainConfig:
    out_dir: Path
    budget_seconds: float = 3600.0
    max_steps: int | None = None
    lr: float = 7e-4
    warmup_steps: int = 300
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    checkpoint_seconds: float = 300.0
    log_every: int = 50
    seed: int = 0
    device: str | None = None
    extra: dict = field(default_factory=dict)  # stored in checkpoints, for example mel stats


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def learning_rate(cfg: TrainConfig, step: int, elapsed: float) -> float:
    """Linear warmup, then cosine decay driven by the fraction of the time budget used."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = min(1.0, elapsed / cfg.budget_seconds)
    cosine = 0.5 * (1 + math.cos(math.pi * progress))
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * cosine)


def _attach_file_log(out_dir: Path) -> logging.Handler:
    out_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(out_dir / "train.log")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    LOG.addHandler(handler)
    LOG.setLevel(logging.INFO)
    return handler


def save_checkpoint(path: Path, model: nn.Module, optimizer, step: int, elapsed: float, extra):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "elapsed": elapsed,
            "extra": extra,
        },
        tmp,
    )
    os.replace(tmp, path)


def _batches(loader: Iterable) -> Iterator[tuple]:
    while True:
        yield from loader


def fit(
    model: nn.Module,
    loader: Iterable,
    loss_fn: LossFn,
    cfg: TrainConfig,
    validate: Callable[[nn.Module, torch.device], dict[str, float]] | None = None,
) -> list[float]:
    """Train until the time budget or step limit is reached. Returns the logged total losses."""
    handler = _attach_file_log(cfg.out_dir)
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    path = cfg.out_dir / CHECKPOINT
    step, elapsed = 0, 0.0
    if path.exists():
        state = torch.load(path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, elapsed = state["step"], state["elapsed"]
        LOG.info("resumed at step %d after %.0f s", step, elapsed)

    def finished() -> bool:
        return elapsed >= cfg.budget_seconds or (
            cfg.max_steps is not None and step >= cfg.max_steps
        )

    history: list[float] = []
    window: dict[str, float] = {}
    window_steps = 0
    started, base = time.monotonic(), elapsed
    last_save = started
    trained = False
    try:
        if finished():
            LOG.info("budget already used, nothing to do")
            return history
        LOG.info("training on %s, budget %.0f s", device, cfg.budget_seconds)
        for batch in _batches(loader):
            if finished():
                break
            lr = learning_rate(cfg, step, elapsed)
            for group in optimizer.param_groups:
                group["lr"] = lr
            model.train()
            losses = loss_fn(model, tuple(t.to(device) for t in batch))
            total = sum(losses.values())
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            trained = True
            step += 1
            elapsed = base + time.monotonic() - started
            for key, value in {"total": total, **losses}.items():
                window[key] = window.get(key, 0.0) + value.item()
            window_steps += 1
            if step % cfg.log_every == 0:
                means = {k: v / window_steps for k, v in window.items()}
                history.append(means["total"])
                LOG.info("step %d elapsed %.0fs lr %.2e %s", step, elapsed, lr, _fmt(means))
                window, window_steps = {}, 0
            if time.monotonic() - last_save >= cfg.checkpoint_seconds:
                save_checkpoint(path, model, optimizer, step, elapsed, cfg.extra)
                last_save = time.monotonic()
                if validate:
                    LOG.info("validation %s", _fmt(validate(model, device)))
        if validate:
            LOG.info("final validation %s", _fmt(validate(model, device)))
        return history
    finally:
        if trained:
            save_checkpoint(path, model, optimizer, step, elapsed, cfg.extra)
        LOG.removeHandler(handler)
        handler.close()


def _fmt(values: dict[str, float]) -> str:
    return " ".join(f"{k}={v:.4f}" for k, v in values.items())
