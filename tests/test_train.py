import re

import pytest
import torch

from banshee44.cli import main
from banshee44.models.acoustic import AcousticConfig
from banshee44.models.vocoder import VocoderConfig
from banshee44.train.acoustic import train_acoustic
from banshee44.train.trainer import TrainConfig, learning_rate
from banshee44.train.vocoder import train_vocoder

TINY_ACOUSTIC = AcousticConfig(d_model=32, d_ff=64, n_conv=1, n_decoder=2, dropout=0.0)
TINY_VOCODER = VocoderConfig(dim=32, n_blocks=2)


def config(tmp_path, **kwargs):
    defaults = dict(
        out_dir=tmp_path / "run",
        budget_seconds=600,
        max_steps=60,
        device="cpu",
        log_every=10,
        warmup_steps=5,
        lr=3e-3,
    )
    return TrainConfig(**{**defaults, **kwargs})


def test_acoustic_loss_drops(features, tmp_path):
    history = train_acoustic(features, config(tmp_path), batch_size=4, model_cfg=TINY_ACOUSTIC)
    assert len(history) == 6
    assert history[-1] < 0.8 * history[0]


def test_vocoder_loss_drops(features, tmp_path):
    cfg = config(tmp_path, max_steps=40, lr=2e-3)
    history = train_vocoder(
        features, cfg, batch_size=4, segment_frames=16, model_cfg=TINY_VOCODER, workers=0
    )
    assert history[-1] < 0.9 * history[0]


def test_checkpoint_resume_continues_the_step_count(features, tmp_path):
    train_acoustic(features, config(tmp_path, max_steps=10), 4, TINY_ACOUSTIC)
    state = torch.load(tmp_path / "run" / "last.pt", weights_only=False)
    assert state["step"] == 10
    assert state["extra"]["kind"] == "acoustic"
    assert state["extra"]["config"]["d_model"] == 32

    train_acoustic(features, config(tmp_path, max_steps=20), 4, TINY_ACOUSTIC)
    assert torch.load(tmp_path / "run" / "last.pt", weights_only=False)["step"] == 20
    log = (tmp_path / "run" / "train.log").read_text()
    assert "resumed at step 10" in log
    assert len(re.findall(r"step \d+ elapsed", log)) == 2


def test_finished_run_is_not_retrained(features, tmp_path):
    train_acoustic(features, config(tmp_path, max_steps=5), 4, TINY_ACOUSTIC)
    before = (tmp_path / "run" / "last.pt").stat().st_mtime_ns
    train_acoustic(features, config(tmp_path, max_steps=5), 4, TINY_ACOUSTIC)
    assert (tmp_path / "run" / "last.pt").stat().st_mtime_ns == before
    assert "nothing to do" in (tmp_path / "run" / "train.log").read_text()


def test_wall_clock_budget_stops_training(features, tmp_path):
    cfg = config(tmp_path, budget_seconds=1.0, max_steps=None)
    train_acoustic(features, cfg, 4, TINY_ACOUSTIC)
    state = torch.load(tmp_path / "run" / "last.pt", weights_only=False)
    assert 0 < state["step"] < 10_000
    assert 1.0 <= state["elapsed"] < 30.0


def test_interrupted_run_saves_a_checkpoint(features, tmp_path, monkeypatch):
    calls = {"n": 0}
    real = torch.nn.utils.clip_grad_norm_

    def explode(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 4:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", explode)
    with pytest.raises(KeyboardInterrupt):
        train_acoustic(features, config(tmp_path, max_steps=50), 4, TINY_ACOUSTIC)
    assert torch.load(tmp_path / "run" / "last.pt", weights_only=False)["step"] == 3


def test_learning_rate_warms_up_then_decays(tmp_path):
    cfg = config(tmp_path, budget_seconds=100, warmup_steps=10, lr=1.0, min_lr_ratio=0.1)
    assert learning_rate(cfg, 0, 0) == pytest.approx(0.1)
    assert learning_rate(cfg, 10, 0) == pytest.approx(1.0)
    assert learning_rate(cfg, 500, 50) == pytest.approx(0.55)
    assert learning_rate(cfg, 500, 1000) == pytest.approx(0.1)


def test_cli_train_acoustic_smoke(features, tmp_path, capsys):
    out = tmp_path / "cli-run"
    code = main(
        ["train-acoustic", "--features", str(features), "--out", str(out)]
        + ["--max-steps", "2", "--batch-size", "4", "--device", "cpu"]
    )
    assert code == 0
    assert torch.load(out / "last.pt", weights_only=False)["step"] == 2
