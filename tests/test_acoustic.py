import torch

from banshee44.models.acoustic import AcousticConfig, AcousticModel
from banshee44.text.symbols import SYMBOLS


def make_batch(batch=3, n=7, t=30, mels=80, seed=0):
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randint(2, len(SYMBOLS), (batch, n), generator=g)
    token_lens = torch.tensor([n, n - 2, n - 3][:batch])
    mel_lens = torch.tensor([t, t - 6, t - 11][:batch])
    mel = torch.randn(batch, t, mels, generator=g)
    for i in range(batch):
        tokens[i, token_lens[i] :] = 0
        mel[i, mel_lens[i] :] = 0
    return tokens, token_lens, mel, mel_lens


def test_parameter_count_is_small():
    count = sum(p.numel() for p in AcousticModel().parameters())
    assert 1e6 < count < 5e6


def test_training_pass_shapes_and_alignment():
    model = AcousticModel()
    tokens, token_lens, mel, mel_lens = make_batch()
    out = model(tokens, token_lens, mel, mel_lens)
    assert out.mel.shape == mel.shape
    assert out.durations.shape == tokens.shape
    assert torch.equal(out.durations.sum(dim=1).long(), mel_lens)
    assert (out.durations[0, : token_lens[0]] >= 1).all()
    assert out.durations[1, token_lens[1] :].sum() == 0
    assert all(torch.isfinite(v) for v in out.losses.values())


def test_every_parameter_receives_gradient():
    model = AcousticModel()
    out = model(*make_batch())
    sum(out.losses.values()).backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.abs().any()]
    assert missing == []


def test_duration_loss_does_not_reach_the_encoder():
    model = AcousticModel()
    out = model(*make_batch())
    out.losses["duration"].backward()
    assert all(p.grad is None for p in model.encoder.parameters())
    assert any(p.grad is not None for p in model.duration.parameters())


def test_padding_does_not_change_the_prediction():
    model = AcousticModel().eval()
    tokens, token_lens, mel, mel_lens = make_batch(batch=3)
    with torch.no_grad():
        batched = model(tokens, token_lens, mel, mel_lens).mel[1, : mel_lens[1]]
        n, t = int(token_lens[1]), int(mel_lens[1])
        alone = model(tokens[1:2, :n], token_lens[1:2], mel[1:2, :t], mel_lens[1:2]).mel[0]
    assert torch.allclose(batched, alone, atol=1e-4)


def test_infer_produces_frames_from_predicted_durations():
    model = AcousticModel().eval()
    tokens, token_lens, _, _ = make_batch()
    out = model.infer(tokens, token_lens)
    assert out.mel.shape[0] == 3 and out.mel.shape[2] == 80
    assert (out.durations[0, : token_lens[0]] >= 1).all()
    assert out.mel.shape[1] == int(out.durations.sum(dim=1).max())
    assert torch.isfinite(out.mel).all()


def test_speed_scales_the_length():
    model = AcousticModel().eval()
    # A random duration head can predict under one frame everywhere, which clamps to 1.
    model.duration.proj.bias.data.fill_(2.0)
    tokens, token_lens, _, _ = make_batch(batch=1, n=12)
    slow = model.infer(tokens, token_lens, speed=0.5).mel.shape[1]
    fast = model.infer(tokens, token_lens, speed=2.0).mel.shape[1]
    assert slow > fast


def test_small_config_trains_down_on_a_fixed_batch():
    torch.manual_seed(0)
    model = AcousticModel(AcousticConfig(d_model=32, d_ff=64, n_conv=1, n_decoder=2, dropout=0.0))
    batch = make_batch()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = None
    for _ in range(40):
        losses = model(*batch).losses
        total = sum(losses.values())
        first = first if first is not None else total.item()
        opt.zero_grad()
        total.backward()
        opt.step()
    assert total.item() < 0.8 * first


def test_extra_padding_leaves_losses_unchanged():
    model = AcousticModel().eval()
    tokens, token_lens, mel, mel_lens = make_batch()
    base = model(tokens, token_lens, mel, mel_lens)
    padded = model(
        torch.nn.functional.pad(tokens, (0, 9)),
        token_lens,
        torch.nn.functional.pad(mel, (0, 0, 0, 34)),
        mel_lens,
    )
    for key, value in base.losses.items():
        assert torch.allclose(value, padded.losses[key], atol=1e-5), key
    n, t = tokens.shape[1], mel.shape[1]
    assert torch.equal(padded.durations[:, :n], base.durations)
    assert padded.durations[:, n:].sum() == 0
    assert torch.allclose(padded.mel[:, :t], base.mel, atol=1e-5)
    assert padded.mel[:, t:].abs().sum() == 0
