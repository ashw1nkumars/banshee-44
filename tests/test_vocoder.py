import torch

from banshee44.audio import MelExtractor
from banshee44.config import AUDIO
from banshee44.models.vocoder import Vocoder, VocoderConfig, istft, stft
from banshee44.models.vocoder_loss import MultiResolutionStftLoss, mel_l1


def tone(seconds=0.4, freq=330.0):
    t = torch.arange(int(AUDIO.sample_rate * seconds)) / AUDIO.sample_rate
    return (0.4 * torch.sin(2 * torch.pi * freq * t + 0.3)).unsqueeze(0)


def test_istft_of_real_stft_reconstructs_the_waveform():
    wav = tone() + 0.05 * torch.randn(1, tone().shape[1])
    # stft pads reflectively, so the inverse recovers exactly (frames - 1) * hop samples.
    spec = stft(wav, AUDIO.n_fft, AUDIO.hop_length)
    back = istft(spec, AUDIO.n_fft, AUDIO.hop_length)
    assert back.shape[-1] == (spec.shape[-1] - 1) * AUDIO.hop_length
    n = back.shape[-1]
    assert torch.allclose(back, wav[:, :n], atol=1e-4)


def test_parameter_count_is_small():
    count = sum(p.numel() for p in Vocoder().parameters())
    assert 1e6 < count < 3e6


def test_output_length_matches_frames():
    model = Vocoder(VocoderConfig(dim=32, n_blocks=2)).eval()
    mel = torch.randn(2, AUDIO.n_mels, 21)
    wav = model(mel)
    assert wav.shape == (2, 20 * AUDIO.hop_length)
    assert torch.isfinite(wav).all()


def test_frame_alignment_with_mel_extractor():
    wav = tone()
    mel = MelExtractor()(wav)
    out = Vocoder(VocoderConfig(dim=32, n_blocks=1))(mel)
    assert out.shape[-1] == (mel.shape[-1] - 1) * AUDIO.hop_length


def test_losses_are_zero_for_identical_audio_and_positive_otherwise():
    loss = MultiResolutionStftLoss()
    a = tone()
    assert loss(a, a) < 1e-6
    assert loss(a, tone(freq=700.0)) > 0.1
    extract = MelExtractor()
    assert mel_l1(extract(a), extract(a)) == 0


def test_gradients_flow_through_the_inverse_stft():
    model = Vocoder(VocoderConfig(dim=32, n_blocks=2))
    mel = torch.randn(1, AUDIO.n_mels, 17)
    target = tone(0.2)[:, : 16 * AUDIO.hop_length]
    MultiResolutionStftLoss()(model(mel), target).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_small_vocoder_fits_a_single_clip():
    torch.manual_seed(0)
    wav = tone(0.3)
    mel = MelExtractor()(wav)
    target = wav[:, : (mel.shape[-1] - 1) * AUDIO.hop_length]
    model = Vocoder(VocoderConfig(dim=48, n_blocks=2))
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    loss_fn = MultiResolutionStftLoss()
    first = None
    for _ in range(25):
        loss = loss_fn(model(mel), target)
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.8 * first


def test_matrix_istft_matches_torch_istft():
    torch.manual_seed(0)
    model = Vocoder(VocoderConfig(dim=32, n_blocks=2)).eval()
    mel = torch.randn(2, AUDIO.n_mels, 23)
    with torch.no_grad():
        assert torch.allclose(model(mel), model.forward_matrix(mel), atol=1e-4)
