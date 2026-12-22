import json

import numpy as np
import onnxruntime as ort
import pytest
import torch

from banshee44.cli import main
from banshee44.export import FILES, expand, export_onnx
from banshee44.models.acoustic import AcousticModel
from banshee44.models.vocoder import Vocoder
from banshee44.text.symbols import SYMBOLS
from tests.test_synth import TINY_A, TINY_V, write_run


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    torch.manual_seed(0)
    acoustic, vocoder = AcousticModel(TINY_A).eval(), Vocoder(TINY_V).eval()
    # Spread the durations so shapes differ between inputs.
    acoustic.duration.proj.bias.data.fill_(1.2)
    out = tmp_path_factory.mktemp("onnx")
    export_onnx(acoustic, vocoder, out)
    sessions = {
        name: ort.InferenceSession(str(out / name), providers=["CPUExecutionProvider"])
        for name in FILES
    }
    return acoustic, vocoder, sessions, out


def test_meta_describes_the_models(models):
    meta = json.loads((models[3] / "meta.json").read_text())
    assert meta["symbols"] == list(SYMBOLS)
    assert meta["hop_length"] == 256 and meta["files"] == list(FILES)


@pytest.mark.parametrize("n_tokens", [3, 9, 31])
def test_encoder_matches_pytorch_for_any_length(models, n_tokens):
    acoustic, _, sessions, _ = models
    tokens = torch.randint(2, len(SYMBOLS), (1, n_tokens))
    speed = torch.tensor([1.3])
    means, durations = sessions["encoder.onnx"].run(
        None, {"tokens": tokens.numpy(), "speed": speed.numpy()}
    )
    with torch.no_grad():
        want_means, want_durations = acoustic.plan(tokens, torch.ones_like(tokens).bool(), 1.3)
    np.testing.assert_allclose(means, want_means.numpy(), atol=1e-4)
    np.testing.assert_array_equal(durations, want_durations.numpy())


def test_expand_matches_the_model_upsampling():
    means = np.random.default_rng(0).normal(size=(3, 4)).astype(np.float32)
    frames, phase = expand(means, np.array([2.0, 1.0, 3.0]))
    assert frames.shape == (6, 4)
    np.testing.assert_array_equal(frames[:2], np.repeat(means[:1], 2, axis=0))
    np.testing.assert_allclose(phase, [0.25, 0.75, 0.5, 1 / 6, 0.5, 5 / 6], atol=1e-6)


def test_decoder_and_vocoder_match_pytorch(models):
    acoustic, vocoder, sessions, _ = models
    frames = torch.randn(1, 37, TINY_A.n_mels)
    phase = torch.rand(1, 37)
    (mel,) = sessions["decoder.onnx"].run(
        None, {"expanded": frames.numpy(), "phase": phase.numpy()}
    )
    with torch.no_grad():
        want = acoustic.decoder(frames, phase, torch.ones(1, 37, dtype=torch.bool))
    np.testing.assert_allclose(mel, want.numpy(), atol=1e-4)

    (wav,) = sessions["vocoder.onnx"].run(None, {"mel": mel.transpose(0, 2, 1).copy()})
    with torch.no_grad():
        want_wav = vocoder(torch.from_numpy(mel).transpose(1, 2))
    assert wav.shape == want_wav.shape == (1, 36 * 256)
    np.testing.assert_allclose(wav, want_wav.numpy(), atol=1e-3)


def test_whole_chain_agrees_with_pytorch_inference(models):
    acoustic, vocoder, sessions, _ = models
    tokens = torch.randint(2, len(SYMBOLS), (1, 14))
    means, durations = sessions["encoder.onnx"].run(
        None, {"tokens": tokens.numpy(), "speed": np.ones(1, dtype=np.float32)}
    )
    frames, phase = expand(means[0], durations[0])
    (mel,) = sessions["decoder.onnx"].run(None, {"expanded": frames[None], "phase": phase[None]})
    (wav,) = sessions["vocoder.onnx"].run(None, {"mel": mel.transpose(0, 2, 1).copy()})

    out = acoustic.infer(tokens, torch.tensor([14]))
    with torch.no_grad():
        want = vocoder(out.mel.transpose(1, 2))
    assert wav.shape == want.shape
    np.testing.assert_allclose(wav, want.numpy(), atol=1e-3)


def test_cli_export_writes_the_files(tmp_path):
    run = write_run(tmp_path)
    out = tmp_path / "model"
    assert main(["export", "--run", str(run), "--out", str(out)]) == 0
    assert all((out / name).stat().st_size > 0 for name in (*FILES, "meta.json"))
