import json

import numpy as np
import pytest
import soundfile as sf
import torch

from banshee44.bench import run_bench
from banshee44.cli import main
from banshee44.config import AUDIO
from banshee44.models.acoustic import AcousticConfig, AcousticModel
from banshee44.models.vocoder import Vocoder, VocoderConfig
from banshee44.synth import Synthesizer, split_chunks
from banshee44.text import G2P, load_cmudict
from banshee44.train.trainer import save_checkpoint
from tests.conftest import CMUDICT

TINY_A = AcousticConfig(d_model=32, d_ff=64, n_conv=1, n_decoder=2)
TINY_V = VocoderConfig(dim=32, n_blocks=2)
STATS = {"mel_mean": -5.0, "mel_std": 2.0}


@pytest.fixture(scope="module")
def synth():
    torch.manual_seed(0)
    return Synthesizer(AcousticModel(TINY_A), Vocoder(TINY_V), G2P(load_cmudict(CMUDICT)))


def test_sentences_are_split_and_abbreviations_do_not_split():
    assert split_chunks("Hello world. Is it? Yes!") == ["hello world.", "is it?", "yes!"]
    assert split_chunks("Dr. Smith said hi.") == ["doctor smith said hi."]
    assert split_chunks("pi is 3.14. ok") == ["pi is three point one four.", "ok"]


def test_long_sentences_break_at_commas():
    text = ", ".join(["one two three four five"] * 12) + "."
    chunks = split_chunks(text, max_chars=60)
    assert len(chunks) > 3
    assert all(len(c) <= 60 for c in chunks)
    assert " ".join(chunks).replace(",", "") == normalize_for_compare(text)


def normalize_for_compare(text):
    return " ".join(text.replace(",", "").split())


def test_nothing_speakable_is_rejected(synth):
    with pytest.raises(ValueError):
        synth.synthesize("... 123".replace("123", "###"))


def test_synthesis_length_is_the_sum_of_chunks_and_never_clips(synth):
    text = "Hello world. Hello, world! Is it said?"
    chunks = list(synth.stream(text))
    assert len(chunks) == 3
    audio = synth.synthesize(text)
    assert audio.shape[0] == sum(len(c) for c in chunks)
    assert audio.dtype == np.float32
    assert np.abs(audio).max() <= 1.0
    assert np.isfinite(audio).all()


def test_single_phoneme_chunk_still_produces_audio(synth):
    assert len(synth.chunk_audio("a.")) > 0


def test_loud_output_is_limited_below_full_scale(synth, monkeypatch):
    monkeypatch.setattr(synth.vocoder, "forward", lambda mel: torch.full((1, 4000), 5.0))
    assert np.abs(synth.chunk_audio("hello world.")).max() <= 0.98 + 1e-6


def write_run(tmp_path, vocoder_stats=STATS):
    run = tmp_path / "run"
    a, v = AcousticModel(TINY_A), Vocoder(TINY_V)
    for name, model, kind, cfg, stats in (
        ("acoustic", a, "acoustic", TINY_A, STATS),
        ("vocoder", v, "vocoder", TINY_V, vocoder_stats),
    ):
        (run / name).mkdir(parents=True)
        extra = {"kind": kind, "config": cfg.__dict__, "mel_stats": stats}
        save_checkpoint(
            run / name / "last.pt", model, torch.optim.SGD(model.parameters(), 0.1), 1, 1.0, extra
        )
    return run


def test_checkpoint_roundtrip_reproduces_the_weights(tmp_path):
    run = write_run(tmp_path)
    loaded = Synthesizer.from_checkpoints(
        run / "acoustic" / "last.pt", run / "vocoder" / "last.pt", CMUDICT
    )
    again = Synthesizer.from_checkpoints(
        run / "acoustic" / "last.pt", run / "vocoder" / "last.pt", CMUDICT
    )
    assert np.array_equal(loaded.chunk_audio("hello world."), again.chunk_audio("hello world."))


def test_mismatched_mel_stats_are_rejected(tmp_path):
    run = write_run(tmp_path, vocoder_stats={"mel_mean": 0.0, "mel_std": 1.0})
    with pytest.raises(ValueError, match="statistics"):
        Synthesizer.from_checkpoints(
            run / "acoustic" / "last.pt", run / "vocoder" / "last.pt", CMUDICT
        )


def test_wrong_checkpoint_kind_is_rejected(tmp_path):
    run = write_run(tmp_path)
    with pytest.raises(ValueError, match="acoustic"):
        Synthesizer.from_checkpoints(
            run / "vocoder" / "last.pt", run / "vocoder" / "last.pt", CMUDICT
        )


@pytest.mark.parametrize("stream", [False, True])
def test_cli_synth_writes_a_wav(tmp_path, capsys, stream):
    run = write_run(tmp_path)
    out = tmp_path / "out.wav"
    args = ["synth", "--run", str(run), "--cmudict", str(CMUDICT), "--text", "Hello world. Hello!"]
    code = main([*args, "--out", str(out), *(["--stream"] if stream else [])])
    assert code == 0
    audio, rate = sf.read(out)
    assert rate == AUDIO.sample_rate and len(audio) > 0 and np.abs(audio).max() <= 1.0
    assert ("time to first audio" in capsys.readouterr().out) == stream


def test_bench_reports_finite_positive_numbers(synth):
    result = run_bench(synth, repeats=1)
    assert result["real_time_factor"] > 0
    assert 0 < result["time_to_first_audio_seconds"]
    assert result["audio_seconds"] > 1


def test_cli_bench_writes_json(tmp_path, capsys):
    run = write_run(tmp_path)
    report = tmp_path / "bench.json"
    code = main(
        [
            "bench",
            "--run",
            str(run),
            "--cmudict",
            str(CMUDICT),
            "--repeats",
            "1",
            "--json",
            str(report),
        ]
    )
    assert code == 0
    assert json.loads(report.read_text())["device"] == "cpu"
