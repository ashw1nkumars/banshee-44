import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from banshee44.cli import main
from banshee44.data.dataset import Features
from banshee44.evaluate import edit_distance, evaluate, resample, word_error_rate, words
from banshee44.models.acoustic import AcousticModel
from banshee44.models.vocoder import Vocoder
from banshee44.results import collect
from banshee44.synth import Synthesizer
from banshee44.text import G2P, load_cmudict
from tests.conftest import CMUDICT
from tests.test_synth import TINY_A, TINY_V, write_run


def test_edit_distance():
    assert edit_distance("a b c".split(), "a b c".split()) == 0
    assert edit_distance("a b c".split(), "a x c".split()) == 1
    assert edit_distance("a b c".split(), "a c".split()) == 1
    assert edit_distance([], "a b".split()) == 2
    assert edit_distance("kitten".split(), "sitting".split()) == 1


def test_word_error_rate_is_pooled_over_utterances():
    refs = ["the cat sat", "hello world"]
    assert word_error_rate(refs, refs) == 0.0
    assert word_error_rate(refs, ["the cat", "hello world"]) == pytest.approx(1 / 5)
    assert word_error_rate(["a b"], ["x y z"]) == pytest.approx(3 / 2)


def test_wer_ignores_case_punctuation_and_digit_spelling():
    assert word_error_rate(["Dr. Smith has 2 cats."], ["doctor smith has two cats"]) == 0.0
    assert words("Hello,   WORLD!") == ["hello", "world"]


def test_wer_rejects_bad_input():
    with pytest.raises(ValueError):
        word_error_rate(["a"], [])
    with pytest.raises(ValueError):
        word_error_rate(["..."], ["x"])


def test_resample_keeps_pitch_and_scales_length():
    t = np.arange(22050) / 22050
    tone = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    out = resample(tone, 22050, 16000)
    assert out.shape == (16000,)
    peak_hz = np.abs(np.fft.rfft(out)).argmax()
    assert peak_hz == 440
    assert np.abs(out).max() == pytest.approx(0.5, abs=0.02)


def test_evaluate_with_a_fake_recogniser(features):
    torch.manual_seed(0)
    synth = Synthesizer(AcousticModel(TINY_A), Vocoder(TINY_V), G2P(load_cmudict(CMUDICT)))
    texts = {r["text"] for r in Features(features).split("val")}
    calls = []

    def fake(audio):
        # evaluate asks about the real recording first, then the synthesized one
        calls.append(len(audio))
        text = sorted(texts)[0]
        return text if len(calls) % 2 else "completely wrong"

    result = evaluate(synth, Features(features), fake, count=2)
    assert result["utterances"] == 2
    assert len(calls) == 4
    assert result["synthesized_audio_seconds"] > 0
    assert result["wer_synthesized"] > result["wer_ground_truth"]


def test_evaluate_writes_samples(features, tmp_path):
    synth = Synthesizer(AcousticModel(TINY_A), Vocoder(TINY_V), G2P(load_cmudict(CMUDICT)))
    evaluate(synth, Features(features), lambda audio: "hello", count=1, samples_dir=tmp_path / "s")
    assert len(list((tmp_path / "s").glob("*.wav"))) == 1


def test_results_collects_what_exists_and_nulls_the_rest(tmp_path):
    run = write_run(tmp_path)
    (run / "bench.json").write_text(json.dumps({"real_time_factor": 1.5}))
    out = collect(run)
    assert out["acoustic"] == {"steps": 1, "train_seconds": 1}
    assert out["bench"] == {"real_time_factor": 1.5}
    assert out["eval"] is None

    code = main(["results", "--run", str(run)])
    assert code == 0
    assert json.loads((run / "results.json").read_text())["run"] == "run"


def test_results_for_an_empty_run(tmp_path):
    assert collect(tmp_path)["acoustic"] is None


def test_pipeline_script_is_valid_bash_and_documents_its_knobs():
    script = Path(__file__).parent.parent / "scripts" / "run_full.sh"
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0
    text = script.read_text()
    for knob in ("ACOUSTIC_HOURS", "VOCODER_HOURS", "set -euo pipefail"):
        assert knob in text
    assert "${ACOUSTIC_HOURS:-6}" in text and "${VOCODER_HOURS:-4}" in text
