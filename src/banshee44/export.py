"""Export the trained models to ONNX for the browser demo.

Synthesis is three graphs with a small amount of glue between them:
encoder (tokens -> per-token means and durations), upsampling by durations (done by the caller,
see `expand`), decoder (frames -> mel) and vocoder (mel -> waveform).
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from banshee44.config import AUDIO
from banshee44.models.acoustic import AcousticModel
from banshee44.models.vocoder import Vocoder
from banshee44.synth import COMMA_PAUSE, MAX_CHUNK_CHARS, SENTENCE_PAUSE
from banshee44.text.symbols import SYMBOLS

OPSET = 17
FILES = ("encoder.onnx", "decoder.onnx", "vocoder.onnx")


class _Encoder(nn.Module):
    def __init__(self, model: AcousticModel):
        super().__init__()
        self.model = model

    def forward(self, tokens: torch.Tensor, speed: torch.Tensor):
        mask = torch.ones_like(tokens, dtype=torch.bool)
        return self.model.plan(tokens, mask, speed)


class _Decoder(nn.Module):
    def __init__(self, model: AcousticModel):
        super().__init__()
        self.model = model

    def forward(self, expanded: torch.Tensor, phase: torch.Tensor):
        mask = torch.ones_like(phase, dtype=torch.bool)
        return self.model.decoder(expanded, phase, mask)


class _Vocoder(nn.Module):
    def __init__(self, model: Vocoder):
        super().__init__()
        self.model = model

    def forward(self, mel: torch.Tensor):
        return self.model.forward_matrix(mel)


def expand(means: np.ndarray, durations: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Upsample (N, mels) means by integer durations. Returns frames (T, mels) and the
    position of each frame inside its token, in (0, 1), which the decoder takes as input."""
    counts = durations.astype(int)
    frames = np.repeat(means, counts, axis=0)
    starts = np.repeat(np.cumsum(counts) - counts, counts)
    lengths = np.repeat(counts, counts)
    phase = (np.arange(len(frames)) - starts + 0.5) / lengths
    return frames.astype(np.float32), phase.astype(np.float32)


def export_onnx(acoustic: AcousticModel, vocoder: Vocoder, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    acoustic, vocoder = acoustic.cpu().eval(), vocoder.cpu().eval()
    n_mels = acoustic.cfg.n_mels
    tokens = torch.randint(2, len(SYMBOLS), (1, 9))
    frames = torch.randn(1, 24, n_mels)
    jobs = (
        (
            _Encoder(acoustic),
            (tokens, torch.ones(1)),
            ["tokens", "speed"],
            ["means", "durations"],
            {"tokens": {1: "n"}, "means": {1: "n"}, "durations": {1: "n"}},
        ),
        (
            _Decoder(acoustic),
            (frames, torch.rand(1, 24)),
            ["expanded", "phase"],
            ["mel"],
            {"expanded": {1: "t"}, "phase": {1: "t"}, "mel": {1: "t"}},
        ),
        (
            _Vocoder(vocoder),
            (frames.transpose(1, 2).contiguous(),),
            ["mel"],
            ["wav"],
            {"mel": {2: "t"}, "wav": {1: "samples"}},
        ),
    )
    for (module, example, inputs, outputs, axes), name in zip(jobs, FILES, strict=True):
        with torch.no_grad():
            torch.onnx.export(
                module.eval(),  # the exporter restores this mode afterwards
                example,
                str(out_dir / name),
                input_names=inputs,
                output_names=outputs,
                dynamic_axes=axes,
                opset_version=OPSET,
                dynamo=False,
            )
    meta = {
        "sample_rate": AUDIO.sample_rate,
        "n_fft": AUDIO.n_fft,
        "hop_length": AUDIO.hop_length,
        "n_mels": n_mels,
        "symbols": list(SYMBOLS),
        "sentence_pause": SENTENCE_PAUSE,
        "comma_pause": COMMA_PAUSE,
        "max_chunk_chars": MAX_CHUNK_CHARS,
        "files": list(FILES),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
