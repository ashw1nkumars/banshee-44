"""Download LJSpeech and CMUdict, then cache phoneme ids and mel spectrograms."""

import hashlib
import json
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import torch

from banshee44.audio import MelExtractor, load_wav
from banshee44.text import G2P, encode, load_cmudict

LJSPEECH_URL = "https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2"
CMUDICT_URL = "https://raw.githubusercontent.com/cmusphinx/cmudict/master/cmudict.dict"
LJSPEECH_DIR = "LJSpeech-1.1"
MANIFEST = "manifest.jsonl"
STATS = "stats.json"


def download(url: str, dest: Path) -> Path:
    """Fetch url to dest through a .part file so an interrupted download is never trusted."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with urllib.request.urlopen(url) as response, open(part, "wb") as out:
        total = int(response.headers.get("Content-Length", 0))
        done = 0
        while chunk := response.read(1 << 20):
            out.write(chunk)
            done += len(chunk)
            if total and done // (1 << 20) % 100 == 0:
                print(f"{dest.name}: {done >> 20} / {total >> 20} MiB", file=sys.stderr)
    part.rename(dest)
    return dest


def ensure_sources(data_dir: Path) -> tuple[Path, Path]:
    """Return (LJSpeech directory, CMUdict file), downloading whatever is missing."""
    cmudict = download(CMUDICT_URL, data_dir / "cmudict.dict")
    corpus = data_dir / LJSPEECH_DIR
    if not (corpus / "metadata.csv").exists():
        archive = download(LJSPEECH_URL, data_dir / "downloads" / "LJSpeech-1.1.tar.bz2")
        with tarfile.open(archive) as tar:
            tar.extractall(data_dir, filter="data")
    return corpus, cmudict


def read_metadata(corpus: Path) -> list[tuple[str, str]]:
    """Utterance ids and raw transcripts from LJSpeech's pipe separated metadata.csv."""
    rows = []
    with open(corpus / "metadata.csv", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split("|")
            if len(parts) >= 2 and parts[0]:
                rows.append((parts[0], parts[1]))
    return sorted(rows)


def choose_validation(ids: list[str], count: int) -> set[str]:
    """Pick a stable validation set: the ids with the smallest hash, independent of order."""
    ranked = sorted(ids, key=lambda i: hashlib.sha1(i.encode()).hexdigest())
    return set(ranked[:count])


def build_features(
    corpus: Path,
    cmudict: Path,
    out_dir: Path,
    limit: int | None = None,
    val_count: int | None = None,
) -> Path:
    """Write mels, a manifest and normalisation stats under out_dir. Returns the manifest path."""
    rows = read_metadata(corpus)
    if limit is not None:
        rows = rows[:limit]
    if val_count is None:
        val_count = min(100, max(2, len(rows) // 20))
    validation = choose_validation([i for i, _ in rows], val_count)

    g2p = G2P(load_cmudict(cmudict))
    extract = MelExtractor()
    mel_dir = out_dir / "mels"
    shutil.rmtree(mel_dir, ignore_errors=True)
    mel_dir.mkdir(parents=True)

    total = total_sq = 0.0
    count = 0
    records = []
    for n, (utt_id, text) in enumerate(rows, 1):
        ids = encode(g2p(text))
        if not ids:
            continue
        wav = torch.from_numpy(load_wav(corpus / "wavs" / f"{utt_id}.wav"))
        mel = extract(wav)
        np.save(mel_dir / f"{utt_id}.npy", mel.numpy().astype(np.float16))
        split = "val" if utt_id in validation else "train"
        if split == "train":
            total += mel.sum().item()
            total_sq += (mel**2).sum().item()
            count += mel.numel()
        records.append(
            {
                "id": utt_id,
                "split": split,
                "text": text,
                "phonemes": ids,
                "n_frames": mel.shape[1],
                "wav": f"wavs/{utt_id}.wav",
            }
        )
        if n % 500 == 0:
            print(f"prepared {n} / {len(rows)}", file=sys.stderr)

    mean = total / count
    std = max(total_sq / count - mean**2, 1e-8) ** 0.5
    (out_dir / STATS).write_text(
        json.dumps({"mel_mean": mean, "mel_std": std, "corpus": str(corpus.resolve())}, indent=2)
    )
    manifest = out_dir / MANIFEST
    with open(manifest, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    return manifest


def read_manifest(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
