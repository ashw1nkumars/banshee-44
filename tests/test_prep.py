import json
from pathlib import Path

import numpy as np

from banshee44.config import AUDIO
from banshee44.data.prep import (
    build_features,
    choose_validation,
    download,
    read_manifest,
    read_metadata,
)

CMUDICT = Path(__file__).parent / "fixtures" / "cmudict_excerpt.dict"


def test_read_metadata_is_sorted(corpus):
    rows = read_metadata(corpus)
    assert [r[0] for r in rows] == sorted(r[0] for r in rows)
    assert rows[0] == ("LJ001-0000", "Hello world 0.")


def test_validation_choice_is_stable_and_sized():
    ids = [f"id{i}" for i in range(50)]
    first = choose_validation(ids, 5)
    assert len(first) == 5
    assert first == choose_validation(list(reversed(ids)), 5)


def test_build_features_writes_manifest_mels_and_stats(corpus, tmp_path):
    out = tmp_path / "features"
    manifest = build_features(corpus, CMUDICT, out, limit=5, val_count=2)
    records = read_manifest(manifest)
    assert len(records) == 5
    assert sum(r["split"] == "val" for r in records) == 2
    for record in records:
        mel = np.load(out / "mels" / f"{record['id']}.npy")
        assert mel.dtype == np.float16
        assert mel.shape == (AUDIO.n_mels, record["n_frames"])
        assert record["phonemes"] and all(isinstance(p, int) for p in record["phonemes"])
    stats = json.loads((out / "stats.json").read_text())
    assert stats["mel_std"] > 0


def test_rebuilding_replaces_old_mels(corpus, tmp_path):
    out = tmp_path / "features"
    build_features(corpus, CMUDICT, out, val_count=1)
    build_features(corpus, CMUDICT, out, limit=2, val_count=1)
    assert len(list((out / "mels").glob("*.npy"))) == 2


def test_download_skips_existing_file(tmp_path):
    dest = tmp_path / "file.bin"
    dest.write_bytes(b"x")
    assert download("http://invalid.invalid/never-fetched", dest) == dest
