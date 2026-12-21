"""Collect a run directory's measurements into results.json."""

import json
from pathlib import Path

import torch


def _training(run: Path, stage: str) -> dict | None:
    path = run / stage / "last.pt"
    if not path.exists():
        return None
    state = torch.load(path, map_location="cpu", weights_only=False)
    return {"steps": state["step"], "train_seconds": round(state["elapsed"])}


def _json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def collect(run: Path) -> dict:
    """Missing pieces are reported as null rather than guessed."""
    return {
        "run": run.name,
        "acoustic": _training(run, "acoustic"),
        "vocoder": _training(run, "vocoder"),
        "bench": _json(run / "bench.json"),
        "eval": _json(run / "eval.json"),
    }


def write(run: Path) -> Path:
    path = run / "results.json"
    path.write_text(json.dumps(collect(run), indent=2) + "\n")
    return path
