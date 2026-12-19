"""Immutable run directories, provenance fingerprints, and validation predictions."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes(paths: list[Path]) -> dict[str, str]:
    return {str(path.resolve().relative_to(PROJECT_ROOT)): sha256(path.resolve()) for path in paths}


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")


def new_run_dir(model_name: str, seed: int, smoke: bool = False) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    prefix = "smoke_" if smoke else "baseline_"
    root = PROJECT_ROOT / "Trajectory" / model_name / "runs" / f"{prefix}{stamp}_seed{seed}"
    root.mkdir(parents=True, exist_ok=False)
    return root


def save_predictions(path: Path, dataset, prediction: np.ndarray) -> None:
    if prediction.shape != dataset.future.shape or not np.isfinite(prediction).all():
        raise ValueError("Prediction shape or finite-value check failed")
    np.savez_compressed(
        path, sample_id=dataset.sample_id, scene_name=dataset.scene_name,
        instance_token=dataset.instance_token, sample_token=dataset.sample_token,
        agent_type=dataset.inputs["agent_type"],
        target_history_xy=dataset.inputs["target_history_xy"],
        prediction_xy=prediction.astype(np.float32),
        ground_truth_xy=dataset.future,
    )
