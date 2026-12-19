"""Read frozen per-scene nuScenes prediction samples without exposing labels to models."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
MANIFEST = DATA_ROOT / "manifests" / "development.json"
INPUT_FIELDS = ("target_history_xy", "neighbor_history_xy", "neighbor_mask", "agent_type", "neighbor_type")
ALLOWED_SPLITS = {"mini", "development_train", "internal_val"}


def scene_names(split: str) -> list[str]:
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"Split {split!r} is unavailable to baseline experiments")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    return sorted(manifest["mini_train_overlap" if split == "mini" else split])


class TrajectoryDataset(Dataset):
    """Dense in-memory arrays; __getitem__ returns (input-only dict, future label)."""

    def __init__(self, split: str, limit: int | None = None):
        names = scene_names(split)
        rows: dict[str, list[np.ndarray]] = {name: [] for name in (*INPUT_FIELDS, "target_future_xy", "scene_name", "instance_token", "sample_token")}
        for name in names:
            path = DATA_ROOT / "processed" / split / f"{name}.npz"
            if not path.is_file():
                raise FileNotFoundError(path)
            with np.load(path, allow_pickle=False) as data:
                for field in rows:
                    rows[field].append(data[field])
        self.inputs = {field: np.ascontiguousarray(np.concatenate(rows[field])) for field in INPUT_FIELDS}
        self.future = np.ascontiguousarray(np.concatenate(rows["target_future_xy"]).astype(np.float32))
        self.scene_name = np.concatenate(rows["scene_name"])
        self.instance_token = np.concatenate(rows["instance_token"])
        self.sample_token = np.concatenate(rows["sample_token"])
        if limit is not None:
            if limit <= 0:
                raise ValueError("limit must be positive")
            for field in self.inputs:
                self.inputs[field] = np.ascontiguousarray(self.inputs[field][:limit])
            self.future = np.ascontiguousarray(self.future[:limit])
            self.scene_name = self.scene_name[:limit]
            self.instance_token = self.instance_token[:limit]
            self.sample_token = self.sample_token[:limit]
        if len(self.future) == 0 or self.future.shape[1:] != (12, 2):
            raise AssertionError(f"Unexpected empty or malformed {split} samples")
        if self.inputs["target_history_xy"].shape[1:] != (5, 2):
            raise AssertionError("Target history must be [N,5,2]")
        if self.inputs["neighbor_history_xy"].shape[1:] != (16, 5, 2):
            raise AssertionError("Neighbor history must be [N,16,5,2]")
        self.sample_id = np.char.add(np.char.add(self.instance_token, "_"), self.sample_token)
        if len(set(self.sample_id.tolist())) != len(self.sample_id):
            raise AssertionError(f"Duplicate identifiers in {split}")
        self.split = split
        self.scene_count = len(names)

    def __len__(self) -> int:
        return len(self.future)

    def __getitem__(self, index: int) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        inputs = {field: torch.as_tensor(self.inputs[field][index]) for field in INPUT_FIELDS}
        return inputs, torch.as_tensor(self.future[index])

    @property
    def sample_ids_sha256(self) -> str:
        joined = "\n".join(self.sample_id.tolist()) + "\n"
        return hashlib.sha256(joined.encode()).hexdigest()


def to_device(inputs: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {field: value.to(device, non_blocking=True) for field, value in inputs.items()}
