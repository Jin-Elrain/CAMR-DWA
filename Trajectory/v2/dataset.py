"""Strict versioned history-only datasets and balanced training loaders."""
import hashlib
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from .contract import (PROCESSED_ROOT, FROZEN_MANIFEST, MANIFEST_ROOT, INPUT_FIELDS,
                       HISTORY, FUTURE, MAX_NEIGHBORS, FRAME, SCHEMA_VERSION, NEIGHBOR_RADIUS_M)

ALLOWED_SPLITS = ("mini", "development_train", "internal_val")
METADATA_FIELDS = ("origin_scene_xy", "current_yaw_rad", "timestamp_us", "target_size_wlh", "original_category")


def scene_names(split):
    if split not in ALLOWED_SPLITS:
        raise ValueError("Official validation is unavailable to development loaders")
    manifest = json.loads(FROZEN_MANIFEST.read_text())
    return sorted(manifest["mini_train_overlap" if split == "mini" else split])


class TrajectoryDataset(Dataset):
    def __init__(self, split, limit=None, data_root=PROCESSED_ROOT):
        fields = (*INPUT_FIELDS, *METADATA_FIELDS, "target_future_xy", "scene_name", "instance_token", "sample_token")
        rows = {field: [] for field in fields}
        names = scene_names(split)
        for name in names:
            path = data_root / split / f"{name}.npz"
            if not path.exists():
                raise FileNotFoundError(f"Missing v2 data: {path}; run python -m Trajectory.v2.prepare --stage full")
            with np.load(path, allow_pickle=False) as data:
                if (int(data["schema_version"]) != SCHEMA_VERSION or str(data["coordinate_frame"]) != FRAME
                        or "neighbor_radius_m" not in data.files or float(data["neighbor_radius_m"]) != NEIGHBOR_RADIUS_M):
                    raise ValueError("Refusing incompatible data schema/frame")
                for field in fields:
                    rows[field].append(data[field].copy())
        arrays = {field: np.ascontiguousarray(np.concatenate(values)) for field, values in rows.items()}
        if limit is not None:
            if limit <= 0:
                raise ValueError("limit must be positive")
            arrays = {field: value[:limit].copy() for field, value in arrays.items()}
        self.inputs = {field: arrays[field] for field in INPUT_FIELDS}
        self.metadata = {field: arrays[field] for field in METADATA_FIELDS}
        self.future = arrays["target_future_xy"]
        self.scene_name, self.instance_token, self.sample_token = (arrays[field] for field in ("scene_name", "instance_token", "sample_token"))
        self.sample_id = np.char.add(np.char.add(self.instance_token, "_"), self.sample_token)
        self.split, self.scene_count = split, len(names)
        n = len(self.future)
        if n == 0 or self.future.shape != (n, FUTURE, 2):
            raise ValueError("Empty or malformed v2 labels")
        for field, shape in {"target_history_xy": (n, HISTORY, 2), "neighbor_history_xy": (n, MAX_NEIGHBORS, HISTORY, 2),
                             "target_history_features": (n, HISTORY, 6), "neighbor_history_features": (n, MAX_NEIGHBORS, HISTORY, 6),
                             "neighbor_mask": (n, MAX_NEIGHBORS), "neighbor_type": (n, MAX_NEIGHBORS), "agent_type": (n,)}.items():
            if self.inputs[field].shape != shape or not np.isfinite(self.inputs[field]).all():
                raise ValueError(f"Malformed {field}")
        if len(set(self.sample_id.tolist())) != n:
            raise ValueError("Duplicate sample IDs")

    def __len__(self):
        return len(self.future)

    def __getitem__(self, index):
        return ({field: torch.as_tensor(value[index]) for field, value in self.inputs.items()},
                torch.as_tensor(self.future[index]))

    @property
    def sample_ids_sha256(self):
        return hashlib.sha256(("\n".join(self.sample_id.tolist()) + "\n").encode()).hexdigest()


def balanced_sampler(agent_type, seed):
    kinds = np.asarray(agent_type)
    counts = np.bincount(kinds.astype(np.int64), minlength=2)
    if len(counts) != 2 or not counts.all() or not np.isin(kinds, (0, 1)).all():
        raise ValueError("Balanced sampling requires both known classes")
    weights = 1. / (2. * counts[kinds])
    return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(kinds), replacement=True,
                                 generator=torch.Generator().manual_seed(seed))


def training_loader(dataset, batch_size, seed, device):
    return DataLoader(dataset, batch_size=batch_size,
                      sampler=balanced_sampler(dataset.inputs["agent_type"], seed),
                      num_workers=0, pin_memory=device.type == "cuda")


def to_device(inputs, device):
    return {field: value.to(device, non_blocking=True) for field, value in inputs.items()}
