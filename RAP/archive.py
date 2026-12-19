"""Explicit prediction-only archive loading and common-time snapshot grouping."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .risk_field import RiskConfig, RiskField, _finite
from Trajectory.v2.contract import (SELECTION_PATH, REPORT_ROOT, MODEL_VERSION, FRAME,
                                    FUTURE_OFFSETS_S, agent_to_scene)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PLOT_SELECTION_PATH = REPORT_ROOT / "plot_selection_internal_val.json"
ARCHIVE_FIELDS = (
    "trajectories_xy", "mode_logits", "mode_probabilities", "origin_scene_xy",
    "timestamp_us", "target_size_wlh", "original_category", "sample_id",
    "scene_name", "instance_token", "sample_token", "agent_type", "future_offsets_s",
    "model_version", "checkpoint_sha256",
)


def project_path(path: str | Path) -> Path:
    path = Path(path)
    resolved = (path if path.is_absolute() else PROJECT_ROOT / path).resolve()
    if not resolved.is_relative_to(PROJECT_ROOT):
        raise ValueError("Path must stay inside Project1")
    return resolved


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_prediction_archive(path: Path) -> dict[str, np.ndarray]:
    """Whitelist only prediction/current metadata: never decompress future truth."""
    with np.load(project_path(path), allow_pickle=False) as source:
        version = str(source["model_version"])
        fields = ARCHIVE_FIELDS + (("coordinate_frame", "current_yaw_rad", "schema_version") if version == MODEL_VERSION else ())
        missing = set(fields) - set(source.files)
        if missing:
            raise ValueError(f"Missing archive fields: {sorted(missing)}")
        data = {field: source[field].copy() for field in fields}
    validate_archive(data)
    return data


def validate_archive(data: dict[str, np.ndarray]) -> None:
    count = len(data["sample_id"])
    version = str(data["model_version"])
    if version not in ("t8_multi_v4_k6", MODEL_VERSION):
        raise ValueError("Unsupported prediction model version")
    steps = 10 if version == MODEL_VERSION else 12
    shapes = {"trajectories_xy": (count, 6, steps, 2),
              "mode_logits": (count, 6), "mode_probabilities": (count, 6),
              "origin_scene_xy": (count, 2), "target_size_wlh": (count, 3),
              "future_offsets_s": (steps,)}
    if version == MODEL_VERSION:
        if str(data.get("coordinate_frame")) != FRAME or int(data.get("schema_version", 0)) != 2:
            raise ValueError("V2 archive frame/schema mismatch")
        shapes["current_yaw_rad"] = (count,)
    for field, shape in shapes.items():
        if _finite(data[field], field).shape != shape:
            raise ValueError(f"Invalid archive shape: {field}")
    if count == 0 or not np.array_equal(data["future_offsets_s"], np.arange(1, steps+1) * 0.5):
        raise ValueError("Archive requires nonempty version-matched forecasts at 2Hz")
    probabilities = data["mode_probabilities"]
    logits = data["mode_logits"].astype(np.float64)
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    if (np.any(probabilities < 0) or np.any(probabilities > 1)
            or not np.allclose(probabilities.sum(axis=1), 1, rtol=0, atol=1e-6)
            or not np.allclose(exp / exp.sum(axis=1, keepdims=True), probabilities,
                               rtol=1e-5, atol=1e-7)):
        raise ValueError("Archive probabilities/logits are inconsistent")
    for field in ("sample_id", "scene_name", "instance_token", "sample_token", "original_category"):
        values = data[field]
        if (values.shape != (count,) or values.dtype.kind not in "US"
                or any(not str(value).strip() for value in values)):
            raise ValueError(f"Invalid archive identifiers: {field}")
    if len(set(data["sample_id"].tolist())) != count:
        raise ValueError("Duplicate archive sample IDs")
    if (data["timestamp_us"].shape != (count,) or data["timestamp_us"].dtype.kind not in "iu"
            or np.any(data["timestamp_us"] <= 0)):
        raise ValueError("Invalid observation timestamps")
    if (data["agent_type"].shape != (count,) or data["agent_type"].dtype.kind not in "iu"
            or not np.isin(data["agent_type"], (0, 1)).all()
            or np.any(data["target_size_wlh"] <= 0)):
        raise ValueError("Invalid target types or dimensions")
    if (data["model_version"].shape != ()
            or data["checkpoint_sha256"].shape != ()):
        raise ValueError("Unsupported prediction version or checkpoint metadata")
    # One sample token must identify exactly one time, not silently split conflicts.
    times_by_sample = {}
    targets = set()
    for scene, sample, timestamp, target in zip(data["scene_name"], data["sample_token"],
                                               data["timestamp_us"], data["instance_token"]):
        key = (str(scene), str(sample))
        stamp = int(timestamp)
        if key in times_by_sample and times_by_sample[key] != stamp:
            raise ValueError("One scene/sample has conflicting timestamps")
        times_by_sample[key] = stamp
        target_key = (*key, stamp, str(target))
        if target_key in targets:
            raise ValueError("Duplicate target in a common-time snapshot")
        targets.add(target_key)


def selected_source(model_seed=None) -> tuple[dict, dict[str, np.ndarray]]:
    """Use only a frozen formal v2 selection; never substitute the legacy model."""
    from Trajectory.v2.frozen import frozen_run
    selection, run_dir, config, info, hashes = frozen_run(model_seed=model_seed)
    prediction_path = run_dir / "predictions.npz"
    checkpoint_hash = sha256(run_dir / "best.pt")
    data = load_prediction_archive(prediction_path)
    ids_hash = hashlib.sha256(("\n".join(data["sample_id"].tolist()) + "\n").encode()).hexdigest()
    manifest = project_path("Trajectory/data/manifests/development.json")
    preprocessing = project_path("Trajectory/data/manifests/v2/preprocessing_config.json")
    split = read_json(manifest)
    allowed = set(split["internal_val"])
    if (checkpoint_hash != info["checkpoint_sha256"]
            or checkpoint_hash != str(data["checkpoint_sha256"])
            or sha256(prediction_path) != info["prediction_sha256"]
            or ids_hash != selection["sample_ids_sha256"] or ids_hash != info["validation_sample_ids_sha256"]
            or len(data["sample_id"]) != info["validation_samples"]
            or sha256(manifest) != info["data_manifest_sha256"]
            or sha256(preprocessing) != info["preprocessing_config_sha256"]
            or not set(data["scene_name"].tolist()).issubset(allowed) or info["validation_scenes"] != len(allowed)):
        raise ValueError("Frozen v2 model/data fingerprints changed")
    metadata = {"run_dir":str(run_dir.relative_to(PROJECT_ROOT)),"selection_sha256":sha256(SELECTION_PATH),
                "prediction_archive_sha256":sha256(prediction_path),"checkpoint_sha256":checkpoint_hash,
                "sample_ids_sha256":ids_hash, **hashes, "model_version":MODEL_VERSION,
                "coordinate_frame": FRAME,
                "variant":selection["selected_variant"],"seed":info["seed"],"split":"internal_val",
                "samples":len(data["sample_id"]),"split_scenes":len(allowed),
                "scenes_with_targets":len(set(data["scene_name"].tolist())),
                "scenes_without_complete_window_targets":sorted(allowed-set(data["scene_name"].tolist())),
                "current_yaw_source":{"method":"saved current annotation quaternion, no future lookup"}}
    return metadata, data


def current_annotation_yaws(data):
    """Join CURRENT annotations only; never estimate orientation from future labels."""
    source = PROJECT_ROOT / "Trajectory/data/raw/nuscenes/v1.0-trainval/sample_annotation.json"
    index_path = PROJECT_ROOT / "RAP/input/current_yaw_index.npz"
    source_hash = sha256(source)
    if index_path.exists():
        with np.load(index_path, allow_pickle=False) as index:
            if (str(index["source_sha256"]) == source_hash
                    and np.array_equal(index["sample_id"], data["sample_id"])):
                return index["current_yaw_rad"].copy(), {"source_sha256": source_hash,
                        "index_sha256": sha256(index_path), "method": "current annotation quaternion"}
    lookup = {(str(s), str(i)): n for n, (s, i) in
              enumerate(zip(data["sample_token"], data["instance_token"]))}
    yaw = np.full(len(lookup), np.nan)
    with source.open() as stream:
        annotations = json.load(stream)
    for row in annotations:
        key = (row["sample_token"], row["instance_token"])
        if key not in lookup:
            continue
        n = lookup[key]
        if not np.allclose(row["translation"][:2], data["origin_scene_xy"][n], rtol=0, atol=1e-5):
            raise ValueError("Current annotation position mismatch")
        w, x, y, z = row["rotation"]
        yaw[n] = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    if not np.isfinite(yaw).all():
        raise ValueError("Missing current annotation orientation")
    index_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(index_path, sample_id=data["sample_id"], current_yaw_rad=yaw,
                        source_sha256=np.asarray(source_hash))
    return yaw, {"source_sha256": source_hash, "index_sha256": sha256(index_path),
                 "method": "current annotation quaternion"}


def snapshot_for_sample(data: dict[str, np.ndarray], sample_id: str) -> tuple[np.ndarray, int]:
    selected = np.flatnonzero(data["sample_id"] == sample_id)
    if len(selected) != 1:
        raise ValueError("Expected exactly one fixed sample ID")
    index = int(selected[0])
    mask = ((data["scene_name"] == data["scene_name"][index])
            & (data["sample_token"] == data["sample_token"][index])
            & (data["timestamp_us"] == data["timestamp_us"][index]))
    return np.flatnonzero(mask), index


def prediction_scene_xy(data, indices):
    """One shared inverse transform for risk queries, exports and plotting."""
    paths = data["trajectories_xy"][indices].astype(np.float64)
    current = data["origin_scene_xy"][indices]
    if str(data["model_version"]) == MODEL_VERSION:
        return agent_to_scene(paths, current, data["current_yaw_rad"][indices])
    if str(data["model_version"]) == "t8_multi_v4_k6":
        return paths + current[:, None, None]
    raise ValueError("Unsupported prediction model version")


def field_for_snapshot(data: dict[str, np.ndarray], indices, *, robot_radius_m: float,
                       method: str, config: RiskConfig | None = None) -> RiskField:
    """Only index prediction/current arrays; extra truth fields cannot affect the field."""
    indices = np.asarray(indices)
    if indices.ndim != 1 or indices.dtype.kind not in "iu":
        raise ValueError("Snapshot indices must be a one-dimensional integer array")
    if len(indices):
        keys = {(str(data["scene_name"][i]), str(data["sample_token"][i]),
                 int(data["timestamp_us"][i])) for i in indices}
        if len(keys) != 1:
            raise ValueError("Targets must share one scene/sample/timestamp")
    current = data["origin_scene_xy"][indices]
    metadata = {"current_scene_xy": current, "target_ids": data["instance_token"][indices],
                "agent_type": data["agent_type"][indices],
                "target_size_wlh": data["target_size_wlh"][indices],
                "current_yaw_rad": data["current_yaw_rad"][indices],
                "robot_radius_m": robot_radius_m, "config": config}
    if method == "current":
        return RiskField.from_current_observations(**metadata)
    # Dispatch by explicit archive version; no target labels are read.
    scene_prediction = {
        "trajectories_scene_xy": prediction_scene_xy(data, indices),
        "mode_probabilities": data["mode_probabilities"][indices],
        "future_offsets_s": data["future_offsets_s"],
    }
    return RiskField(scene_prediction, method=method, **metadata)
