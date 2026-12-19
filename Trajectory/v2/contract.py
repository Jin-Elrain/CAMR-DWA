"""Shared offline/online geometry, features and versioned prediction contract."""
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "Trajectory/data"
PROCESSED_ROOT = DATA_ROOT / "processed/v2"
MANIFEST_ROOT = DATA_ROOT / "manifests/v2"
REPORT_ROOT = DATA_ROOT / "reports/v2"
FROZEN_MANIFEST = DATA_ROOT / "manifests/development.json"
HISTORY = 7
FUTURE = 10
MAX_NEIGHBORS = 8
NEIGHBOR_RADIUS_M = 50.
NUM_MODES = 6
HISTORY_OFFSETS_S = np.arange(-6, 1, dtype=np.float64) * .5
FUTURE_OFFSETS_S = np.arange(1, 11, dtype=np.float64) * .5
FRAME = "target_agent_y_forward_meters"
SCHEMA_VERSION = 2
MODEL_VERSION = "interaction_v5_3s5s_k6"
SINGLE_VERSION = "interaction_v5_3s5s_k1"
FEATURE_SCALES = (10., 10., 5., 5., 1., 1.)
MOVING_DISPLACEMENT_M = .75
MISS_DISTANCE_M = 2.
SEEDS = (20260801, 20260802, 20260803)
SELECTION_PATH = PROJECT_ROOT / "Trajectory/transformer/multimodal_v2/selection.json"
SINGLE_SELECTION_PATH = PROJECT_ROOT / "Trajectory/transformer/single_v2/selection.json"
INPUT_FIELDS = ("target_history_xy", "neighbor_history_xy", "target_history_features",
                "neighbor_history_features", "neighbor_mask", "agent_type", "neighbor_type")


def rotation_matrix(yaw):
    """Column-vector scene -> local rotation, heading aligned to local +y."""
    angle = np.pi / 2 - np.asarray(yaw, dtype=np.float64)
    c, s = np.cos(angle), np.sin(angle)
    return np.stack((np.stack((c, -s), -1), np.stack((s, c), -1)), -2)


def scene_to_agent(points, origin, yaw):
    points, origin = np.asarray(points, np.float64), np.asarray(origin, np.float64)
    if not np.isfinite(points).all() or not np.isfinite(origin).all() or not np.isfinite(yaw).all():
        raise ValueError("Coordinates and current yaw must be finite")
    batch_dims = origin.ndim - 1
    extra = points.ndim - origin.ndim
    centre = origin.reshape(origin.shape[:-1] + (1,) * extra + (2,))
    rotation = rotation_matrix(yaw).reshape(origin.shape[:-1] + (1,) * extra + (2, 2))
    return np.matmul(rotation, (points - centre)[..., None])[..., 0]


def agent_to_scene(points, origin, yaw):
    points, origin = np.asarray(points, np.float64), np.asarray(origin, np.float64)
    if not np.isfinite(points).all() or not np.isfinite(origin).all() or not np.isfinite(yaw).all():
        raise ValueError("Coordinates and current yaw must be finite")
    extra = points.ndim - origin.ndim
    centre = origin.reshape(origin.shape[:-1] + (1,) * extra + (2,))
    rotation = rotation_matrix(yaw).reshape(origin.shape[:-1] + (1,) * extra + (2, 2))
    return np.matmul(np.swapaxes(rotation, -1, -2), points[..., None])[..., 0] + centre


def state_features(xy):
    xy = np.asarray(xy, dtype=np.float32)
    if xy.shape[-2:] != (HISTORY, 2) or not np.isfinite(xy).all():
        raise ValueError("Features require finite [...,7,2] histories")
    displacement = np.zeros_like(xy)
    displacement[..., 1:, :] = np.diff(xy, axis=-2)
    displacement[..., 0, :] = displacement[..., 1, :]
    length = np.linalg.norm(displacement, axis=-1, keepdims=True)
    direction = np.divide(displacement, length, out=np.zeros_like(displacement), where=length > 1e-3)
    return np.concatenate((xy, displacement, direction), axis=-1)


def observation_inputs(history_scene_xy, origins, yaw, agent_type, target_ids, complete=None):
    """Build complete-history nearest-8 context within 50m, as in preprocessing.

    `complete` optionally excludes agents with missing histories from neighbors.
    Targets themselves must have complete histories.
    """
    history = np.asarray(history_scene_xy, np.float64)
    n = len(history)
    if history.shape != (n, HISTORY, 2):
        raise ValueError("Expected [N,7,2] observed histories")
    origins, yaw = np.asarray(origins, np.float64), np.asarray(yaw, np.float64)
    kinds, ids = np.asarray(agent_type), np.asarray(target_ids).astype(str)
    if origins.shape != (n, 2) or yaw.shape != (n,) or kinds.shape != (n,) or ids.shape != (n,):
        raise ValueError("Malformed observation metadata")
    valid = np.isfinite(history).all(axis=(1, 2))
    if complete is not None:
        valid &= np.asarray(complete, bool)
    if not np.isin(kinds, (0, 1)).all() or len(set(ids.tolist())) != n:
        raise ValueError("Unknown classes or duplicate IDs")
    target = np.zeros((n, HISTORY, 2), np.float32)
    neighbors = np.zeros((n, MAX_NEIGHBORS, HISTORY, 2), np.float32)
    mask = np.zeros((n, MAX_NEIGHBORS), bool)
    neighbor_type = np.full((n, MAX_NEIGHBORS), -1, np.int64)
    for i in range(n):
        if not valid[i]:
            continue
        target[i] = scene_to_agent(history[i], origins[i], yaw[i])
        distances = np.linalg.norm(origins - origins[i], axis=1)
        chosen = sorted((j for j in range(n) if j != i and valid[j] and distances[j] <= NEIGHBOR_RADIUS_M),
                        key=lambda j: (distances[j], ids[j]))[:MAX_NEIGHBORS]
        for slot, j in enumerate(chosen):
            neighbors[i, slot] = scene_to_agent(history[j], origins[i], yaw[i])
            mask[i, slot], neighbor_type[i, slot] = True, kinds[j]
    return {"target_history_xy": target, "neighbor_history_xy": neighbors,
            "target_history_features": state_features(target),
            "neighbor_history_features": state_features(neighbors), "neighbor_mask": mask,
            "agent_type": kinds.astype(np.int64), "neighbor_type": neighbor_type}


def scene_predictions(output, origins, yaw, horizon_s=5.):
    from .metrics import validate_output
    count = len(output["trajectories_xy"])
    validate_output(output, count)
    if horizon_s not in (3., 5.):
        raise ValueError("Supported horizons are 3s and 5s")
    steps = int(horizon_s * 2)
    trajectories = agent_to_scene(output["trajectories_xy"][:, :, :steps], origins, yaw)
    top = output["mode_probabilities"].argmax(axis=1)
    return {"trajectories_scene_xy": trajectories,
            "mode_probabilities": output["mode_probabilities"].copy(),
            "top1_scene_xy": trajectories[np.arange(count), top],
            "top1_mode_index": top, "future_offsets_s": FUTURE_OFFSETS_S[:steps].copy()}
