"""Common six-second ADE/FDE/MissRate_2_1 for single-trajectory predictors."""
from __future__ import annotations

import numpy as np

MOVING_DISPLACEMENT_M = 0.5
MISS_DISTANCE_M = 2.0


def evaluate(prediction: np.ndarray, future: np.ndarray, history: np.ndarray,
             agent_type: np.ndarray) -> dict:
    if prediction.shape != future.shape or future.ndim != 3 or future.shape[1:] != (12, 2):
        raise ValueError("Prediction and future must both be [N,12,2]")
    if history.shape != (len(future), 5, 2) or agent_type.shape != (len(future),):
        raise ValueError("Incorrect history or type shape")
    if len(future) == 0 or not np.isfinite(prediction).all():
        raise ValueError("Empty or nonfinite predictions")
    if not np.isin(agent_type, (0, 1)).all():
        raise ValueError("Unknown agent type")
    distance = np.linalg.norm(prediction.astype(np.float64) - future.astype(np.float64), axis=-1)
    ade = distance.mean(axis=1)
    fde = distance[:, -1]
    missed = distance.max(axis=1) > MISS_DISTANCE_M
    moving = np.linalg.norm(history[:, -1].astype(np.float64) - history[:, 0].astype(np.float64), axis=1) >= MOVING_DISPLACEMENT_M
    groups = {
        "all": np.ones(len(future), dtype=bool),
        "vehicle": agent_type == 0,
        "pedestrian": agent_type == 1,
        "all_moving": moving,
        "vehicle_moving": (agent_type == 0) & moving,
        "pedestrian_moving": (agent_type == 1) & moving,
    }
    result = {name: {"count": int(mask.sum()),
                     "ade_m": float(ade[mask].mean()) if mask.any() else None,
                     "fde_m": float(fde[mask].mean()) if mask.any() else None,
                     "miss_rate_2_1": float(missed[mask].mean()) if mask.any() else None}
              for name, mask in groups.items()}
    if result["vehicle"]["count"] == 0 or result["pedestrian"]["count"] == 0:
        raise ValueError("Both broad classes are required for model selection")
    result["selection_macro_ade_m"] = float((result["vehicle"]["ade_m"] + result["pedestrian"]["ade_m"]) / 2)
    result["moving_threshold_m"] = MOVING_DISPLACEMENT_M
    result["miss_distance_m"] = MISS_DISTANCE_M
    return result
