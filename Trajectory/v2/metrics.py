"""Five-second whole-candidate coverage, Top-1, probability diagnostics and losses."""
import numpy as np
import torch
from torch.nn import functional as F
from .contract import HISTORY, FUTURE, MISS_DISTANCE_M, MOVING_DISPLACEMENT_M

GROUPS = ("all", "vehicle", "pedestrian", "all_moving", "vehicle_moving", "pedestrian_moving")


def multimodal_loss(output, future, probability_weight=.5):
    paths, logits = output["trajectories_xy"], output["mode_logits"]
    b = len(future)
    if paths.shape != (b, 6, FUTURE, 2) or future.shape != (b, FUTURE, 2) or logits.shape != (b, 6):
        raise ValueError("Malformed v2 loss inputs")
    if probability_weight not in (.1, .5, 1.):
        raise ValueError("Unapproved classification weight")
    ade = torch.linalg.vector_norm(paths - future[:, None], dim=-1).mean(-1)
    winner = ade.detach().argmin(1)
    regression = ade.gather(1, winner[:, None]).mean()
    classification = F.cross_entropy(logits, winner)
    return {"loss": regression + probability_weight * classification,
            "regression_ade_m": regression, "classification_ce": classification, "winner": winner}


def validate_output(output, count, num_modes=6):
    for field, shape in {"trajectories_xy": (count, num_modes, FUTURE, 2),
                         "mode_logits": (count, num_modes), "mode_probabilities": (count, num_modes)}.items():
        if output[field].shape != shape or not np.isfinite(output[field]).all():
            raise ValueError(f"Invalid {field}")
    p, logits = output["mode_probabilities"], output["mode_logits"].astype(np.float64)
    exp = np.exp(logits - logits.max(1, keepdims=True))
    if (np.any((p < 0) | (p > 1)) or not np.allclose(p.sum(1), 1, rtol=0, atol=1e-6)
            or not np.allclose(p, exp / exp.sum(1, keepdims=True), rtol=1e-5, atol=1e-7)):
        raise ValueError("Probabilities and logits must agree")


def evaluate(output, future, history, agent_type):
    b = len(future)
    if (b == 0 or future.shape != (b, FUTURE, 2) or history.shape != (b, HISTORY, 2)
            or agent_type.shape != (b,) or not np.isin(agent_type, (0, 1)).all()
            or not np.isfinite(future).all() or not np.isfinite(history).all()):
        raise ValueError("Invalid labels, history or types")
    single = isinstance(output, np.ndarray)
    if single:
        output = {"trajectories_xy": output[:, None], "mode_logits": np.zeros((b, 1)),
                  "mode_probabilities": np.ones((b, 1))}
    k = output["trajectories_xy"].shape[1]
    if k not in (1, 6):
        raise ValueError("Expected one or six modes")
    validate_output(output, b, k)
    paths, p = output["trajectories_xy"].astype(np.float64), output["mode_probabilities"].astype(np.float64)
    logits = output["mode_logits"].astype(np.float64)
    shifted = logits - logits.max(1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(1, keepdims=True))
    distance = np.linalg.norm(paths - future[:, None].astype(np.float64), axis=-1)
    ade, fde = distance.mean(-1), distance[:, :, -1]
    winner, top = ade.argmin(1), p.argmax(1)
    index = np.arange(b)
    terminal_miss = fde > MISS_DISTANCE_M
    path_miss = distance.max(-1) > MISS_DISTANCE_M
    values = {"top1_ade_m": ade[index, top], "top1_fde_m": fde[index, top],
              "top1_endpoint_miss_rate_2": terminal_miss[index, top],
              "top1_path_miss_rate_2": path_miss[index, top],
              "minade_6_m": ade.min(1), "minfde_6_m": fde.min(1),
              "endpoint_miss_rate_2_6": terminal_miss.all(1), "path_miss_rate_2_6": path_miss.all(1),
              "matched_nll": -logp[index, winner],
              "matched_brier": ((p - np.eye(k)[winner]) ** 2).sum(1),
              "probability_entropy_nats": -(p * logp).sum(1)}
    pairs = np.triu_indices(k, 1)
    values["mean_pairwise_endpoint_distance_m"] = (np.linalg.norm(paths[:, pairs[0], -1] - paths[:, pairs[1], -1], axis=-1).mean(1)
                                                          if k > 1 else np.zeros(b))
    if k == 1:
        values.update(ade_m=values["top1_ade_m"], fde_m=values["top1_fde_m"],
                      endpoint_miss_rate_2_1=values["top1_endpoint_miss_rate_2"],
                      path_miss_rate_2_1=values["top1_path_miss_rate_2"])
    moving = np.linalg.norm(history[:, -1].astype(np.float64) - history[:, 0], axis=1) >= MOVING_DISPLACEMENT_M
    masks = {"all": np.ones(b, bool), "vehicle": agent_type == 0, "pedestrian": agent_type == 1,
             "all_moving": moving, "vehicle_moving": (agent_type == 0) & moving,
             "pedestrian_moving": (agent_type == 1) & moving}
    result = {}
    for group, mask in masks.items():
        row = {"count": int(mask.sum()), **{name: float(v[mask].mean()) if mask.any() else None for name, v in values.items()}}
        counts = np.bincount(winner[mask], minlength=k)
        freq = counts / mask.sum() if mask.any() else np.zeros(k)
        positive = freq > 0
        row.update(matched_mode_counts=counts.tolist(), matched_mode_frequency=freq.tolist(),
                   mean_mode_probability=p[mask].mean(0).tolist() if mask.any() else None,
                   effective_matched_modes=float(np.exp(-(freq[positive] * np.log(freq[positive])).sum())) if mask.any() else None)
        result[group] = row
    if not result["vehicle"]["count"] or not result["pedestrian"]["count"]:
        raise ValueError("Both classes are required for macro selection")
    result["macro"] = {name: (result["vehicle"][name] + result["pedestrian"][name]) / 2 for name in values}
    result.update(selection_macro_ade_m=result["macro"]["top1_ade_m"],
                  selection_macro_minade_6_m=result["macro"]["minade_6_m"],
                  top1_macro_ade_m=result["macro"]["top1_ade_m"], num_modes=k,
                  moving_threshold_m=MOVING_DISPLACEMENT_M, miss_distance_m=MISS_DISTANCE_M,
                  horizon_s=5., probability_diagnostic="ADE-matched categorical diagnostics; not evidence of intent calibration")
    return result


def selection_key(metrics, mode, config_index=0, epoch=0):
    macro = metrics["macro"]
    primary = macro["minade_6_m"] if mode == "multi" else macro["top1_ade_m"]
    final = macro["minfde_6_m"] if mode == "multi" else macro["top1_fde_m"]
    return (round(primary, 4), macro["top1_ade_m"], final, config_index, epoch)
